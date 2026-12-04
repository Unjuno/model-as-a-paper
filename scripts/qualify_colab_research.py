"""Run a bounded GPU qualification on verified, corpus-wide research pilot blocks."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import time

import torch

from model_as_a_paper.data import Corpus
from model_as_a_paper.readiness import preflight
from model_as_a_paper.training import read_checkpoint, train
from scripts.colab_checkpoint import verify
from scripts.colab_paper_data import release_audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output", "config", "report"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--parent-sha256", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--compile-model", action="store_true",
                   help="compile the model forward for execution-only optimization")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.version.cuda:
        p.error("Colab CUDA GPU unavailable")
    if not 1 <= args.steps <= 30 or args.seconds <= 0:
        p.error("qualification requires between 1 and 30 real updates and a runtime limit")
    data = Corpus(args.data)
    if data.blocks is None or data.manifest["test_only"]:
        p.error("expected real, frozen research pilot blocks")
    release_audit(args.data, True)
    parent = verify(args.parent)
    if parent["sha256"] != args.parent_sha256 or parent["tokenizer_hash"] != data.tokenizer.fingerprint:
        p.error("parent checkpoint identity mismatch")
    cfg = json.loads(args.config.read_text())
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    cfg["training"].update(seq_len=512, long_seq_len=None, batch_tokens=4096, micro_batch_size=args.microbatch,
                           learning_rate=0.0006, precision="bf16" if native_bf16 else "fp16",
                           checkpoint_steps=10, checkpoint_seconds=120, evaluation_interval_steps=10,
                           evaluation_max_windows=16)
    if args.resume:
        previous = verify(args.output)
        if previous["train_config"] != cfg["training"]:
            p.error("restored training configuration differs")
        before = previous["tokens"]
        start_step = previous["steps"]
    else:
        before = 0
        start_step = 0
    baseline_weights = read_checkpoint(args.output if args.resume else args.parent)["model"]
    audit = preflight(cfg, args.data, parent=args.parent, device="cuda")
    if audit["parameters"] != 44_577_280:
        p.error("model size changed")
    t = time.monotonic()
    train(cfg, args.data, args.output, steps=args.steps, seconds=args.seconds,
          token_limit=before+4096*args.steps, device="cuda", resume=args.resume,
          init_from=None if args.resume else args.parent, micro_batch_size=args.microbatch,
          compile_model=args.compile_model)
    after = verify(args.output)
    lines = [json.loads(line) for line in (args.output/"metrics.jsonl").read_text().splitlines()]
    batch = [r for r in lines if r["tokens"] > before]
    if (len(batch) != args.steps or after["steps"] != start_step+args.steps
            or after["tokens"]-before != sum(r["input_tokens"] for r in batch)
            or not all(math.isfinite(r["loss"]) and math.isfinite(r["gradient_norm"]) for r in batch)):
        raise ValueError("qualification did not complete the requested finite updates")
    new_state = read_checkpoint(args.output)
    if new_state["parent_checkpoint_sha256"] != args.parent_sha256:
        raise ValueError("unexpected parent checkpoint")
    changed = any(not torch.equal(baseline_weights[k], v) for k,v in new_state["model"].items())
    if not changed or not new_state["optimizer"]["state"] or not new_state["cuda_rng"] or not new_state["streams"]:
        raise ValueError("missing optimizer update, CUDA RNG or sampler state")
    report = dict(gpu=torch.cuda.get_device_name(), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  cuda=torch.version.cuda, torch=str(torch.__version__), native_bf16=native_bf16,
                  precision=cfg["training"]["precision"], parameters=audit["parameters"], microbatch=args.microbatch,
                  compile_model=args.compile_model,
                  nominal_accumulation=cfg["training"]["batch_tokens"]//(args.microbatch*cfg["training"]["seq_len"]),
                  data_sha256=data.fingerprint, parent_sha256=args.parent_sha256, checkpoint_sha256=after["sha256"],
                  saved_tokens=after["tokens"], starting_tokens=before, updates=len(batch), restored=args.resume,
                  first_loss=batch[0]["loss"], last_loss=batch[-1]["loss"], all_finite=True,
                  peak_cuda_memory_mib=max(r["cuda_peak_memory_mib"] for r in batch),
                  median_update_tokens_per_second=median(r["input_tokens"]/r["step_seconds"] for r in batch),
                  elapsed_seconds=time.monotonic()-t, changed_weights=changed)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
