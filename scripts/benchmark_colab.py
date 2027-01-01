"""Optional Colab calibration on the separate qualification papers. No model is saved."""
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
from statistics import median
import time

import torch

from model_as_a_paper.data import Corpus
from model_as_a_paper.model import ModelConfig
from model_as_a_paper.training import TrainConfig, Trainer, atomic_json, read_checkpoint
from scripts.colab_paper_data import release_audit


def _measure(worker, context, microbatch, steps, warmup):
    per_update = worker.cfg.batch_tokens
    initial = next(worker.model.parameters()).detach().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations, losses = [], []
    for i in range(steps + warmup):
        start = time.perf_counter()
        entry = worker.step(micro_batch_size=microbatch)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        if (entry["seq_len"] != context or entry["steps"] != i + 1
                or entry["tokens"] != (i + 1) * per_update):
            raise ValueError("calibration training counters changed")
        if not math.isfinite(entry["loss"]) or not math.isfinite(entry["gradient_norm"]):
            raise FloatingPointError("non-finite calibration update")
        losses.append(entry["loss"])
    if torch.equal(initial, next(worker.model.parameters()).detach()) or not worker.optimizer.state:
        raise RuntimeError("calibration did not update the optimizer and embedding")
    return dict(context=context, microbatch=microbatch, compiled=worker.compile_model,
                measured_steps=steps, warmup_steps=warmup,
                median_update_tps=median(per_update/d for d in durations[warmup:]),
                wall_tps=steps*per_update/sum(durations[warmup:]),
                including_warmup_tps=len(durations)*per_update/sum(durations),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                first_seconds=durations[0], final_loss=losses[-1])


def calibrate(config, pilot, *, output, steps=8, warmup=2, microbatches=(8, 16), compile_micro=16):
    """Run from a fresh seed per shape. Compilation may be slow on the first update."""
    if (type(steps) is not int or type(warmup) is not int or not 1 <= steps <= 100
            or not 0 <= warmup <= 10 or not microbatches
            or any(type(m) is not int or m <= 0 for m in microbatches)
            or compile_micro is not None and compile_micro not in microbatches):
        raise ValueError("invalid calibration size or microbatch")
    if not torch.cuda.is_available() or not torch.version.cuda or "T4" in torch.cuda.get_device_name().upper():
        raise RuntimeError("a non-T4 CUDA GPU is required")
    release_audit(Path(pilot), True)
    corpus = Corpus(pilot)
    settings, model = TrainConfig(**config["training"]), ModelConfig(**config["model"])
    if not settings.long_seq_len or settings.long_seq_len <= settings.seq_len:
        raise ValueError("calibration requires two scheduled context lengths")
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  precision=settings.precision, corpus=corpus.fingerprint, seed=settings.seed,
                  update_tokens=settings.batch_tokens, measurements=[])
    contexts = (settings.seq_len, settings.long_seq_len)
    runs = [(length, micro, False) for length in contexts for micro in microbatches]
    if compile_micro is not None:
        runs.extend((length, compile_micro, True) for length in contexts)
    for context, micro, compiled in runs:
        gc.collect()
        torch.cuda.empty_cache()
        switch = 0 if context == settings.long_seq_len else (steps + warmup)*settings.batch_tokens
        worker = Trainer(corpus, model, replace(settings, switch_after_tokens=switch),
                         "cuda", compile_model=compiled)
        if worker.model.parameter_count() != 44_577_280:
            raise ValueError("expected MAP-44M")
        try:
            row = _measure(worker, context, micro, steps, warmup)
        except torch.cuda.OutOfMemoryError:
            row = dict(context=context, microbatch=micro, compiled=compiled, oom=True)
        finally:
            del worker
        report["measurements"].append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        atomic_json(Path(output), report)
    return report


def compare_smoke(config, pilot, local, *, microbatch, compile_model=False):
    """Replay the same 20 updates continuously and quantify GPU rounding differences."""
    if not torch.cuda.is_available() or not torch.version.cuda or "T4" in torch.cuda.get_device_name().upper():
        raise RuntimeError("a non-T4 CUDA GPU is required")
    release_audit(Path(pilot), True)
    data = Corpus(pilot)
    saved = read_checkpoint(local)
    settings = TrainConfig(**config["training"])
    model = ModelConfig(**config["model"])
    rows = [json.loads(line) for line in (Path(local)/"metrics.jsonl").read_text().splitlines()]
    if (saved["train_config"] != settings.to_dict() or saved["model_config"] != model.to_dict()
            or saved["corpora"] != {"new": data.fingerprint, "replay": None}
            or saved["tokenizer_hash"] != data.tokenizer.fingerprint or saved["parent_checkpoint_sha256"]
            or saved["counters"]["steps"] != 20 or len(rows) != 20
            or any(row["runtime_micro_batch_size"] != microbatch
                   or row["runtime_compile_model"] != compile_model for row in rows)):
        raise ValueError("expected the matching 20-update qualification checkpoint")
    worker = Trainer(data, model, settings, "cuda", compile_model=compile_model)
    maxima = dict.fromkeys(("tokens", "loss", "gradient_norm", "learning_rate"), 0.0)
    for row in rows:
        r = worker.step(micro_batch_size=microbatch)
        if r["steps"] != row["steps"] or r["tokens"] != row["tokens"]:
            raise ValueError("smoke log counters differ")
        for name in maxima:
            difference = abs(r[name] - row[name])
            if not math.isfinite(difference):
                raise FloatingPointError("non-finite comparison")
            maxima[name] = max(maxima[name], difference)
    state = worker.state_dict()
    if state["counters"] != saved["counters"] or state["streams"] != saved["streams"]:
        raise ValueError("uninterrupted and resumed counters or sampler differ")
    delta = max((weights.cpu() - saved["model"][key]).abs().max().item()
                for key, weights in state["model"].items())
    if not math.isfinite(delta):
        raise FloatingPointError("non-finite weight difference")
    return dict(steps=20, counters_and_sampler_equal=True, max_abs_differences=maxima,
                max_abs_weight_diff=delta, restored_sha=saved["_sha256"])
