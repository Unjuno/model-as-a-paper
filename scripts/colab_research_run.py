"""Run one bounded Colab training session with a persistent single writer."""
import json
import math
from pathlib import Path
import shutil
from statistics import median
import tempfile
import time

import torch

from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.readiness import metrics_summary
from model_as_a_paper.training import TrainConfig, atomic_json, evaluate, read_checkpoint, train
from scripts.colab_checkpoint import check_writer, lock, pin_observation, restore, snapshot
from scripts.colab_paper_data import require_approved


def training_milestones(start, limit, *, batch_tokens=1):
    """Observe on real optimizer boundaries, shortening only the last update."""
    if start < 0 or limit <= 0 or type(batch_tokens) is not int or batch_tokens < 1:
        raise ValueError("invalid token range")
    early = (10_000_000, 50_000_000, 100_000_000)
    interval = 500_000_000
    from itertools import chain
    last = start
    for milestone in chain(early, range((start//interval+1)*interval, limit, interval)):
        if last < milestone < limit:
            step = (milestone - start + batch_tokens - 1) // batch_tokens
            aligned = start + step * batch_tokens
            if aligned < limit:
                yield aligned
                last = aligned
    if start < limit:
        yield limit


def observe_initial(drive_run, work, config, corpus):
    """Use the immutable zero-token snapshot and the same windows as later observations."""
    with tempfile.TemporaryDirectory(dir=work) as folder:
        initial = Path(folder)/"initial"
        state = restore(drive_run, initial, pointer_name="initial.json",
                        expected_config=TrainConfig(**config["training"]).to_dict(),
                        expected_tokenizer=corpus.tokenizer.fingerprint,
                        expected_corpora={"new": corpus.fingerprint, "replay": None})
        if state["tokens"] or state["steps"]:
            raise ValueError("baseline must be the initial checkpoint")
        return observe_checkpoint(initial, drive_run, corpus=corpus)


def observe_checkpoint(local, drive_run, *, corpus=None, windows=32, batch_size=4):
    """Save full private continuations and return anonymous aggregates for the notebook."""
    from model_as_a_paper.cli import load_model
    from scripts.evaluate_paper_continuations import sample_continuations
    pointer = json.loads((local/"latest.json").read_text())
    suffix = f"-validation-{windows}-batch-{batch_size}" if corpus is not None else ""
    output = drive_run/("continuations-"+pointer["sha256"]+suffix+".json")
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["checkpoint"] != pointer["sha256"]:
            raise ValueError("saved observations refer to another checkpoint")
    else:
        model, tokenizer, state = load_model(local, "cuda")
        tokens = state["counters"]["tokens"]
        seq_len = state["train_config"]["seq_len"]
        if corpus is not None and state["corpora"]["new"] != corpus.fingerprint:
            raise ValueError("observations require the same locked training and validation splits")
        del state
        samples = sample_continuations(model, tokenizer)
        latest_validation = None
        log = local/"metrics.jsonl"
        if corpus is not None:
            result = evaluate(model, WindowDataset(corpus, "validation", seq_len), windows,
                              batch_size=batch_size, selection="spread")
            if (not math.isfinite(result["nll"]) or result["bpb"] is None
                    or not math.isfinite(result["bpb"])):
                raise FloatingPointError("non-finite sampled validation loss")
            latest_validation = dict(tokens=tokens, validation_nll=result["nll"],
                                     validation_windows=result["windows"], selection="spread",
                                     validation_bpb=result["bpb"], total_windows=result["total_windows"],
                                     partial=result["partial"], identity=result["identity"])
        elif log.is_file():
            for line in log.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "validation_nll" in row and row["tokens"] <= tokens:
                    latest_validation = {k:row[k] for k in ("tokens","validation_nll","validation_windows")}
        report = dict(checkpoint=pointer["sha256"], tokens=tokens, private_file=output.name,
                      sampled_validation=latest_validation, samples=samples)
        atomic_json(output, report)
    repeated = [s["repeated_fourgram_fraction"] for s in report["samples"]]
    blank = sum(not s["text"].strip() for s in report["samples"])
    return dict(tokens=report["tokens"], private_file=output.name, validation=report["sampled_validation"],
                repeated_fourgram_fractions=repeated,
                longest_same_token_runs=[s["longest_same_token_run"] for s in report["samples"]],
                blank_outputs=blank,
                collapse_alert=bool(blank) or not repeated or any(value is None or value >= 0.5 for value in repeated),
                invalid_utf8=sum(s.get("utf8_valid") is False for s in report["samples"]))


def verify_smoke(local, drive_run, work, *, steps, batch_tokens):
    """Check an actual parameter update and full optimizer state after restore."""
    state = read_checkpoint(local)
    counters = state["counters"]
    if (counters["steps"] != steps or counters["tokens"] != steps*batch_tokens
            or not state["streams"] or not state["cuda_rng"] or not state["optimizer"]["state"]
            or any(int(v["step"]) != steps for v in state["optimizer"]["state"].values())):
        raise ValueError("incomplete GPU smoke checkpoint")
    with tempfile.TemporaryDirectory(dir=work) as folder:
        path = Path(folder)/"initial"
        initial = restore(drive_run, path, expected_config=state["train_config"],
                          expected_tokenizer=state["tokenizer_hash"], expected_corpora=state["corpora"],
                          pointer_name="initial.json")
        weights = read_checkpoint(path)["model"]
        if initial["steps"] or initial["tokens"] or not any(
                not torch.equal(tensor, weights[name]) for name, tensor in state["model"].items()):
            raise ValueError("model parameters did not change from the initial checkpoint")
    rows = [json.loads(line) for line in (local/"metrics.jsonl").read_text().splitlines() if line]
    if (len(rows) != steps or any(r["steps"] != i or r["tokens"] != i*batch_tokens
            or not math.isfinite(r["loss"]) or not math.isfinite(r["gradient_norm"])
            or not r["cuda_peak_memory_mib"] for i, r in enumerate(rows, 1))):
        raise ValueError("GPU smoke log incomplete or non-finite")
    return dict(optimizer_steps=steps, weights_changed=True, finite_loss_and_gradients=True,
                first_loss=rows[0]["loss"], final_loss=rows[-1]["loss"])


def discard_local_copy(local, drive_run, work):
    """Reclaim only this invocation's scratch copy after a verified commit."""
    local = Path(local).resolve()
    if (local.name != "run" or local.parent.parent != Path(work).resolve()
            or not local.parent.name.startswith("colab-session-")):
        raise ValueError("unexpected local session path")
    pointer = json.loads((drive_run/"committed.json").read_text())
    if json.loads((local/"latest.json").read_text())["sha256"] != pointer["sha256"]:
        raise ValueError("local checkpoint is not the latest verified Drive commit")
    shutil.rmtree(local)


def run_session(config, data, drive_run, work, *, parent, token_limit, seconds,
                microbatch, checkpoint_steps, drive_interval, step_limit=None, compile_model=False,
                pin_milestone=False, on_evaluation=None, expected_checkpoint=None):
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("a CUDA GPU is required before training")
    if min(token_limit, seconds, microbatch, checkpoint_steps, drive_interval) <= 0:
        raise ValueError("positive training and persistence limits are required")
    corpus = Corpus(data)
    corpus.require_holdouts()
    if corpus.manifest["test_only"] or corpus.blocks is None:
        raise ValueError("expected real research paper blocks")
    require_approved(corpus)
    expected = dict(expected_config=TrainConfig(**config["training"]).to_dict(),
                    expected_tokenizer=corpus.tokenizer.fingerprint,
                    expected_corpora={"new": corpus.fingerprint, "replay": None})
    del corpus
    started = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    owner = lock(drive_run)
    try:
        # An interrupted invocation can leave its temporary files for investigation.
        # Read the durable pointer only after acquiring the common run lock.
        local = Path(tempfile.mkdtemp(prefix="colab-session-", dir=work))/"run"
        pointer = drive_run/"committed.json"
        resume = pointer.is_file()
        if not resume and any((drive_run/name).exists() for name in ("initial.json", "previous-committed.json")):
            raise ValueError("missing committed.json in an existing run, check Drive sync before recovery")
        if not resume and (any(drive_run.glob("milestone-*.json")) or any(
                not p.name.startswith("snapshot-step-000000000-") for p in drive_run.glob("snapshot-step-*"))):
            raise ValueError("missing committed.json with existing snapshots, refusing to reinitialize")
        prior = restore(drive_run, local, **expected) if resume else None
        before = prior["tokens"] if prior else 0
        if expected_checkpoint is not None and (before, prior["sha256"] if resume else None) != expected_checkpoint:
            raise ValueError("checkpoint changed since preflight, verify Drive and rerun the audit")
        initial_pointer = drive_run/"initial.json"
        if resume and before == 0 and not initial_pointer.exists():
            atomic_json(initial_pointer, json.loads(pointer.read_text()))
        if before < token_limit:
            last_upload = time.monotonic()
            def publish_if_due():
                nonlocal last_upload
                check_writer(drive_run, owner)
                first = not pointer.exists()
                if first or time.monotonic() - last_upload >= drive_interval:
                    snapshot(local, drive_run, owner=owner)
                    if first:
                        atomic_json(initial_pointer, json.loads(pointer.read_text()))
                    last_upload = time.monotonic()
            remaining = seconds - (time.monotonic()-started)
            if remaining <= 0:
                raise TimeoutError("session time budget elapsed during checkpoint verification")
            result = train(config, data, local, steps=step_limit or token_limit-before, token_limit=token_limit,
                           seconds=remaining, device="cuda", resume=resume, init_from=None if resume else parent,
                           micro_batch_size=microbatch, checkpoint_steps=checkpoint_steps,
                           compile_model=compile_model, on_save=publish_if_due, on_evaluation=on_evaluation)
            saved = snapshot(local, drive_run, owner=owner)
            if saved["tokens"] != result["tokens"] or saved["steps"] != result["steps"]:
                raise ValueError("Drive snapshot counters disagree with the completed run")
        else:
            saved = prior
        if pin_milestone and saved["tokens"] == token_limit:
            pin_observation(drive_run, saved, owner=owner)
        stats = metrics_summary(local) if saved["steps"] else {}
        log = local/"metrics.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
        recent = [r for r in rows if r["tokens"] > before]
        peak = max((r.get("cuda_peak_memory_mib") or 0 for r in rows), default=0)
        speed = [r["input_tokens"]/r["step_seconds"] for r in recent if r["step_seconds"] > 0]
        elapsed = time.monotonic()-started
        return local, dict(**stats, restored_tokens=before, saved_tokens=saved["tokens"],
                           checkpoint_sha256=saved["sha256"], peak_cuda_memory_mib=peak,
                           session_updates=len(recent), reused_checkpoint=not recent,
                           session_peak_cuda_memory_mib=max((r.get("cuda_peak_memory_mib") or 0 for r in recent), default=None),
                           session_median_tokens_per_second=median(speed) if speed else None,
                           compile_model=compile_model,
                           elapsed_with_drive_seconds=elapsed,
                           tokens_per_second_with_drive=(saved["tokens"]-before)/elapsed)
    finally:
        lock(drive_run, release=True, owner=owner)
