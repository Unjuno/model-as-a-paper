"""Run one bounded Colab training session with a persistent single writer."""
import json
from pathlib import Path
import tempfile
import time

import torch

from model_as_a_paper.data import Corpus
from model_as_a_paper.readiness import metrics_summary
from model_as_a_paper.training import TrainConfig, atomic_json, train
from scripts.colab_checkpoint import lock, restore, snapshot, verify


def training_milestones(start, limit):
    if start < 0 or limit <= 0:
        raise ValueError("invalid token range")
    early = (10_000_000, 50_000_000, 100_000_000)
    interval = 500_000_000
    for milestone in early:
        if start < milestone < limit:
            yield milestone
    for milestone in range((start//interval+1)*interval, limit, interval):
        yield milestone
    if start < limit:
        yield limit


def observe_checkpoint(local, drive_run):
    """Save full private continuations and return anonymous aggregates for the notebook."""
    from model_as_a_paper.cli import load_model
    from scripts.evaluate_paper_continuations import sample_continuations
    pointer = json.loads((local/"latest.json").read_text())
    output = drive_run/("continuations-"+pointer["sha256"]+".json")
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["checkpoint"] != pointer["sha256"]:
            raise ValueError("saved observations refer to another checkpoint")
    else:
        model, tokenizer, state = load_model(local, "cuda")
        tokens = state["counters"]["tokens"]
        del state
        samples = sample_continuations(model, tokenizer)
        latest_validation = None
        log = local/"metrics.jsonl"
        if log.is_file():
            for line in log.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "validation_nll" in row and row["tokens"] <= tokens:
                    latest_validation = {k:row[k] for k in ("tokens","validation_nll","validation_windows")}
        report = dict(checkpoint=pointer["sha256"], tokens=tokens, private_file=output.name,
                      sampled_validation=latest_validation, samples=samples)
        atomic_json(output, report)
    return dict(tokens=report["tokens"], private_file=output.name, validation=report["sampled_validation"],
                repeated_fourgram_fractions=[s["repeated_fourgram_fraction"] for s in report["samples"]])


def run_session(config, data, drive_run, work, *, parent, token_limit, seconds,
                microbatch, checkpoint_steps, drive_interval, step_limit=None, compile_model=False):
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("a CUDA GPU is required before training")
    if min(token_limit, seconds, microbatch, checkpoint_steps, drive_interval) <= 0:
        raise ValueError("positive training and persistence limits are required")
    corpus = Corpus(data)
    corpus.require_holdouts()
    if corpus.manifest["test_only"] or corpus.blocks is None:
        raise ValueError("expected real research paper blocks")
    expected = dict(expected_config=TrainConfig(**config["training"]).to_dict(),
                    expected_tokenizer=corpus.tokenizer.fingerprint,
                    expected_corpora={"new": corpus.fingerprint, "replay": None})
    del corpus
    started = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    lock(drive_run)
    try:
        # An interrupted invocation can leave its temporary files for investigation.
        # Read the durable pointer only after acquiring the common run lock.
        local = Path(tempfile.mkdtemp(prefix="colab-session-", dir=work))/"run"
        pointer = drive_run/"committed.json"
        resume = pointer.is_file()
        prior = restore(drive_run, local, **expected) if resume else None
        before = prior["tokens"] if prior else 0
        initial_pointer = drive_run/"initial.json"
        if resume and before == 0 and not initial_pointer.exists():
            atomic_json(initial_pointer, json.loads(pointer.read_text()))
        if before < token_limit:
            last_upload = time.monotonic()
            def publish_if_due():
                nonlocal last_upload
                first = not pointer.exists()
                if first or time.monotonic() - last_upload >= drive_interval:
                    snapshot(local, drive_run)
                    if first:
                        atomic_json(initial_pointer, json.loads(pointer.read_text()))
                    last_upload = time.monotonic()
            remaining = seconds - (time.monotonic()-started)
            if remaining <= 0:
                raise TimeoutError("session time budget elapsed during checkpoint verification")
            result = train(config, data, local, steps=step_limit or token_limit-before, token_limit=token_limit,
                           seconds=remaining, device="cuda", resume=resume, init_from=None if resume else parent,
                           micro_batch_size=microbatch, checkpoint_steps=checkpoint_steps,
                           compile_model=compile_model, on_save=publish_if_due)
            saved = snapshot(local, drive_run)
            if saved["tokens"] != result["tokens"] or saved["steps"] != result["steps"]:
                raise ValueError("Drive snapshot counters disagree with the completed run")
        else:
            saved = prior
        stats = metrics_summary(local) if saved["steps"] else {}
        with (local/"metrics.jsonl").open(encoding="utf-8") as f:
            peak = max(((json.loads(line).get("cuda_peak_memory_mib") or 0) for line in f if line.strip()), default=0)
        elapsed = time.monotonic()-started
        return local, dict(**stats, restored_tokens=before, saved_tokens=saved["tokens"],
                           checkpoint_sha256=saved["sha256"], peak_cuda_memory_mib=peak,
                           compile_model=compile_model,
                           elapsed_with_drive_seconds=elapsed,
                           tokens_per_second_with_drive=(saved["tokens"]-before)/elapsed)
    finally:
        lock(drive_run, release=True)
