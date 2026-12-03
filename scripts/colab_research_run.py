"""Run one bounded Colab training session with a persistent single writer."""
import json
from pathlib import Path
import tempfile
import time

import torch

from model_as_a_paper.data import Corpus
from model_as_a_paper.readiness import metrics_summary
from model_as_a_paper.training import TrainConfig, train
from scripts.colab_checkpoint import lock, restore, snapshot, verify


def run_session(config, data, drive_run, work, *, parent, token_limit, seconds,
                microbatch, checkpoint_steps, drive_interval, step_limit=None):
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
        if before < token_limit:
            last_upload = time.monotonic()
            def publish_if_due():
                nonlocal last_upload
                if time.monotonic() - last_upload >= drive_interval:
                    snapshot(local, drive_run)
                    last_upload = time.monotonic()
            result = train(config, data, local, steps=step_limit or token_limit-before, token_limit=token_limit,
                           seconds=seconds, device="cuda", resume=resume, init_from=None if resume else parent,
                           micro_batch_size=microbatch, checkpoint_steps=checkpoint_steps, on_save=publish_if_due)
            saved = snapshot(local, drive_run)
            if saved["tokens"] != result["tokens"] or saved["steps"] != result["steps"]:
                raise ValueError("Drive snapshot counters disagree with the completed run")
        else:
            saved = prior
        stats = metrics_summary(local) if saved["steps"] else {}
        with (local/"metrics.jsonl").open(encoding="utf-8") as f:
            peak = max((json.loads(line).get("cuda_peak_memory_mib", 0) for line in f if line.strip()), default=0)
        elapsed = time.monotonic()-started
        return local, dict(**stats, restored_tokens=before, saved_tokens=saved["tokens"],
                           checkpoint_sha256=saved["sha256"], peak_cuda_memory_mib=peak,
                           elapsed_with_drive_seconds=elapsed,
                           tokens_per_second_with_drive=(saved["tokens"]-before)/elapsed)
    finally:
        lock(drive_run, release=True)
