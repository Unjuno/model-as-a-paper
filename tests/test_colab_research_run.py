import json
from types import SimpleNamespace

import pytest

from model_as_a_paper.data import Corpus
from model_as_a_paper.training import train
from scripts import colab_research_run as colab
from scripts.colab_checkpoint import restore
from test_paper_blocks import make_corpus
from test_training import config


def test_progress_reports_only_evaluated_steps_and_keeps_private_fields_out(tmp_path):
    data, _ = make_corpus(tmp_path, test_only=False)
    cfg = config()
    cfg['training'].update(seq_len=16, long_seq_len=None, batch_tokens=7,
                           evaluation_interval_steps=2, evaluation_max_windows=1)
    progress = []
    train(cfg, data, tmp_path/'run', steps=5, token_limit=35, seconds=60,
          device='cpu', on_evaluation=progress.append)
    assert [row['tokens'] for row in progress] == [14, 28]
    assert all(row['validation_windows'] == 1 and row['validation_nll'] > 0 for row in progress)
    assert not any('text' in row or 'prompt' in row for row in progress)


def test_step_timer_reports_actual_work_when_deadline_clock_has_coarse_ticks(tmp_path, monkeypatch):
    import time
    from model_as_a_paper import training
    data, _ = make_corpus(tmp_path, test_only=False)
    cfg = config()
    cfg["training"].update(seq_len=16, long_seq_len=None, batch_tokens=7)
    # Windows can report the same monotonic tick across several tiny steps.
    monkeypatch.setattr(training, "time", SimpleNamespace(monotonic=lambda: 1.0, perf_counter=time.perf_counter))
    train(cfg, data, tmp_path/"run", steps=3, token_limit=21, device="cpu")
    rows = [json.loads(r) for r in (tmp_path/"run"/"metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(r["step_seconds"] > 0 for r in rows)


def test_notebook_session_persists_initial_and_resumes_into_a_fresh_directory(tmp_path, monkeypatch, capsys):
    data, _ = make_corpus(tmp_path)
    cfg = config()
    cfg["training"].update(seq_len=16, long_seq_len=None, batch_tokens=7,
                           evaluation_interval_steps=2, evaluation_max_windows=1)
    drive, work = tmp_path/"drive", tmp_path/"work"
    # Exercise real checkpoint and optimizer I/O using a tiny CPU fixture.
    # The actual CUDA qualification is a separately measured Colab run.
    monkeypatch.setattr(colab, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), version=SimpleNamespace(cuda="fixture")))
    def wrapper_corpus(path):
        corpus = Corpus(path)
        corpus.manifest["test_only"] = False
        return corpus
    def cpu_train(*args, **kwargs):
        kwargs.update(device="cpu", allow_test_data=True)
        return train(*args, **kwargs)
    monkeypatch.setattr(colab, "Corpus", wrapper_corpus)
    monkeypatch.setattr(colab, "train", cpu_train)
    knobs = dict(parent=None, seconds=60, microbatch=1, checkpoint_steps=2, drive_interval=120)
    # A Drive mount that appears empty must never silently reset a known run.
    with pytest.raises(ValueError, match="checkpoint changed"):
        colab.run_session(cfg, data, drive, work, token_limit=14, expected_checkpoint=(14, "0"*64), **knobs)
    assert not (drive/"committed.json").exists()
    run1, a = colab.run_session(cfg, data, drive, work, token_limit=14, pin_milestone=True, **knobs)
    for stale in [(14, "0"*64), (7, a["checkpoint_sha256"]), (0, None)]:
        with pytest.raises(ValueError, match="checkpoint changed"):
            colab.run_session(cfg, data, drive, work, token_limit=35, expected_checkpoint=stale, **knobs)
    run2, b = colab.run_session(cfg, data, drive, work, token_limit=35,
                                expected_checkpoint=(14, a["checkpoint_sha256"]), **knobs)
    assert run1 != run2 and a["restored_tokens"] == 0 and a["saved_tokens"] == 14
    assert b["restored_tokens"] == 14 and b["saved_tokens"] == 35
    assert b["session_updates"] == 3 and b["session_median_tokens_per_second"] > 0
    cached_run, cached = colab.run_session(cfg, data, drive, work, token_limit=35, **knobs)
    assert cached["reused_checkpoint"] and cached["session_updates"] == 0
    assert cached["session_median_tokens_per_second"] is None
    colab.discard_local_copy(cached_run, drive, work)
    assert not cached_run.exists() and run1.exists() and run2.exists()
    assert restore(drive, tmp_path/"zero", pointer_name="initial.json")["tokens"] == 0
    assert restore(drive, tmp_path/"milestone", pointer_name="milestone-14.json")["tokens"] == 14
    assert restore(drive, tmp_path/"after")["tokens"] == 35
    assert not (drive/".training-writer.lock").exists()

    import model_as_a_paper.cli as cli
    from scripts import evaluate_paper_continuations as comparison
    real_load = cli.load_model
    monkeypatch.setattr(cli, "load_model", lambda path, device: real_load(path, "cpu"))
    def private_samples(*args):
        return [dict(text="private fixture", repeated_fourgram_fraction=0.25, longest_same_token_run=2),
                dict(text="  ", repeated_fourgram_fraction=0.0, longest_same_token_run=1)]
    monkeypatch.setattr(comparison, "sample_continuations", private_samples)
    observation = colab.observe_checkpoint(run2, drive)
    assert observation["repeated_fourgram_fractions"] == [0.25, 0.0]
    assert observation["blank_outputs"] == 1 and observation["collapse_alert"]
    assert observation["longest_same_token_runs"] == [2, 1]
    assert "private fixture" not in json.dumps(observation)
    private = json.loads((drive/observation["private_file"]).read_text())
    assert private["samples"][0]["text"] == "private fixture"
    corpus = Corpus(data)
    initial = colab.observe_initial(drive, work, cfg, corpus)
    current = colab.observe_checkpoint(run2, drive, corpus=corpus)
    assert initial["tokens"] == 0 and current["tokens"] == 35
    assert initial["validation"]["identity"] == current["validation"]["identity"]
    assert "private fixture" not in capsys.readouterr().out
    monkeypatch.setattr(cli, "load_model", lambda *args: 1/0)
    assert colab.observe_checkpoint(run2, drive) == observation
    (drive/'committed.json').unlink()
    marker = (drive/'initial.json').read_bytes()
    with pytest.raises(ValueError, match="missing.*committed"):
        colab.run_session(cfg, data, drive, work, token_limit=42, **knobs)
    assert not (drive/'committed.json').exists()
    assert (drive/'initial.json').read_bytes() == marker
    assert not (drive/'.training-writer.lock').exists()
