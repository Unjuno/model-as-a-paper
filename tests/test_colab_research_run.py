import json
from types import SimpleNamespace

from model_as_a_paper.data import Corpus
from model_as_a_paper.training import train
from scripts import colab_research_run as colab
from scripts.colab_checkpoint import restore
from test_paper_blocks import make_corpus
from test_training import config


def test_notebook_session_persists_initial_and_resumes_into_a_fresh_directory(tmp_path, monkeypatch):
    data, _ = make_corpus(tmp_path)
    cfg = config()
    cfg["training"].update(seq_len=16, long_seq_len=None, batch_tokens=7)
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
    run1, a = colab.run_session(cfg, data, drive, work, token_limit=14, **knobs)
    run2, b = colab.run_session(cfg, data, drive, work, token_limit=35, **knobs)
    assert run1 != run2 and a["restored_tokens"] == 0 and a["saved_tokens"] == 14
    assert b["restored_tokens"] == 14 and b["saved_tokens"] == 35
    assert b["session_updates"] == 3 and b["session_median_tokens_per_second"] > 0
    cached_run, cached = colab.run_session(cfg, data, drive, work, token_limit=35, **knobs)
    assert cached["reused_checkpoint"] and cached["session_updates"] == 0
    assert cached["session_median_tokens_per_second"] is None
    colab.discard_local_copy(cached_run, drive, work)
    assert not cached_run.exists() and run1.exists() and run2.exists()
    assert restore(drive, tmp_path/"zero", pointer_name="initial.json")["tokens"] == 0
    assert restore(drive, tmp_path/"after")["tokens"] == 35
    assert not (drive/".training-writer.lock").exists()

    import model_as_a_paper.cli as cli
    from scripts import evaluate_paper_continuations as comparison
    real_load = cli.load_model
    monkeypatch.setattr(cli, "load_model", lambda path, device: real_load(path, "cpu"))
    def private_samples(*args):
        return [dict(text="private fixture", repeated_fourgram_fraction=0.25)]
    monkeypatch.setattr(comparison, "sample_continuations", private_samples)
    observation = colab.observe_checkpoint(run2, drive)
    assert observation["repeated_fourgram_fractions"] == [0.25]
    assert "private fixture" not in json.dumps(observation)
    private = json.loads((drive/observation["private_file"]).read_text())
    assert private["samples"][0]["text"] == "private fixture"
    monkeypatch.setattr(cli, "load_model", lambda *args: 1/0)
    assert colab.observe_checkpoint(run2, drive) == observation
