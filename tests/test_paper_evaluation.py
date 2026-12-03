from types import SimpleNamespace

import pytest

from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.model import ModelConfig, PaperLM
from model_as_a_paper.training import evaluate
from scripts import evaluate_paper_continuations as comparison
from test_training import build, config


def test_aggregated_paper_scores_cover_every_target(tmp_path, monkeypatch):
    corpus = Corpus(build(tmp_path))
    model = PaperLM(ModelConfig(**config()["model"]))
    progress = tmp_path/"score-progress"
    score = comparison.score_split(model, corpus, "train", 16, progress=progress)
    whole = evaluate(model, WindowDataset(corpus, "train", 16))
    assert len(score["papers"]) == len(corpus.records)
    for field in ("targets", "content_bytes", "windows"):
        assert score[field] == whole[field]
    for field in ("nll", "bpb"):
        assert score[field] == pytest.approx(whole[field], rel=1e-7)
    def should_reuse(*args, **kwargs):
        pytest.fail("a resumed evaluation repeated completed papers")
    monkeypatch.setattr(comparison, "evaluate", should_reuse)
    assert comparison.score_split(model, corpus, "train", 16, progress=progress) == score


def test_probes_use_paper_continuation_and_exclude_eos_from_repetition(monkeypatch):
    def generate(model, tokenizer, prompt, limit, temperature, *, question):
        assert question is False
        return {"generated_ids": [3] * 8 + [tokenizer.eos_id], "text": "x" * 8}
    monkeypatch.setattr(comparison, "generate", generate)
    rows = comparison.sample_continuations(None, SimpleNamespace(eos_id=258))
    assert len(rows) == len(comparison.PROMPTS) * 2
    assert {r["temperature"] for r in rows} == {0, 0.8}
    assert all(r["new_tokens"] == 8 and r["longest_same_token_run"] == 8 for r in rows)
    assert all(r["repeated_fourgram_fraction"] == pytest.approx(0.8) for r in rows)
