from types import SimpleNamespace

import pytest

from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.model import ModelConfig, PaperLM
from model_as_a_paper.training import evaluate
from scripts import evaluate_paper_continuations as comparison
from test_training import build, config


@pytest.mark.parametrize("interrupted", [31, 32, 33])
def test_resume_after_interrupted_evaluation_write(tmp_path, monkeypatch, interrupted):
    records = [dict(split="validation", paper_id=str(i), start=i*5, end=i*5+5)
               for i in range(35)]
    corpus = SimpleNamespace(records=records)
    monkeypatch.setattr(comparison, "WindowDataset", lambda *_: range(35))
    monkeypatch.setattr(comparison, "PaperWindows", lambda dataset, start, end, pid: int(pid))
    calls = []

    def score(model, index, batch_size):
        calls.append(index)
        return dict(targets=4, windows=1, content_bytes=5, nll=index+1, bpb=index+2)

    monkeypatch.setattr(comparison, "evaluate", score)
    expected = comparison.score_split(None, corpus, "validation", 16)
    calls.clear()
    publish = comparison.atomic_json

    def disconnect(path, rows):
        if calls[-1] == interrupted:
            raise OSError("Drive disconnected before commit")
        publish(path, rows)

    monkeypatch.setattr(comparison, "atomic_json", disconnect)
    with pytest.raises(OSError, match="Drive disconnected"):
        comparison.score_split(None, corpus, "validation", 16, progress=tmp_path)
    assert calls == list(range(interrupted+1))
    calls.clear()
    monkeypatch.setattr(comparison, "atomic_json", publish)
    resumed = comparison.score_split(None, corpus, "validation", 16, progress=tmp_path)
    assert calls == list(range(interrupted, 35))
    assert resumed == expected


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


def test_paired_author_passages_only_read_validation_and_preserve_the_token_boundary():
    import numpy as np
    from model_as_a_paper.tokenizer import ByteBPE
    from scripts.compare_validation_passages import LENGTH, select

    tok = ByteBPE()
    header = r'\section{Introduction}'
    text = (r'\begin{document}'+'\n% '+header+' ignored\n'+header+'\n'
            + 'A paper with enough words to select a deterministic shared prefix. '*8+r'\end{document}')
    tokens = np.array([tok.bos_id, *tok.encode(text), tok.eos_id])
    validation = dict(paper_id='v', split='validation', source_sha256='1'*64, start=0, end=len(tokens))
    class Blocks:
        def read(self, start, stop):
            assert (start, stop) == (1, len(tokens)-1)
            return tokens[start:stop]
    records = [dict(validation, split=s, end=len(tokens)+1) for s in ('train','test')]+[validation]
    corpus = SimpleNamespace(tokenizer=tok, blocks=Blocks(), records=records)
    (pid, section, prefix, reference), = select(corpus)
    assert (pid, section) == ('v', 'introduction') and 'ignored' not in prefix
    together = tok.encode(text[text.rindex(header):])
    assert tok.encode(prefix)+reference == together[:len(tok.encode(prefix))+LENGTH]
    corpus.blocks.read = lambda start, stop: np.array(tok.encode(r'\begin{document}Unsectioned prose.\end{document}'))
    assert select(corpus) == []


def test_paired_passage_cannot_use_the_following_section_to_fill_a_short_reference():
    from model_as_a_paper.tokenizer import ByteBPE
    from scripts.compare_validation_passages import passage

    text = (r'\begin{document}\section{Methods} A short description. '
            + r'\section{Discussion}'+' More measured observations.'*50+r'\end{document}')
    assert passage(text, 'methods', ByteBPE()) is None
    assert comparison.repeated_fourgram_fraction([1]*8) == pytest.approx(.8)
    assert comparison.repeated_fourgram_fraction([1, 2, 3]) is None



@pytest.mark.parametrize('seeds', [None, [17, 42]])
def test_paired_passage_seed_cli_preserves_default_and_runs_greedy_once(tmp_path, monkeypatch, capsys, seeds):
    import json
    import sys
    from scripts import compare_validation_passages as paired

    output = tmp_path/'private.json'
    prompt = 'private input'
    text = 'private continuation'
    calls = []
    seed_calls = []
    monkeypatch.setattr(paired, 'Corpus', lambda path: SimpleNamespace(fingerprint='corpus'))
    monkeypatch.setattr(paired, 'select', lambda corpus: [('p', 'abstract', prompt, [1, 2, 3, 4])])
    monkeypatch.setattr(paired, 'check_evaluation_corpus', lambda *args: None)
    tok = SimpleNamespace(encode=lambda value: [1], eos_id=0)
    monkeypatch.setattr(paired, 'load_model', lambda path, device: (
        SimpleNamespace(cfg=SimpleNamespace(max_seq_len=512)), tok, {'_sha256': path.name}))
    monkeypatch.setattr(paired.torch, 'manual_seed', seed_calls.append)
    monkeypatch.setattr(paired.torch, 'set_num_threads', lambda value: None)

    def generate(model, tokenizer, inputs, length, temperature, question):
        assert inputs == prompt and length == 192 and not question
        calls.append((temperature, seed_calls[-1]))
        return dict(generated_ids=[1, 2, 3, 4], finished_eos=False, text=text)

    monkeypatch.setattr(paired, 'generate', generate)
    args = ['compare', '--earlier', 'first', '--later', 'last', '--corpus', 'corpus', '--output', str(output)]
    if seeds:
        args += ['--seeds', *map(str, seeds)]
    monkeypatch.setattr(sys, 'argv', args)
    paired.main()

    report = json.loads(output.read_text(encoding='utf-8'))
    assert calls == ([(0.0, 17)] + [(0.8, seed) for seed in (seeds or [17])])*2
    assert report['earlier']['rows'] == report['later']['rows']
    rows = report['earlier']['rows']
    if seeds:
        assert report['protocol'] == 'map44m-passage-v2' and report['seeds'] == seeds
        assert [row['seed'] for row in rows] == [None, *seeds]
    else:
        assert report['protocol'] == 'map44m-passage-v1' and report['seed'] == 17
        assert all('seed' not in row for row in rows)
    summary = capsys.readouterr().out
    assert prompt not in summary and text not in summary
