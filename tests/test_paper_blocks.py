import hashlib

import numpy as np
import pytest
import torch

from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.tokenizer import ByteBPE
from model_as_a_paper.training import read_checkpoint, train
from test_training import config


def make_corpus(tmp_path, *, test_only=True):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from scripts.pack_paper_blocks import pack
    tok = ByteBPE(capacity=300)
    rows = []
    for i, split in enumerate(["train", "validation", "train", "test"]):
        text = f"Paper {i}. " * (3+i)
        ids = np.array([tok.bos_id, *tok.encode(text), tok.eos_id])
        row = dict(paper_id=str(i), group_id=f"group:{i}", split=split, kind="paper",
                   source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   source_kind="test_fixture" if test_only else "arxiv",
                   version="fixture", license="fixture", source_repo="fixture", source_revision="fixture",
                   source_file="fixture", research_basis="fixture", research_basis_status="explicit-license",
                   rights_jurisdiction="fixture", license_conditions="fixture")
        rows.append((row,ids))
    output = tmp_path/"blocks"
    pack(rows, tok, output, 40, "fixture", test_only=test_only)
    return output, rows


def test_paper_block_windows_cover_all_targets_and_verify_files(tmp_path):
    path, rows = make_corpus(tmp_path)
    data = Corpus(path)
    ds = WindowDataset(data, "train", 16)
    seen = []
    for i in range(len(ds)):
        x, y, sizes = ds[i]
        active = y != -100
        seen.extend(y[active].tolist())
        assert all(sizes[~active] == 0) and all(x[~active] == data.tokenizer.pad_id)
    assert seen == [int(i) for row,ids in rows if row["split"]=="train" for i in ids[1:]]
    del ds, data
    bad = next((path/"blocks").glob("*"))
    raw = bytearray(bad.read_bytes()); raw[0] ^= 1; bad.write_bytes(raw)
    corrupt = Corpus(path)
    with pytest.raises(ValueError, match="checksum"):
        for spec in corrupt.manifest["blocks"]:
            corrupt.blocks.read(spec["start"], spec["start"]+1)


def test_block_record_summaries_use_arrow_without_materializing_rows(tmp_path, monkeypatch):
    path, rows = make_corpus(tmp_path, test_only=False)
    data = Corpus(path)

    import json
    from model_as_a_paper.data import digest
    from scripts import colab_paper_data
    audit = dict(revision=colab_paper_data.REVISION, corpus_sha256=digest(path/'manifest.json'),
                 split_counts=data.manifest['split_counts'], research_basis_counts={'explicit-license': 4})
    (path/'research_audit.json').write_text(json.dumps(audit))

    def unexpected_iteration(_self):
        raise AssertionError("block record summaries must use Arrow columns")

    monkeypatch.setattr(type(data.records), "__iter__", unexpected_iteration)

    assert set(data.record_unique_values("split")) == {"train", "validation", "test"}
    assert data.record_value_counts("split") == {"train": 2, "validation": 1, "test": 1}
    from scripts.evaluate_paper_continuations import split_records
    assert list(split_records(data, "validation", ["paper_id"])) == [{"paper_id": "1"}]
    data.require_holdouts()
    assert colab_paper_data.release_audit(path, False) == audit

    from model_as_a_paper.readiness import preflight
    cfg = config()
    assert preflight(cfg, path)['train_documents'] == 2

    from model_as_a_paper.model import ModelConfig
    from model_as_a_paper.training import (TrainConfig, Trainer, collect_holdouts,
                                           protect_holdouts)
    heldouts = collect_holdouts(data)
    assert heldouts['paper_ids'] == ['1', '3']
    protect_holdouts(data, heldouts)
    with pytest.raises(ValueError, match='held-out'):
        protect_holdouts(data, {'paper_ids': ['0'], 'group_ids': [], 'source_hashes': []})
    with pytest.raises(ValueError, match='held-out'):
        protect_holdouts(data, {'paper_ids': [], 'group_ids': ['group:0'], 'source_hashes': []})
    with pytest.raises(ValueError, match='held-out'):
        protect_holdouts(data, {'paper_ids': [], 'group_ids': [],
                                'source_hashes': [rows[0][0]['source_sha256']]})
    Trainer(data, ModelConfig(**cfg['model']), TrainConfig(**cfg['training']))


def test_arrow_holdout_filters_match_row_semantics_for_null_splits():
    import pyarrow as pa
    from types import SimpleNamespace
    from model_as_a_paper.paper_blocks import BlockRecords
    from model_as_a_paper.training import collect_holdouts, protect_holdouts

    table = pa.table({
        'split': ['validation', 'test', None],
        'paper_id': ['held-v1', 'held-v2', 'unassigned'],
        'group_id': ['g-validation', 'g-test', 'g-unassigned'],
        'source_sha256': ['h-validation', 'h-test', 'h-unassigned'],
    })
    corpus = SimpleNamespace(blocks=SimpleNamespace(records=BlockRecords(table)),
                             records=BlockRecords(table))
    heldouts = collect_holdouts(corpus)
    assert heldouts['paper_ids'] == ['held-', 'unassigned']
    protect_holdouts(corpus, heldouts)


def test_verified_partition_pack_skips_redundant_full_token_scans(tmp_path, monkeypatch):
    from scripts import pack_paper_blocks as blocks
    tok = ByteBPE(capacity=300)
    text = "Receipt verified paper text. " * 8
    ids = np.asarray([tok.bos_id, *tok.encode(text), tok.eos_id])
    rows = []
    for split in ("train", "validation", "test"):
        row_text = text + split
        row = dict(paper_id=split, group_id=split, split=split, kind="paper",
                   source_sha256=hashlib.sha256(row_text.encode()).hexdigest(), source_kind="arxiv",
                   version="v1", license="CC-BY", source_repo="fixture", source_revision="fixed",
                   source_file="000.parquet", research_basis="fixture receipt", research_basis_status="explicit-license",
                   rights_jurisdiction="JP", license_conditions="attribution")
        row_ids = np.asarray([tok.bos_id, *tok.encode(row_text), tok.eos_id])
        rows.append((row, row_ids))
    # finalize_research_corpus verifies the source receipts and tokenizer hash
    # before passing token_ids_verified=True. This route avoids rescanning each
    # memmap slice with np.max/np.min immediately before writing it a third time.
    def unexpected_validation(*_args):
        raise AssertionError("verified token partitions were redundantly scanned")
    monkeypatch.setattr(blocks, "_validate_token_ids", unexpected_validation)
    out = tmp_path / "verified"
    blocks.pack(rows, tok, out, 1024, "receipt-bound", token_ids_verified=True)
    assert Corpus(out).manifest["split_counts"]["train"] == 1


def test_block_training_restores_partial_window_and_optimizer(tmp_path):
    data, _ = make_corpus(tmp_path)
    cfg = config()
    cfg["training"].update(seq_len=16, long_seq_len=None, batch_tokens=7)
    def run(dest, steps, resume=False):
        return train(cfg, data, dest, steps=steps, seconds=300, resume=resume, allow_test_data=True)
    run(tmp_path/"continuous", 5)
    run(tmp_path/"resumed", 2)
    mid = read_checkpoint(tmp_path/"resumed")
    assert mid["streams"]["new:16"]["pending"] is not None
    run(tmp_path/"resumed", 3, True)
    a, b = (read_checkpoint(tmp_path/p) for p in ("continuous","resumed"))
    assert a["counters"] == b["counters"] and b["counters"]["tokens"] == 35
    assert a["streams"] == b["streams"]
    assert all(torch.equal(t, b["model"][k]) for k,t in a["model"].items())
    for key, state in a["optimizer"]["state"].items():
        assert all(torch.equal(t,b["optimizer"]["state"][key][name]) for name,t in state.items())


@pytest.mark.parametrize("pause,short,long", [(2, 16, 32), (3, 16, 32), (2, 13, 29)])
def test_context_switch_covers_every_train_target_once_after_resume(tmp_path, monkeypatch, pause, short, long):
    """Observe the actual optimizer targets, including a tail split across updates."""
    from model_as_a_paper import training

    path, _ = make_corpus(tmp_path)
    data = Corpus(path)
    expected = [i for r in data.records if r["split"] == "train"
                for i in range(r["start"] + 1, r["end"])]
    cfg = config()
    cfg["training"].update(batch_tokens=11, switch_after_tokens=22, seq_len=short, long_seq_len=long)
    original_get = WindowDataset.__getitem__
    original_loss = training.F.cross_entropy
    seen = []

    def with_positions(dataset, index):
        x, y, sizes = original_get(dataset, index)
        start, stop = dataset.windows[index]
        # This tiny fixture fits in the vocabulary. Give every target a unique
        # position label so repeated text cannot conceal a skipped position.
        y[:stop-start-1] = np.arange(start+1, stop)
        return x, y, sizes

    def record_targets(logits, targets, **kwargs):
        seen.extend(targets[targets != -100].tolist())
        return original_loss(logits, targets, **kwargs)

    monkeypatch.setattr(WindowDataset, "__getitem__", with_positions)
    monkeypatch.setattr(training.F, "cross_entropy", record_targets)

    def run(name, steps, resume=False):
        return train(cfg, path, tmp_path/name, steps=steps, token_limit=len(expected),
                     seconds=120, resume=resume, allow_test_data=True)

    run("continuous", 100)
    uninterrupted = seen.copy()
    seen.clear()
    run("resumed", pause)
    run("resumed", 100, resume=True)
    assert sorted(seen) == expected
    assert seen == uninterrupted
    first, last = (read_checkpoint(tmp_path/name) for name in ("continuous", "resumed"))
    assert last["counters"]["tokens"] == len(expected)
    assert last["streams"] == first["streams"]
    for key, value in first["model"].items():
        assert torch.equal(value, last["model"][key])


def test_context_sampler_rejects_valid_but_miscounted_resume_position(tmp_path):
    from model_as_a_paper.model import ModelConfig
    from model_as_a_paper.training import TrainConfig, Trainer

    data, _ = make_corpus(tmp_path)
    cfg = config()
    worker = Trainer(Corpus(data), ModelConfig(**cfg["model"]), TrainConfig(**cfg["training"]),
                     allow_test_data=True)
    worker.step(target_tokens=3)
    state = worker.state_dict()
    state["streams"]["new:16"]["offset"] -= 1
    with pytest.raises(ValueError, match="sampler and token counters"):
        worker.load_state_dict(state)
    state["streams"].clear()
    with pytest.raises(ValueError, match="sampler and token counters"):
        worker.load_state_dict(state)


def test_drive_corpus_disconnect_leaves_no_release_and_retry_verifies_blocks(tmp_path, monkeypatch):
    source, _ = make_corpus(tmp_path)
    from scripts import colab_paper_data as drive
    target = tmp_path/"drive"/"qualification-corpus"
    sidecar = "qualification-audit.json"
    (source/sidecar).write_text("{}")
    original = drive.install_file
    def interrupt(src, dst, expected):
        if src.name == "manifest.json":
            raise OSError("injected disconnect")
        original(src, dst, expected)
    with monkeypatch.context() as m:
        m.setattr(drive, "install_file", interrupt)
        with pytest.raises(OSError, match="injected disconnect"):
            drive.publish_corpus(source, target, extra=(sidecar,))
    assert not target.exists()
    drive.publish_corpus(source, target, extra=(sidecar,))
    assert Corpus(target).fingerprint == Corpus(source).fingerprint
    (target/sidecar).write_text("replaced")
    with pytest.raises(ValueError, match="damaged release"):
        drive.publish_corpus(source, target, extra=(sidecar,))
