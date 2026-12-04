import hashlib

import numpy as np
import pytest
import torch

from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.tokenizer import ByteBPE
from model_as_a_paper.training import read_checkpoint, train
from test_training import config


def make_corpus(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from scripts.pack_paper_blocks import pack
    tok = ByteBPE(capacity=300)
    rows = []
    for i, split in enumerate(["train", "validation", "train", "test"]):
        text = f"Paper {i}. " * (3+i)
        ids = np.array([tok.bos_id, *tok.encode(text), tok.eos_id])
        row = dict(paper_id=str(i), group_id=f"group:{i}", split=split, kind="paper",
                   source_sha256=hashlib.sha256(text.encode()).hexdigest(), source_kind="test_fixture",
                   version="fixture", license="fixture", source_repo="fixture", source_revision="fixture",
                   source_file="fixture", research_basis="fixture", research_basis_status="explicit-license",
                   rights_jurisdiction="fixture", license_conditions="fixture")
        rows.append((row,ids))
    output = tmp_path/"blocks"
    pack(rows, tok, output, 40, "fixture", test_only=True)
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
