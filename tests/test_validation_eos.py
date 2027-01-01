import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import compare_validation_eos as eos


def test_cpu_eos_cli_compares_only_the_same_validation_context(tmp_path, monkeypatch):
    class ValidationBlocks:
        def read(self, start, end):
            assert (start, end) == (12, 15)
            return np.array([2, 3, 0])

    records = [
        dict(split=split, paper_id=split, start=start, end=start + 5, source_sha256=split)
        for split, start in (("train", 0), ("validation", 10), ("test", 20))
    ]
    tokenizer = SimpleNamespace(eos_id=0)
    corpus = SimpleNamespace(records=records, tokenizer=tokenizer, blocks=ValidationBlocks(),
                             fingerprint="fixture", record_unique_values=lambda _: ["paper"])
    monkeypatch.setattr(eos, "Corpus", lambda _: corpus)
    monkeypatch.setattr(eos, "check_evaluation_corpus", lambda *args: None)
    monkeypatch.setattr(eos.torch, "set_num_threads", lambda _: None)

    def load(path, device):
        assert device == "cpu"
        def model(context):
            assert context.tolist() == [[2, 3]]
            values = [0., 1., 2.] if path.name == "old" else [3., 1., 2.]
            return torch.tensor([[values]]), None
        model.cfg = SimpleNamespace(max_seq_len=2)
        return model, tokenizer, {"_sha256": path.name}

    monkeypatch.setattr(eos, "load_model", load)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["eos", "--earlier", "old", "--later", "new",
                                    "--corpus", "unused", "--context", "2", "--output", str(output)])
    eos.main()
    report = json.loads(output.read_text())
    assert report["papers"] == 1 and report["split"] == "validation"
    assert report["earlier"]["rows"][0]["rank"] == 3
    assert report["later"]["rows"][0]["rank"] == 1
    assert report["paired"]["median_probability_delta"] == pytest.approx(
        torch.softmax(torch.tensor([3., 1., 2.]), dim=0)[0].item()
        - torch.softmax(torch.tensor([0., 1., 2.]), dim=0)[0].item())
    assert set(report["earlier"]["rows"][0]) == {"probability", "rank"}
