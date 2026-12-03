"""Compare two checkpoints on every held-out target and on fixed paper continuations."""
import argparse
from collections import Counter
from itertools import groupby
import json
import os
from pathlib import Path

import torch

from model_as_a_paper.cli import load_model
from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.training import evaluate, generate


PROMPTS = (
    r"\begin{abstract}" + "\nWe study the conditions under which",
    r"\section{Introduction}" + "\nA central question in statistical physics is",
    r"\section{Methods}" + "\nWe consider a finite graph with",
    r"\section{Discussion}" + "\nThese observations suggest that",
)
SEED = 17


class PaperWindows:
    def __init__(self, dataset, start, stop, paper_id):
        self.dataset = dataset
        self.start, self.stop = start, stop
        self.identity = f"{dataset.identity}:{paper_id}"

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        return self.dataset[self.start + index]


def score_split(model, corpus, split, seq_len):
    dataset = WindowDataset(corpus, split, seq_len)
    papers = []
    cursor = 0
    for record in corpus.records:
        if record["split"] != split:
            continue
        start = cursor
        while cursor < len(dataset) and dataset.windows[cursor][0] < record["end"]:
            cursor += 1
        result = evaluate(model, PaperWindows(dataset, start, cursor, record["paper_id"]))
        if result["targets"] != record["end"] - record["start"] - 1:
            raise ValueError("held-out target coverage mismatch")
        papers.append(dict(paper_id=record["paper_id"], **result))
        print(split, record["paper_id"], result["windows"], "windows", flush=True)
    targets = sum(row["targets"] for row in papers)
    size = sum(row["content_bytes"] for row in papers)
    if cursor != len(dataset) or not size:
        raise ValueError("incomplete split")
    return {
        "windows": cursor, "targets": targets, "content_bytes": size,
        "nll": sum(row["nll"] * row["targets"] for row in papers) / targets,
        "bpb": sum(row["bpb"] * row["content_bytes"] for row in papers) / size,
        "papers": papers,
    }


def sample_continuations(model, tokenizer):
    rows = []
    for prompt in PROMPTS:
        for temperature in (0.0, 0.8):
            torch.manual_seed(SEED)
            result = generate(model, tokenizer, prompt, 192, temperature, question=False)
            tokens = result.pop("generated_ids")
            if tokens and tokens[-1] == tokenizer.eos_id:
                tokens = tokens[:-1]
            grams = Counter(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
            count = grams.total()
            rows.append(dict(
                prompt=prompt, temperature=temperature, seed=SEED, new_tokens=len(tokens),
                longest_same_token_run=max((sum(1 for _ in g) for _, g in groupby(tokens)), default=0),
                repeated_fourgram_fraction=(1 - len(grams) / count) if count else None,
                **result,
            ))
    return rows


def compare_checkpoint(path, corpus, device, splits):
    model, tokenizer, state = load_model(path, device)
    if (state["corpora"]["new"] != corpus.fingerprint
            or tokenizer.fingerprint != corpus.tokenizer.fingerprint):
        raise ValueError("checkpoint and evaluation corpus differ")
    seq_len = state["train_config"]["seq_len"]
    report = {"sha256": state["_sha256"], "counters": state["counters"],
              "seq_len": seq_len, "parameters": model.parameter_count()}
    del state
    report["continuations"] = sample_continuations(model, tokenizer)
    for split in splits:
        report[split] = score_split(model, corpus, split, seq_len)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--include-test", action="store_true",
                        help="open the held-out test split for a final comparison")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    corpus = Corpus(args.corpus)
    if any(row["kind"] != "paper" for row in corpus.records):
        raise ValueError("expected paper-only corpus")
    report = {"corpus_sha256": corpus.fingerprint, "tokenizer_sha256": corpus.tokenizer.fingerprint,
              "device": args.device, "torch": str(torch.__version__), "dtype": "float32",
              "mode": "continuation without a question separator", "max_new_tokens": 192}
    splits = ("validation", "test") if args.include_test else ("validation",)
    for label in ("earlier", "later"):
        report[label] = compare_checkpoint(getattr(args, label), corpus, args.device, splits)
    if report["earlier"]["seq_len"] != report["later"]["seq_len"]:
        raise ValueError("checkpoints were scored with different context lengths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.output)


if __name__ == "__main__":
    main()
