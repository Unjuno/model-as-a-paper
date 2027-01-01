"""Compare two checkpoints on every held-out target and on fixed paper continuations."""
import argparse
from itertools import groupby
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from model_as_a_paper.cli import load_model
from model_as_a_paper.data import Corpus, WindowDataset
from model_as_a_paper.training import collect_holdouts, evaluate, generate, protect_holdouts
from model_as_a_paper.training import atomic_json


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


def split_records(corpus, split, columns):
    table = getattr(corpus.records, "table", None)
    if table is None:
        yield from (r for r in corpus.records if r["split"] == split)
        return
    import pyarrow.compute as pc
    selected = table.select(columns).filter(pc.equal(table["split"], split))
    for batch in selected.to_batches(max_chunksize=1024):
        yield from batch.to_pylist()


def score_split(model, corpus, split, seq_len, batch_size=1, progress=None):
    dataset = WindowDataset(corpus, split, seq_len)
    papers = []
    cursor = 0
    if progress:
        progress.mkdir(parents=True, exist_ok=True)
    saved = []
    for record in split_records(corpus, split, ["paper_id", "start", "end"]):
        start = cursor
        targets = record["end"] - record["start"] - 1
        cursor += (targets+seq_len-1)//seq_len
        block_index, offset = divmod(len(papers), 32)
        block = progress/f"{block_index:06d}.json" if progress else None
        if offset == 0:
            saved = json.loads(block.read_text(encoding="utf-8")) if block and block.is_file() else []
            if not isinstance(saved, list) or len(saved)>32:
                raise ValueError("invalid evaluation progress block")
        if offset < len(saved):
            result = saved[offset]
            if result["paper_id"] != record["paper_id"]:
                raise ValueError("evaluation progress belongs to a different paper")
        else:
            result = dict(paper_id=record["paper_id"], **evaluate(
                model, PaperWindows(dataset, start, cursor, record["paper_id"]), batch_size=batch_size))
            saved.append(result)
            # A disconnect only loses the paper currently being evaluated.
            if block:
                atomic_json(block, saved)
        if (result["targets"] != targets or result["windows"] != cursor-start
                or not math.isfinite(result["nll"]) or not math.isfinite(result["bpb"])):
            raise ValueError("held-out target coverage mismatch")
        papers.append(result)
        if len(papers)%32==0:
            print(split, len(papers), "papers", cursor, "windows", flush=True)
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


def repeated_fourgram_fraction(ids):
    count = len(ids)-3
    if count <= 0:
        return None
    distinct = set(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1-len(distinct)/count


def sample_continuations(model, tokenizer):
    rows = []
    for prompt in PROMPTS:
        for temperature in (0.0, 0.8):
            torch.manual_seed(SEED)
            result = generate(model, tokenizer, prompt, 192, temperature, question=False)
            tokens = result.pop("generated_ids")
            if tokens and tokens[-1] == tokenizer.eos_id:
                tokens = tokens[:-1]
            rows.append(dict(
                prompt=prompt, temperature=temperature, seed=SEED, new_tokens=len(tokens),
                longest_same_token_run=max((sum(1 for _ in g) for _, g in groupby(tokens)), default=0),
                repeated_fourgram_fraction=repeated_fourgram_fraction(tokens),
                **result,
            ))
    return rows


def check_evaluation_corpus(state, tokenizer, corpus, parent_corpus=None):
    if tokenizer.fingerprint != corpus.tokenizer.fingerprint:
        raise ValueError("checkpoint and evaluation tokenizer differ")
    if state["corpora"]["new"] != corpus.fingerprint:
        if (parent_corpus is None or parent_corpus.fingerprint != state["corpora"]["new"]
                or state["corpora"]["replay"] is not None or state.get("parent_checkpoint_sha256")):
            raise ValueError("cross-corpus baseline requires the verified original scratch training corpus")
        protect_holdouts(parent_corpus, collect_holdouts(corpus))


def compare_checkpoint(path, corpus, device, splits, batch_size=1, parent_corpus=None, fixed_length=None, progress_dir=None):
    model, tokenizer, state = load_model(path, device)
    check_evaluation_corpus(state, tokenizer, corpus, parent_corpus)
    seq_len = fixed_length or state["train_config"]["seq_len"]
    if not 0 < seq_len <= model.cfg.max_seq_len:
        raise ValueError("fixed evaluation context exceeds the model context")
    report = {"sha256": state["_sha256"], "counters": state["counters"],
              "seq_len": seq_len, "parameters": model.parameter_count()}
    del state
    report["continuations"] = sample_continuations(model, tokenizer)
    for split in splits:
        cache = None
        if progress_dir:
            protocol = ["paper-eval-fp32-v1", report["sha256"], corpus.fingerprint, split, seq_len,
                        batch_size, str(torch.__version__), str(device)]
            if torch.device(device).type == "cuda":
                protocol.extend([torch.cuda.get_device_name(device), torch.version.cuda])
            key = hashlib.sha256(json.dumps(protocol).encode()).hexdigest()
            cache = progress_dir/key
        report[split] = score_split(model, corpus, split, seq_len, batch_size, cache)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--include-test", action="store_true",
                        help="open the held-out test split for a final comparison")
    parser.add_argument("--earlier-training-corpus", type=Path, help="verify old train IDs before a cross-corpus comparison")
    parser.add_argument("--seq-len", type=int, help="use the same fixed evaluation length for both checkpoints")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--progress-dir", type=Path, help="persist completed papers for this exact scoring protocol")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    corpus = Corpus(args.corpus)
    if set(corpus.record_unique_values("kind")) != {"paper"}:
        raise ValueError("expected paper-only corpus")
    report = {"corpus_sha256": corpus.fingerprint, "tokenizer_sha256": corpus.tokenizer.fingerprint,
              "device": args.device, "torch": str(torch.__version__), "dtype": "float32",
              "mode": "continuation without a question separator", "max_new_tokens": 192}
    splits = ("validation", "test") if args.include_test else ("validation",)
    parent = Corpus(args.earlier_training_corpus) if args.earlier_training_corpus else None
    report["evaluation_batch_size"] = args.batch_size
    for label in ("earlier", "later"):
        report[label] = compare_checkpoint(getattr(args, label), corpus, args.device, splits, args.batch_size,
                                           parent if label == "earlier" else None, args.seq_len, args.progress_dir)
    if report["earlier"]["seq_len"] != report["later"]["seq_len"]:
        raise ValueError("checkpoints were scored with different context lengths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, args.output)


if __name__ == "__main__":
    main()
