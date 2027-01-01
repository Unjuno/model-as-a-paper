"""Compare raw next-token EOS predictions at fixed validation paper endings."""
import argparse
import hashlib
import heapq
from pathlib import Path
from statistics import median

import torch

from model_as_a_paper.cli import load_model
from model_as_a_paper.data import Corpus
from model_as_a_paper.training import atomic_json
from scripts.evaluate_paper_continuations import check_evaluation_corpus, split_records


def select_endings(corpus, limit, context):
    fields = ("paper_id", "source_sha256", "start", "end")
    def key(row):
        digest = hashlib.sha256(("map44m-eos-v1:" + row["source_sha256"]).encode()).digest()
        return digest, row["paper_id"]

    rows = heapq.nsmallest(limit, split_records(corpus, "validation", fields), key=key)
    if not rows:
        raise ValueError("empty validation split")
    endings = []
    for row in rows:
        start, end = row["start"], row["end"]
        first = max(start, end - context - 1)
        ids = corpus.blocks.read(first, end) if corpus.blocks else corpus.tokens[first:end]
        if len(ids) < 2 or ids[-1] != corpus.tokenizer.eos_id:
            raise ValueError("validation paper has no scoreable final EOS")
        endings.append(ids[:-1].tolist())
    return endings


@torch.inference_mode()
def score(path, corpus, endings):
    model, tokenizer, state = load_model(path, "cpu")
    check_evaluation_corpus(state, tokenizer, corpus)
    checkpoint = state["_sha256"]
    del state
    if max(map(len, endings)) > model.cfg.max_seq_len:
        raise ValueError("evaluation context exceeds model context")
    rows = []
    for ids in endings:
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
        scores = logits[0, -1].float()
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite EOS scoring logits")
        eos = scores[tokenizer.eos_id]
        probability = float(scores.softmax(dim=-1)[tokenizer.eos_id])
        rank = int((scores > eos).sum()) + 1
        rows.append({"probability": probability, "rank": rank})
    return {"checkpoint": checkpoint, "rows": rows,
            "median_probability": median(row["probability"] for row in rows),
            "median_rank": median(row["rank"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--papers", type=int, default=128)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.papers, args.context, args.threads) < 1:
        parser.error("--papers, --context and --threads must be positive")
    torch.set_num_threads(args.threads)
    corpus = Corpus(args.corpus)
    if set(corpus.record_unique_values("kind")) != {"paper"}:
        raise ValueError("expected paper-only corpus")
    endings = select_endings(corpus, args.papers, args.context)
    earlier = score(args.earlier, corpus, endings)
    later = score(args.later, corpus, endings)
    pairs = list(zip(earlier["rows"], later["rows"], strict=True))
    report = {"protocol": "map44m-eos-v1", "split": "validation", "device": "cpu",
              "torch": str(torch.__version__), "corpus": corpus.fingerprint,
              "context": args.context, "papers": len(pairs), "earlier": earlier, "later": later,
              "paired": {
                  "median_probability_delta": median(b["probability"] - a["probability"] for a, b in pairs),
                  "median_rank_delta": median(b["rank"] - a["rank"] for a, b in pairs),
              }}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
