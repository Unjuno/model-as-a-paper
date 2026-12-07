"""Check saved paper tokens against their source Parquet and audit committed training logs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

import pyarrow.parquet as pq

from model_as_a_paper.data import Corpus, canonical_id, digest
from model_as_a_paper.training import read_checkpoint


def shingles(text):
    words = re.findall(r"[a-z]+|\d+", text.lower())
    return {
        hashlib.blake2b(" ".join(gram).encode(), digest_size=8).digest()
        for gram in zip(words, words[1:], words[2:], words[3:], words[4:])
    }


def overlap_scores(records, observed):
    max_jaccard = 0
    near_duplicates = pairs = 0
    for index, a in enumerate(records):
        left = observed[a["paper_id"]]
        for b in records[index + 1:]:
            if a["split"] == b["split"]:
                continue
            right = observed[b["paper_id"]]
            shared = len(left & right)
            score = shared / max(1, len(left) + len(right) - shared)
            pairs += 1
            near_duplicates += score >= .8
            max_jaccard = max(max_jaccard, score)
    return pairs, near_duplicates, max_jaccard


def audit_corpus(corpus, parquet):
    by_id = {r["paper_id"]: r for r in corpus.records}
    if len(by_id) != len(corpus.records):
        raise ValueError("multiple rows for the same paper in the saved sample")
    split_values = defaultdict(lambda: defaultdict(set))
    for row in corpus.records:
        for field, value in (("paper_id", canonical_id(row["paper_id"])), ("group", row["group_id"]),
                             ("text_sha256", row["source_sha256"])):
            split_values[field][value].add(row["split"])
    overlap = {field: sum(len(s) > 1 for s in values.values()) for field, values in split_values.items()}
    if any(overlap.values()):
        raise ValueError("cross-split identity or text overlap")
    train_ids = {r["paper_id"] for r in corpus.records if r["split"] == "train"}
    if not set(corpus.manifest["tokenizer_training_paper_ids"]).issubset(train_ids):
        raise ValueError("held-out paper in tokenizer input")
    observed = {}
    structure = defaultdict(Counter)
    columns = ["paper_id", "text", "text_sha256", "license"]
    source = pq.ParquetFile(parquet)
    try:
        for batch in source.iter_batches(columns=columns, batch_size=32):
            for row in batch.to_pylist():
                pid = row["paper_id"]
                if pid not in by_id:
                    continue
                if pid in observed:
                    raise ValueError(f"duplicate source ID {pid}")
                record = by_id[pid]
                ids = corpus.tokens[record["start"]:record["end"]]
                body = corpus.tokenizer.decode(ids[1:-1].tolist())
                if (record["kind"] != "paper" or row["text"] != body
                        or row["license"] != record["license"]
                        or row["text_sha256"] != record["source_sha256"]
                        or hashlib.sha256(body.encode()).hexdigest() != row["text_sha256"]
                        or ids[0] != corpus.tokenizer.bos_id or ids[-1] != corpus.tokenizer.eos_id):
                    raise ValueError(f"source or token reconstruction mismatch for {pid}")
                observed[pid] = shingles(body)
                counts = structure[record["split"]]
                counts["papers"] += 1
                counts["target_tokens"] += len(ids) - 1
                counts["with_abstract_environment"] += r"\begin{abstract}" in body
                counts["with_section_command"] += bool(re.search(r"\\section\s*\*?\s*\{", body))
                counts["with_document_class"] += r"\documentclass" in body
    finally:
        source.close()
    if set(observed) != set(by_id):
        raise ValueError("saved papers missing from source")
    pairs, near_duplicates, max_jaccard = overlap_scores(corpus.records, observed)
    return {
        "corpus_sha256": corpus.fingerprint, "source_parquet_sha256": digest(parquet),
        "source_revisions": sorted({r["source_revision"] for r in corpus.records}),
        "source_files": sorted({r["source_file"] for r in corpus.records}),
        "paper_bodies_reconstructed_and_matched": len(observed), "by_split": dict(structure),
        "licenses": dict(Counter(r["license"] for r in corpus.records)),
        "unknown_paper_version": sum(not r.get("version") for r in corpus.records),
        "cross_split_overlaps": overlap,
        "extra_rows_same_text_hash": len(by_id) - len(split_values["text_sha256"]),
        "cross_split_pairs": pairs, "pairs_with_jaccard_at_least_0.8": near_duplicates,
        "max_cross_split_jaccard": max_jaccard,
        "jaccard_units": "distinct lowercase ASCII word/number 5-grams, 64-bit BLAKE2b hashes",
        "tokenizer_declared_input_ids_all_in_train": True,
    }


def audit_log(path, corpus):
    state = read_checkpoint(path)
    if state["corpora"]["new"] != corpus.fingerprint:
        raise ValueError("training corpus does not match the checkpoint")
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    last_tokens = 0
    for step, row in enumerate(rows, 1):
        if row["steps"] != step or row["tokens"] != last_tokens + row["input_tokens"]:
            raise ValueError("missing update or inconsistent token count")
        if not all(math.isfinite(row[key]) for key in ("loss", "gradient_norm", "learning_rate")):
            raise ValueError("non-finite training metric")
        last_tokens = row["tokens"]
    if last_tokens != state["counters"]["tokens"] or len(rows) != state["counters"]["steps"]:
        raise ValueError("log does not end at the committed checkpoint")
    validation = [(r["tokens"], r["validation_nll"]) for r in rows if "validation_nll" in r]
    if not validation or not all(math.isfinite(v) for _, v in validation):
        raise ValueError("missing or non-finite validation trace")
    return {
        "checkpoint_sha256": state["_sha256"], "updates": len(rows), "training_tokens": last_tokens,
        "first_100_mean_loss": mean(r["loss"] for r in rows[:100]),
        "last_100_mean_loss": mean(r["loss"] for r in rows[-100:]), "last_loss": rows[-1]["loss"],
        "partial_validation_count": len(validation), "partial_validation_first": validation[0],
        "partial_validation_min": min(validation, key=lambda pair: pair[1]),
        "partial_validation_last": validation[-1],
        "validation_window_limit": state["train_config"]["evaluation_max_windows"],
        "max_gradient_norm": max(r["gradient_norm"] for r in rows), "log_sha256": digest(path / "metrics.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "source-parquet", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    corpus = Corpus(args.corpus)
    report = {"data": audit_corpus(corpus, args.source_parquet), "training": audit_log(args.run, corpus)}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
