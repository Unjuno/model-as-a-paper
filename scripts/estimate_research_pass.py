"""Estimate screened train targets using the existing stratified pilot and its actual tokenizer."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, variance

import duckdb

from model_as_a_paper.data import Corpus
from scripts.inventory_paper_text import sha256, write_json


def estimate(path, scope_path):
    data = Corpus(path)
    report = json.loads((path/"research_pilot.json").read_text())
    scope = json.loads(scope_path.read_text())
    index = scope_path.parent/scope["index_file"]
    if (report["corpus_sha256"] != data.fingerprint or report["scope_sha256"] != sha256(scope_path)
            or sha256(index) != scope["index_sha256"]):
        raise ValueError("pilot or research ledger changed")
    with duckdb.connect() as db:
        db.read_parquet(str(index)).create_view("candidate")
        populations = dict(db.execute("""
            SELECT shard, count(*) FROM candidate
            WHERE previous_split IS NULL AND basis IS NOT NULL AND split='train' GROUP BY shard
        """).fetchall())
    retained = defaultdict(list)
    for row in data.records:
        if row["split"] == "train":
            retained[Path(row["source_file"]).name].append(row["end"]-row["start"]-1)
    total = uncertainty = 0.
    draws = observations = 0
    for part in report["parts"]:
        name = part["file"].removesuffix(".jsonl")
        pop = populations.pop(name, 0)
        n = min(part["identity"][1], pop)
        values = retained[name]
        if part["counts"].get("train", 0) != len(values) or len(values) > n:
            raise ValueError("pilot coverage is inconsistent with the training frame")
        if n:
            observations += len(values)
            values = values + [0]*(n-len(values))
            total += pop*mean(values)
            if n < pop:
                uncertainty += pop**2*(1-n/pop)*variance(values)/n
            draws += n
    if populations:
        raise ValueError("training strata absent from the pilot")
    return dict(scope_sha256=report["scope_sha256"], pilot_sha256=data.fingerprint,
                tokenizer_sha256=data.tokenizer.fingerprint, allocated_train_draws=draws,
                measured_train_papers=observations, measured_train_targets=sum(map(sum, retained.values())),
                estimated_target_tokens=round(total), design_standard_error=round(math.sqrt(uncertainty)),
                scope="Previously untrained research-use candidates under the qualification pilot body gate. "
                      "Rejected draws have zero targets. Final body and near-duplicate decisions may change the total.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "scope", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = estimate(args.pilot, args.scope)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
