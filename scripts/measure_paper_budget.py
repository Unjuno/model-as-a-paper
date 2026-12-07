"""Estimate a full pass from a deterministic stratified sample of the global train split."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path
from statistics import mean, variance

import duckdb
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

from model_as_a_paper.tokenizer import ByteBPE
from scripts.inventory_paper_text import sha256, write_json


def measure_shard(shard, inventory_dir, plan, index, tokenizer, n, seed, destination):
    output = destination / (shard + ".json")
    identity = [plan["index_sha256"], tokenizer.fingerprint, n, seed]
    if output.exists():
        receipt = json.loads(output.read_text())
        if receipt["identity"] == identity:
            return receipt
    # The projection retains Parquet row order. Verify ID and body digest
    # against the upstream row before using a single measured observation.
    with duckdb.connect() as db:
        db.read_parquet(str(inventory_dir / shard), file_row_number=True).create_view("projection")
        db.read_parquet(str(index)).create_view("frozen")
        chosen = db.execute("""
            SELECT p.file_row_number, f.paper_id, f.text_sha256, count(*) OVER () AS population
            FROM frozen f JOIN projection p USING(paper_id, text_sha256)
            WHERE f.shard = ? AND f.split = 'train'
            ORDER BY sha256(? || ':' || f.paper_id), f.paper_id LIMIT ?
        """, [shard, str(seed), n]).fetchall()
    if not chosen:
        return {"shard": shard, "population": 0, "rows": [], "identity": identity}
    source = f"datasets/{plan['source']}@{plan['revision']}/paper_text/{shard}"
    rows = []
    with HfFileSystem().open(source, "rb", block_size=256 * 1024) as remote:
        parquet = pq.ParquetFile(remote)
        ends = list(accumulate(parquet.metadata.row_group(g).num_rows for g in range(parquet.num_row_groups)))
        current_group = -1
        for offset, pid, expected_hash, _ in sorted(chosen):
            group = bisect_right(ends, offset)
            if group != current_group:
                table = parquet.read_row_group(group, columns=["paper_id", "text"])
                current_group = group
            local_offset = offset - (ends[group - 1] if group else 0)
            body = table["text"][local_offset].as_py()
            raw = body.encode("utf-8")
            if table["paper_id"][local_offset].as_py() != pid or hashlib.sha256(raw).hexdigest() != expected_hash:
                raise ValueError(f"source row disagrees with frozen index for {pid}")
            # Estimate training targets under the loader's existing length/
            # NUL filter. Stronger body review can lower the final population.
            keep = len(body) >= 1000 and "\x00" not in body and body.strip() != "%auto-ignore"
            rows.append({"paper_id": pid, "sha256": expected_hash, "bytes": len(raw),
                         "targets": len(tokenizer.encode(body)) + 1 if keep else 0})
    receipt = {"shard": shard, "population": chosen[0][3], "rows": rows, "identity": identity}
    write_json(output, receipt)
    print(f"{shard}: {len(rows)} train papers", flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "plan", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--per-shard", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = p.parse_args()
    if args.per_shard < 2:
        p.error("at least two draws per non-singleton stratum are needed for variance estimation")
    plan = json.loads(args.plan.read_text())
    index = args.plan.parent / plan["index_file"]
    inventory = json.loads(args.inventory.read_text())
    if sha256(args.inventory) != plan["inventory_sha256"] or sha256(index) != plan["index_sha256"]:
        raise ValueError("plan or source inventory checksum mismatch")
    tokenizer = ByteBPE.load(args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    def measure(receipt):
        return measure_shard(receipt["file"], args.inventory.parent, plan, index, tokenizer,
                             args.per_shard, args.seed, args.output)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        shards = list(workers.map(measure, inventory["shards"]))
    total = std2 = 0.0
    for shard in shards:
        values = [r["targets"] for r in shard["rows"]]
        pop = shard["population"]
        if pop:
            total += pop * mean(values)
        if len(values) < pop:
            std2 += pop**2 * (1 - len(values) / pop) * variance(values) / len(values)
    if sum(s["population"] for s in shards) != plan["split_counts"]["train"]:
        raise ValueError("sample frame does not cover the full training population")
    report = {"source": plan["source"], "revision": plan["revision"], "index_sha256": plan["index_sha256"],
              "tokenizer_sha256": tokenizer.fingerprint, "seed": args.seed, "per_shard": args.per_shard,
              "train_population": plan["split_counts"]["train"], "shards": len(shards),
              "sampled_papers": sum(len(s["rows"]) for s in shards),
              "sampled_targets": sum(r["targets"] for s in shards for r in s["rows"]),
              "estimated_target_tokens": round(total), "design_standard_error": round(math.sqrt(std2)),
              "scope": "stratified by source shard, length and NUL screening only; no full-body census"}
    write_json(args.output / "token_estimate.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
