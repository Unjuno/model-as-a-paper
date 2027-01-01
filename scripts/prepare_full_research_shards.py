"""Prepare missing full-corpus partitions using a bounded number of CPU workers.

This module is launched as a separate CLI process by the Colab notebook. That
keeps worker creation away from the CUDA-initialized notebook kernel while
allowing two independent parquet shards to be downloaded, screened and
tokenized at once. Each Drive partition is published receipt-last so a
disconnect leaves the previous verified receipts reusable.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

from model_as_a_paper.data import Corpus
from scripts.census_paper_bodies import census_shard
from scripts.colab_paper_data import REVISION, install_file
from scripts.inventory_paper_text import sha256
from scripts.tokenize_research_shards import tokenize


def prepare_one(job):
    entry, revision, scope, index, tokenizer, partitions, work = job
    name = entry["file"]
    part = partitions/Path(name).stem
    receipt_path = part/"receipt.json"
    tokenizer_hash = Corpus(tokenizer.parent).tokenizer.fingerprint
    identity = [entry["upstream_sha256"], scope["index_sha256"], tokenizer_hash, "body-screen-v2"]
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        census_path = part/"body-census.json"
        census = json.loads(census_path.read_text())
        if (receipt["identity"] == identity and all(sha256(part/k) == h for k, h in receipt["files"].items())
                and census["source_sha256"] == entry["upstream_sha256"] and census["revision"] == revision
                and census["row_stats_sha256"] == sha256(part/"body-stats.parquet")):
            return receipt
        raise ValueError(f"existing partition is incomplete or mismatched: {name}")

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        census_dir = scratch/"census"
        census_dir.mkdir()
        census = census_shard(entry, revision, scratch, census_dir)
        receipt = tokenize((entry, scope, index, tokenizer, scratch, scratch))
        local = scratch/Path(name).stem
        for filename, digest in receipt["files"].items():
            install_file(local/filename, part/filename, digest)
        install_file(census_dir/name, part/"body-stats.parquet", census["row_stats_sha256"])
        census_json = census_dir/Path(name).with_suffix(".json")
        install_file(census_json, part/"body-census.json", sha256(census_json))
        # The receipt is the visibility marker; publish it only after every
        # partition and census sidecar is durable and checksum-verified.
        install_file(local/"receipt.json", receipt_path, sha256(local/"receipt.json"))
    print(f"Completed source partition {name}", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--partitions", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int, choices=(1, 2))
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text())
    scope = json.loads(args.scope.read_text())
    index = args.scope.parent/scope["index_file"]
    if (inventory["revision"] != scope["revision"] or scope["revision"] != REVISION
            or sha256(index) != scope["index_sha256"]):
        raise ValueError("pinned inventory and research-use scope do not match")
    args.partitions.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    jobs = [
        (entry, scope["revision"], scope, index, args.tokenizer, args.partitions, args.work)
        for entry in inventory["shards"]
        if not (args.partitions/Path(entry["file"]).stem/"receipt.json").is_file()
    ]
    if not jobs:
        print(json.dumps({"completed": 0, "workers": 0}))
        return
    workers = min(args.workers, len(jobs))
    context = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(prepare_one, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            print(f"Verified source partitions {len(results)} / {len(jobs)} in this batch", flush=True)
    print(json.dumps({"completed": len(results), "workers": workers}))


if __name__ == "__main__":
    main()
