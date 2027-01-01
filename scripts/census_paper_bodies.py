"""Measure actual UTF-8 body sizes and verify paper_text Parquet and row digests.

Only the pinned paper_text config is retrieved. Resume completed shards from
their signed-off checksums. The scratch directory can be removed after use.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.inventory_paper_text import HUB, REPO, sha256, write_json


def download_shard(entry, revision, scratch):
    path = scratch / entry["file"]
    if path.is_file() and path.stat().st_size == entry["upstream_bytes"] and sha256(path) == entry["upstream_sha256"]:
        return path
    remote = f"{HUB}/datasets/{REPO}/resolve/{revision}/paper_text/{path.name}"
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        staged = Path(tmp) / path.name
        try:
            with urlopen(remote, timeout=120) as src, staged.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024**2)
        except OSError as error:
            code = getattr(error, "code", type(error).__name__)
            raise RuntimeError(f"download failed for {path.name} ({code}); resume with existing receipts") from None
        if staged.stat().st_size != entry["upstream_bytes"] or sha256(staged) != entry["upstream_sha256"]:
            raise ValueError(f"source file integrity check failed for {path.name}")
        os.replace(staged, path)
    return path


def census_shard(entry, revision, scratch, output):
    path = output / entry["file"]
    receipt = path.with_suffix(".json")
    if receipt.is_file() and path.is_file():
        prior = json.loads(receipt.read_text())
        if (prior["source_sha256"] == entry["upstream_sha256"] and prior["revision"] == revision
                and prior["row_stats_sha256"] == sha256(path)):
            return prior
    source = download_shard(entry, revision, scratch)
    totals = Counter()
    schema = pa.schema([("paper_id", pa.string()), ("text_sha256", pa.string()), ("license", pa.string()),
                        ("utf8_bytes", pa.int64()), ("characters", pa.int64()),
                        ("document_starts", pa.int32()), ("document_ends", pa.int32()),
                        ("contains_nul", pa.bool_()), ("pdf_wrapper", pa.bool_())])
    with tempfile.TemporaryDirectory(dir=output) as tmp, pq.ParquetFile(source) as parquet:
        staged = Path(tmp) / path.name
        columns = ["paper_id", "text_sha256", "license", "text"]
        with pq.ParquetWriter(staged, schema, compression="zstd") as writer:
            for batch in parquet.iter_batches(batch_size=128, columns=columns):
                ids, digests, licenses, bodies = batch.columns
                raw = pc.cast(bodies, pa.binary())
                sizes = pc.binary_length(raw)
                chars = pc.utf8_length(bodies)
                for pid, expected, body in zip(ids, digests, raw):
                    if hashlib.sha256(body.as_buffer()).hexdigest() != expected.as_py():
                        raise ValueError(f"body digest mismatch for {pid.as_py()}")
                starts = pc.count_substring(bodies, pattern=r"\begin{document}")
                ends = pc.count_substring(bodies, pattern=r"\end{document}")
                nuls = pc.match_substring(bodies, pattern="\x00")
                wrappers = pc.and_(pc.match_substring(bodies, pattern=r"\includepdf"), pc.less(chars, 1000))
                writer.write_table(pa.Table.from_arrays([ids, digests, licenses, sizes, chars, starts, ends,
                                                        nuls, wrappers], schema=schema))
                totals["rows"] += len(batch)
                totals["utf8_bytes"] += pc.sum(sizes).as_py()
                totals["characters"] += pc.sum(chars).as_py()
                totals["contains_nul"] += pc.sum(nuls).as_py()
                totals["short_pdf_wrappers"] += pc.sum(wrappers).as_py()
        if totals["rows"] != entry["rows"]:
            raise ValueError("row coverage mismatch")
        result = dict(revision=revision, shard=path.name, source_sha256=entry["upstream_sha256"],
                      row_stats_sha256=sha256(staged), totals=dict(totals))
        os.replace(staged, path)
        write_json(receipt, result)
    print(f"{path.name}: {totals['rows']:,} bodies, {totals['utf8_bytes']:,} bytes", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "scratch", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    a = p.parse_args()
    inventory = json.loads(a.inventory.read_text())
    a.scratch.mkdir(parents=True, exist_ok=True)
    a.output.mkdir(parents=True, exist_ok=True)
    if inventory["config"] != "paper_text" or inventory["source"] != REPO:
        p.error("expected the pinned paper_text inventory")
    def measure(entry):
        return census_shard(entry, inventory["revision"], a.scratch, a.output)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(measure, inventory["shards"]))
    totals = Counter()
    for r in results:
        totals.update(r["totals"])
    if totals["rows"] != inventory["rows"]:
        raise ValueError("whole-corpus row coverage mismatch")
    report = dict(source=REPO, config="paper_text", revision=inventory["revision"],
                  upstream_compressed_bytes=inventory["upstream_compressed_bytes"],
                  totals=dict(totals), row_stats_bytes=sum((a.output/r["shard"]).stat().st_size for r in results),
                  shards=results)
    write_json(a.output / "body_census.json", report)
    print(json.dumps(dict(totals)))


if __name__ == "__main__":
    main()
