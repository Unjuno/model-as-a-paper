"""Inventory all paper_text shards of one immutable Hugging Face revision.

Reads ID, digest, licence, resolution and category columns. The resulting
counts precede content filtering and tokenization. No GPU is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import duckdb


REPO = "secemp9/arxiv-complete"
HUB = "https://huggingface.co"
COLUMNS = "paper_id, text_sha256, license, resolution, primary_category"


def shard_list(revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("provide an immutable 40-character dataset revision")
    url = f"{HUB}/api/datasets/{REPO}/tree/{revision}/paper_text?limit=100"
    with urlopen(url, timeout=60) as response:
        entries = json.load(response)
        if 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError("unexpected additional pages in the shard listing")
    shards = sorted((e for e in entries if e["path"].endswith(".parquet")), key=lambda e: e["path"])
    expected = [f"paper_text/train-{i:05d}-of-{len(shards):05d}.parquet" for i in range(len(shards))]
    if not shards or [s["path"] for s in shards] != expected:
        raise ValueError("incomplete or unexpected shard listing")
    return shards


def write_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, path)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class HeadRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirect = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirect is not None:
            redirect.method = "HEAD"
        return redirect


def resolved_download(url):
    # Resolve once per file. Range requests for Parquet columns can then use
    # the same short-lived download URL without consuming a Hub resolve each.
    with build_opener(HeadRedirect()).open(Request(url, method="HEAD"), timeout=60) as response:
        return response.geturl()


def project(entry, revision, directory):
    filename = Path(entry["path"]).name
    target = directory / filename
    receipt_path = target.with_suffix(".json")
    upstream_hash = entry["lfs"]["oid"]
    if receipt_path.exists() and target.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt["revision"] == revision and receipt["upstream_sha256"] == upstream_hash
                and receipt["projection_sha256"] == sha256(target)):
            return receipt
    remote = f"{HUB}/datasets/{REPO}/resolve/{revision}/{entry['path']}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET allow_asterisks_in_http_paths=true")
        staged = Path(tmp) / filename
        try:
            db.read_parquet(resolved_download(remote)).project(COLUMNS).write_parquet(str(staged), compression="zstd")
        except Exception as exc:
            status = re.search(r'HTTP[ /](\d{3})', str(exc))
            reason = status.group(0) if status else type(exc).__name__
            raise RuntimeError(f"failed to read {entry['path']} ({reason}); completed shards are reusable") from None
        rows = db.read_parquet(str(staged)).count("*").fetchall()[0][0]
        receipt = {"file": filename, "revision": revision, "upstream_sha256": upstream_hash,
                   "upstream_bytes": entry["size"], "rows": rows, "projection_sha256": sha256(staged)}
        os.replace(staged, target)
        write_json(receipt_path, receipt)
        print(f"{filename}: {rows:,} rows", flush=True)
        return receipt


def summarize(directory, revision, receipts):
    with duckdb.connect() as db:
        db.read_parquet([str(directory / r["file"]) for r in receipts]).create_view("papers")
        rows, unique_ids, missing_ids, distinct_hashes, missing_hashes = db.execute("""
            SELECT count(*), count(DISTINCT paper_id), count(*) FILTER (WHERE paper_id IS NULL),
                   count(DISTINCT text_sha256), count(*) FILTER (WHERE text_sha256 IS NULL) FROM papers
        """).fetchone()
        licenses = db.execute("SELECT license, count(*) FROM papers GROUP BY license ORDER BY count(*) DESC").fetchall()
        resolutions = db.execute("SELECT resolution, count(*) FROM papers GROUP BY resolution ORDER BY resolution").fetchall()
    if rows != sum(r["rows"] for r in receipts):
        raise ValueError("combined row count differs from the shard receipts")
    return {"source": REPO, "config": "paper_text", "revision": revision,
            "scope": "projected columns in every shard, before text quality filters or split",
            "columns": COLUMNS.split(", "), "shard_count": len(receipts),
            "upstream_compressed_bytes": sum(r["upstream_bytes"] for r in receipts),
            "rows": rows, "distinct_paper_ids": unique_ids, "missing_paper_ids": missing_ids,
            "distinct_text_hashes": distinct_hashes, "missing_text_hashes": missing_hashes,
            "extra_rows_with_repeated_text_hash": rows - missing_hashes - distinct_hashes,
            "licenses": [{"url": url, "papers": count} for url, count in licenses],
            "resolutions": dict(resolutions), "shards": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    shards = shard_list(args.revision)
    root = args.output / args.revision
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(lambda s: project(s, args.revision, root), shards))
    report = summarize(root, args.revision, receipts)
    write_json(root / "inventory.json", report)
    print(f"{report['shard_count']} shards; {report['rows']:,} rows", flush=True)


if __name__ == "__main__":
    main()
