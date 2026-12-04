"""Audit paper-body structure without making automatic training decisions."""
import argparse
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from scripts.inventory_paper_text import sha256, write_json


def audit(inventory_path, scope_path, census_path):
    inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    scope_path = Path(scope_path)
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    census_path = Path(census_path)
    census = json.loads(census_path.read_text(encoding="utf-8"))
    if not (inventory["revision"] == scope["revision"] == census["revision"]):
        raise ValueError("inventory, scope, and body census revisions differ")
    index = scope_path.parent / scope["index_file"]
    if sha256(index) != scope["index_sha256"]:
        raise ValueError("scope index checksum mismatch")

    expected = {row["file"]: row for row in inventory["shards"]}
    measured = {row["shard"].removeprefix("paper_text/"): row for row in census["shards"]}
    if set(expected) != set(measured) or len(expected) != len(census["shards"]):
        raise ValueError("body census does not cover the inventory shard set")
    stats_files = []
    for name, entry in expected.items():
        result = measured[name]
        stats = census_path.parent / (Path(name).stem + ".parquet")
        if result["source_sha256"] != entry["upstream_sha256"]:
            raise ValueError(f"source checksum differs for {name}")
        if sha256(stats) != result["row_stats_sha256"]:
            raise ValueError(f"body-stat checksum mismatch for {name}")
        if pq.ParquetFile(stats).metadata.num_rows != entry["rows"]:
            raise ValueError(f"body-stat row count mismatch for {name}")
        stats_files.append(str(stats))

    with duckdb.connect() as db:
        db.read_parquet(stats_files).create_view("body")
        db.read_parquet(str(index)).create_view("candidate")
        source_rows, source_ids = db.execute(
            "SELECT count(*), count(DISTINCT paper_id) FROM body"
        ).fetchone()
        if source_rows != census["totals"]["rows"] or source_rows != source_ids:
            raise ValueError("body census row coverage or paper ID uniqueness mismatch")
        candidate_rows, candidate_ids = db.execute(
            "SELECT count(*), count(DISTINCT paper_id) FROM candidate"
        ).fetchone()
        if candidate_rows != scope["candidate_papers"] or candidate_rows != candidate_ids:
            raise ValueError("scope candidate count or paper ID uniqueness mismatch")
        missing = db.execute("""
            SELECT count(*) FROM candidate c LEFT JOIN body b USING (paper_id)
            WHERE b.paper_id IS NULL
        """).fetchone()[0]
        if missing:
            raise ValueError(f"{missing} candidates are absent from the full body census")

        split_rows = dict(db.execute(
            "SELECT split, count(*) FROM candidate GROUP BY split"
        ).fetchall())
        if split_rows != scope["split_counts"]:
            raise ValueError("scope split totals differ from the candidate index")
        classes = db.execute("""
            SELECT CASE
                WHEN b.characters < 1000 OR b.contains_nul THEN 'short_or_nul'
                WHEN c.resolution = 'fallback' THEN 'fallback_path_concatenation'
                WHEN b.document_starts = 0 OR b.document_ends = 0 THEN 'missing_marker'
                WHEN b.document_starts = 1 AND b.document_ends = 1 THEN 'single_marker_pair'
                WHEN b.document_starts > 1 AND b.document_ends = 1 THEN 'extra_begin_marker'
                WHEN b.document_starts = 1 AND b.document_ends > 1 THEN 'extra_end_marker'
                ELSE 'multiple_begin_and_end_markers'
            END AS category,
            count(*) AS papers, sum(b.utf8_bytes) AS body_bytes,
            count(*) FILTER (WHERE c.split='train') AS train,
            count(*) FILTER (WHERE c.split='validation') AS validation,
            count(*) FILTER (WHERE c.split='test') AS test
            FROM candidate c JOIN body b USING (paper_id)
            GROUP BY category ORDER BY category
        """).fetchall()
        wrappers = db.execute("""
            SELECT count(*),
                   count(*) FILTER (WHERE c.split='train'),
                   count(*) FILTER (WHERE c.split='validation'),
                   count(*) FILTER (WHERE c.split='test')
            FROM candidate c JOIN body b USING (paper_id) WHERE b.pdf_wrapper
        """).fetchone()

    counts = {row[0]: dict(papers=row[1], body_bytes=row[2],
                           train=row[3], validation=row[4], test=row[5]) for row in classes}
    return {
        "source": inventory["source"],
        "revision": inventory["revision"],
        "config": inventory["config"],
        "source_rows": source_rows,
        "source_paper_ids": source_ids,
        "candidate_papers": candidate_rows,
        "candidate_missing_from_census": missing,
        "candidate_split_counts": split_rows,
        "scope_index_sha256": scope["index_sha256"],
        "scope_sha256": sha256(scope_path),
        "body_census_sha256": sha256(census_path),
        "body_structure_categories": counts,
        "upstream_short_pdf_wrapper_flag": {
            "papers": wrappers[0], "train": wrappers[1],
            "validation": wrappers[2], "test": wrappers[3],
            "note": "overlapping census signal; not the exact training wrapper rule",
        },
        "interpretation": "descriptive flags only; these categories do not decide training inclusion",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--body-census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.inventory, args.scope, args.body_census)
    write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
