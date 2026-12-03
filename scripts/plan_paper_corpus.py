"""Freeze a paper-level split for the eligible texts across an entire inventory.

This index precedes body verification. Each retained digest has one source
row and one split. Previous tokenizer/training and held-out membership can be
carried forward by either paper identity or exact body hash.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import duckdb

from model_as_a_paper.data import Corpus, DEFAULT_LICENSES, canonical_id
from scripts.inventory_paper_text import sha256, write_json


def build_plan(inventory_path, output, previous=None):
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    files = []
    for receipt in inventory["shards"]:
        path = inventory_path.parent / receipt["file"]
        if path.name != receipt["file"] or sha256(path) != receipt["projection_sha256"]:
            raise ValueError("inventory projection checksum mismatch")
        files.append(str(path))
    if not files or len(files) != inventory["shard_count"]:
        raise ValueError("incomplete inventory")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp, duckdb.connect() as db:
        db.read_parquet(files, filename=True).create_view("source")
        db.execute("""
            CREATE TEMP TABLE candidates AS
            SELECT paper_id, regexp_replace(trim(paper_id), 'v[0-9]+$', '') AS canonical,
                   text_sha256, license, resolution, primary_category,
                   regexp_extract(filename, '(train-[0-9]+-of-[0-9]+[.]parquet)$', 1) AS shard
            FROM source WHERE license IN (SELECT unnest(?)) AND trim(paper_id) <> ''
            AND regexp_full_match(text_sha256, '[0-9a-f]{64}')
        """, [list(DEFAULT_LICENSES)])
        db.execute("CREATE TEMP TABLE prior(canonical VARCHAR, digest VARCHAR, split VARCHAR)")
        if previous is not None:
            db.executemany("INSERT INTO prior VALUES (?, ?, ?)", [
                (canonical_id(r["paper_id"]), r["source_sha256"], r["split"]) for r in previous.records
            ])
        # With no source revision labels, a canonical ID with two different
        # bodies cannot tell us which edition to use. Quarantine those rows.
        db.execute("""
            CREATE TEMP VIEW ambiguous AS SELECT canonical FROM candidates
            GROUP BY canonical HAVING count(DISTINCT text_sha256) > 1
        """)
        db.execute("""
            CREATE TEMP VIEW ambiguous_hashes AS SELECT DISTINCT text_sha256
            FROM candidates JOIN ambiguous USING(canonical)
        """)
        db.execute("""
            CREATE TEMP VIEW stable AS SELECT * FROM candidates
            ANTI JOIN ambiguous_hashes USING(text_sha256)
        """)
        # Check all aliases before selecting the representative. A historical
        # split conflict quarantines the entire body, even if an alias is new.
        db.execute("""
            CREATE TEMP TABLE pins AS
            SELECT text_sha256, count(DISTINCT split) AS n, min(split) AS split FROM (
                SELECT s.text_sha256, p.split FROM stable s JOIN prior p USING(canonical)
                UNION ALL
                SELECT s.text_sha256, p.split FROM stable s JOIN prior p ON s.text_sha256=p.digest
            ) GROUP BY text_sha256
        """)
        db.execute("""
            CREATE TEMP TABLE planned AS
            WITH representatives AS (
                SELECT * FROM stable QUALIFY row_number() OVER
                (PARTITION BY text_sha256 ORDER BY canonical, paper_id, shard) = 1
            ), buckets AS (
                SELECT *, 'group:' || canonical AS group_id,
                CAST('0x' || left(sha256('group:' || canonical), 8) AS UBIGINT) % 100 AS bucket
                FROM representatives
            )
            SELECT b.shard, b.paper_id, b.group_id, b.text_sha256, b.license, b.resolution,
                   b.primary_category, coalesce(p.split, CASE WHEN bucket < 5 THEN 'validation'
                   WHEN bucket < 10 THEN 'test' ELSE 'train' END) AS split
            FROM buckets b LEFT JOIN pins p USING(text_sha256) WHERE coalesce(p.n, 0) < 2
        """)
        splits = dict(db.execute("SELECT split, count(*) FROM planned GROUP BY split").fetchall())
        if any(splits.get(s, 0) == 0 for s in ("train", "validation", "test")):
            raise ValueError("the full index needs papers in all three splits")
        staged = Path(tmp) / "paper_split.parquet"
        db.sql("SELECT * FROM planned ORDER BY shard, paper_id").write_parquet(str(staged), compression="zstd")
        def count(query):
            return db.execute(query).fetchone()[0]

        report = {
            "source": inventory["source"], "revision": inventory["revision"], "config": "paper_text",
            "stage": "metadata candidates, prior to reading, validating or tokenizing bodies",
            "shards": len(files), "source_rows": inventory["rows"],
            "inventory_sha256": sha256(inventory_path),
            "permitted_licenses": sorted(DEFAULT_LICENSES),
            "licensed_rows_with_id_and_digest": count("SELECT count(*) FROM candidates"),
            "ambiguous_version_ids": count("SELECT count(*) FROM ambiguous"),
            "rows_quarantined_for_ambiguous_versions": count("SELECT count(*) FROM candidates JOIN ambiguous_hashes USING(text_sha256)"),
            "redundant_rows_after_version_filter": count("SELECT count(*) - count(DISTINCT text_sha256) FROM stable"),
            "prior_split_conflict_digests": count("SELECT count(*) FROM pins WHERE n > 1"),
            "prior_split_preserved_digests": count("SELECT count(*) FROM pins WHERE n = 1"),
            "previous_corpus_sha256": previous.fingerprint if previous is not None else None,
            "candidate_papers": sum(splits.values()), "split_counts": splits,
            "index_file": staged.name, "index_sha256": sha256(staged),
        }
        os.replace(staged, output / staged.name)
        write_json(output / "paper_split.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--previous-corpus", type=Path)
    args = parser.parse_args()
    result = build_plan(args.inventory, args.output, Corpus(args.previous_corpus) if args.previous_corpus else None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
