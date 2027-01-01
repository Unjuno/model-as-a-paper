"""Check cross-split similarity and pack the completed research token partitions."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil

import duckdb
import numpy as np
import pyarrow.parquet as pq

from model_as_a_paper.data import Corpus
from scripts.inventory_paper_text import sha256, write_json
from scripts.pack_paper_blocks import pack
from scripts.paper_similarity import band_keys, word_grams


def _decode_u16(tokenizer, ids):
    """Decode saved little-endian token slices without Python-side ID checks."""
    if ids.dtype != np.dtype("<u2"):
        raise ValueError("saved token IDs must be little-endian uint16")
    if not ids.size:
        return ""
    if ids.max() >= len(tokenizer.tokens):
        raise ValueError("unknown or unused token ID")
    return b"".join(map(tokenizer.tokens.__getitem__, ids.tolist())).decode("utf-8")


def _token_mapping_cache(work, maxsize):
    """Cache source token maps with a phase-specific, explicit memory bound."""
    @lru_cache(maxsize=maxsize)
    def mapping(source, recovered=False):
        root = work/"reviewed" if recovered else work
        return np.memmap(root/Path(source).stem/"tokens.bin",dtype="<u2",mode="r")
    return mapping


def finalize(work, prior_path, output, block_tokens):
    if output.exists():
        raise FileExistsError(output)
    report_path = work/"partitions.json"
    report = json.loads(report_path.read_text())
    parent = Corpus(prior_path)
    if parent.tokenizer.fingerprint != report["tokenizer_sha256"]:
        raise ValueError("parent tokenizer differs")
    files = []
    for row in report["partitions"]:
        part = work/Path(row["shard"]).stem
        if (set(row.get("files", {})) != {"tokens.bin", "records.parquet"}
                or json.loads((part/"receipt.json").read_text()) != row
                or any(sha256(part/k)!=v for k,v in row["files"].items())):
            raise ValueError(f"token partition checksum mismatch for {part.name}")
        files.append(str(part/"records.parquet"))
    if not files:
        raise ValueError("empty token partition list")
    review_index_path = work/"reviewed"/"index.json"
    review_index = None
    review_files = []
    if review_index_path.is_file():
        review_index = json.loads(review_index_path.read_text())
        if (review_index.get("base_partitions_sha256") != sha256(report_path)
                or review_index.get("scope_sha256") != report["scope_sha256"]
                or review_index.get("index_sha256") != report["index_sha256"]
                or review_index.get("tokenizer_sha256") != report["tokenizer_sha256"]
                or review_index.get("review_gate") != "body-screen-v2"):
            raise ValueError("reviewed supplement does not match the base partitions")
        base_by_shard = {row["shard"]: row for row in report["partitions"]}
        reviewed_rows = review_index["partitions"]
        reviewed_by_shard = {row["shard"]: row for row in reviewed_rows}
        if len(reviewed_by_shard) != len(reviewed_rows) or set(reviewed_by_shard) != set(base_by_shard):
            raise ValueError("reviewed supplement does not cover the base shards exactly")
        expected_reviewed = sum(row["candidate_papers"] - row["quality"].get("screened", 0)
                                for row in report["partitions"])
        if (sum(row["reviewed_candidates"] for row in reviewed_rows) != review_index["reviewed_candidates"]
                or review_index["reviewed_candidates"] != expected_reviewed
                or sum(row["recovered_papers"] for row in reviewed_rows) != review_index["recovered_papers"]
                or sum(row["recovered_tokens"] for row in reviewed_rows) != review_index["recovered_tokens"]):
            raise ValueError("reviewed supplement candidate count mismatch")
        for row in reviewed_rows:
            part = work/"reviewed"/Path(row["shard"]).stem
            base_part = work/Path(row["shard"]).stem
            base_row = base_by_shard[row["shard"]]
            if (row["base_receipt_sha256"] != sha256(base_part/"receipt.json")
                    or row["reviewed_candidates"] != base_row["candidate_papers"] - base_row["quality"].get("screened", 0)
                    or json.loads((part/"receipt.json").read_text()) != row
                    or row.get("identity") != [row["base_receipt_sha256"], report["index_sha256"],
                                                 report["tokenizer_sha256"], "body-screen-v2"]
                    or set(row.get("files", {})) != {"tokens.bin", "records.parquet"}
                    or any(sha256(part/name) != digest for name,digest in row["files"].items())):
                raise ValueError(f"reviewed partition checksum mismatch for {part.name}")
            review_files.append(str(part/"records.parquet"))
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, duckdb.connect() as db:
        db.read_parquet(files).create_view("records")
        if review_files:
            db.read_parquet(review_files).create_view("recovered")
            db.execute("""
                CREATE TEMP VIEW screened AS
                SELECT *, false AS recovered FROM records WHERE quality='screened'
                UNION ALL
                SELECT *, true AS recovered FROM recovered WHERE quality='screened'
            """)
        else:
            db.execute("CREATE TEMP VIEW screened AS SELECT *, false AS recovered FROM records WHERE quality='screened'")
        duplicate_screened = db.execute("""
            SELECT count(*) FROM (SELECT source_sha256 FROM screened GROUP BY source_sha256 HAVING count(*)>1)
        """).fetchone()[0]
        if duplicate_screened:
            raise ValueError("a source body appears in both base and reviewed token partitions")
        db.execute("""
            CREATE TEMP TABLE signatures AS SELECT source_sha256 AS sha, split, distinct_word_grams AS ng,
                     bands, false AS historical FROM screened
        """)
        old = {}
        for r in parent.records:
            ids=parent.tokens[r["start"]:r["end"]]
            grams=word_grams(_decode_u16(parent.tokenizer, ids[1:-1]))
            old[r["source_sha256"]]=grams
            db.execute("INSERT INTO signatures VALUES (?, ?, ?, ?, true)",
                       [r["source_sha256"],r["split"],len(grams),band_keys(grams)])
        db.execute("CREATE TEMP TABLE bands AS SELECT sha, split, ng, historical, unnest(bands) AS band FROM signatures")
        db.execute("CREATE TEMP TABLE sizes AS SELECT band, count(*) AS n FROM bands GROUP BY band")
        excluded = {}
        # High-frequency buckets can produce quadratic work. Quarantine these
        # candidates for review, rather than silently discarding their evidence.
        for (h,) in db.execute("""
            SELECT DISTINCT sha FROM bands JOIN sizes USING(band) WHERE n>256 AND NOT historical
        """).fetchall():
            excluded[h]="review_common_similarity_band"
        locations = {h:(f,int(start),int(end),bool(recovered)) for h,f,start,end,recovered in db.execute(
            "SELECT source_sha256, source_file, start, \"end\", recovered FROM screened"
        ).fetchall()}
        # Similarity comparisons jump between partitions, so this phase needs
        # a modest multi-map cache.
        mapping = _token_mapping_cache(work, maxsize=12)
        @lru_cache(maxsize=32)
        def grams_for(h):
            if h in old:
                return old[h]
            source, start, end, recovered = locations[h]
            ids=mapping(source,recovered)[start+1:end-1]
            return word_grams(_decode_u16(parent.tokenizer, ids))
        pairs = db.execute("""
            SELECT DISTINCT a.sha, a.split, a.historical, b.sha, b.split, b.historical
            FROM bands a JOIN sizes s ON a.band=s.band
            JOIN bands b ON a.band=b.band AND a.sha<b.sha
            WHERE s.n BETWEEN 2 AND 256 AND NOT (a.historical AND b.historical)
            AND least(a.ng,b.ng)>=0.8*greatest(a.ng,b.ng)
        """)
        checked=matched=0
        while batch:=pairs.fetchmany(512):
            for a, split_a, parent_a, b, split_b, parent_b in batch:
                ga, gb=grams_for(a), grams_for(b)
                common=len(np.intersect1d(ga,gb,assume_unique=True))
                checked+=1
                if common/max(1,len(ga)+len(gb)-common)<.8:
                    continue
                matched+=1
                if split_a!=split_b:
                    if not parent_a: excluded[a]="near_duplicate_across_splits"
                    if not parent_b: excluded[b]="near_duplicate_across_splits"
                elif not parent_a and not parent_b:
                    excluded[b]="near_duplicate_within_split"
        # Exclusion decisions remain available for adjudication. No raw text is
        # placed in the report or distributed by the trainer.
        review = work/"similarity_review.jsonl"
        reviewed = Path(tmp)/review.name
        with reviewed.open("w", encoding="utf-8", newline="\n") as f:
            for h,reason in sorted(excluded.items()):
                f.write(json.dumps(dict(sha256=h, reason=reason))+"\n")
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as f:
            with reviewed.open("rb") as source:
                shutil.copyfileobj(source, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, review)

        # Packing consumes partitions in order. Drop the comparison caches and
        # DuckDB's temporary tables before opening the sequential pack stream.
        # The active finalizer that already passed pair checks is unaffected;
        # subsequent runs hold at most one source memmap during packing.
        grams_for.cache_clear()
        mapping.cache_clear()
        locations.clear()
        old.clear()
        del pairs
        db.close()
        mapping = _token_mapping_cache(work, maxsize=1)

        def documents():
            # The sampler subsequently permutes windows in bounded groups. A
            # document's positions stay contiguous across the physical pack.
            for path,recovered in [(f,False) for f in files] + [(f,True) for f in review_files]:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                    for r in batch.to_pylist():
                        if r["quality"]=="screened" and r["source_sha256"] not in excluded:
                            yield r,mapping(r["source_file"],recovered)[r["start"]:r["end"]]
        material = dict(partitions_sha256=sha256(report_path),
                        reviewed_partitions_sha256=sha256(review_index_path) if review_index else None,
                        similarity_review_sha256=sha256(review),
                        parent_corpus_sha256=parent.fingerprint, index_sha256=report["index_sha256"])
        provenance=hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest()
        staged=Path(tmp)/"corpus"
        manifest=pack(documents(),parent.tokenizer,staged,block_tokens,provenance,
                      test_only=parent.manifest["test_only"], token_ids_verified=True)
        with duckdb.connect() as audit_db:
            basis_counts = dict(audit_db.execute(
                "SELECT research_basis_status, count(*) FROM read_parquet(?) GROUP BY research_basis_status",
                [str(staged/"records.parquet")],
            ).fetchall())
        result=dict(**material, revision=report["revision"], scope_sha256=report["scope_sha256"],
                    corpus_sha256=sha256(staged/"manifest.json"), split_counts=manifest["split_counts"],
                    research_basis_counts=basis_counts,
                    stored_token_bytes=2*manifest["tokens"], candidate_pairs_verified=checked,
                    near_duplicate_pair_matches=matched, quarantined=dict(Counter(excluded.values())),
                    recovered_papers=review_index["recovered_papers"] if review_index else 0,
                    recovered_tokens=review_index["recovered_tokens"] if review_index else 0,
                    review_gate=review_index["review_gate"] if review_index else None,
                    screening="64 one-permutation minwise bins, 16 bands; nominated pairs verified with hashed word five-gram Jaccard >= 0.8",
                    excluded_count=len(excluded))
        write_json(staged/"research_audit.json", result)
        os.rename(staged, output)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","previous-corpus","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--block-tokens",type=int,default=8*1024**2)
    a=p.parse_args()
    print(json.dumps(finalize(a.work,a.previous_corpus,a.output,a.block_tokens),indent=2))


if __name__=="__main__":
    main()
