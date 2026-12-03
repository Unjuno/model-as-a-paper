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
        if any(sha256(part/k)!=v for k,v in row["files"].items()):
            raise ValueError(f"token partition checksum mismatch for {part.name}")
        files.append(str(part/"records.parquet"))
    if not files:
        raise ValueError("empty token partition list")
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, duckdb.connect() as db:
        db.read_parquet(files).create_view("records")
        db.execute("CREATE TEMP VIEW screened AS SELECT * FROM records WHERE quality='screened'")
        db.execute("""
            CREATE TEMP TABLE signatures AS SELECT source_sha256 AS sha, split, distinct_word_grams AS ng,
                     bands, false AS historical FROM screened
        """)
        old = {}
        for r in parent.records:
            ids=parent.tokens[r["start"]:r["end"]]
            grams=word_grams(parent.tokenizer.decode(ids[1:-1].tolist()))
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
        locations = {h:(f,int(start),int(end)) for h,f,start,end in db.execute(
            "SELECT source_sha256, source_file, start, \"end\" FROM screened"
        ).fetchall()}
        @lru_cache(maxsize=12)
        def mapping(source):
            return np.memmap(work/Path(source).stem/"tokens.bin",dtype="<u2",mode="r")
        @lru_cache(maxsize=32)
        def grams_for(h):
            if h in old:
                return old[h]
            source, start, end = locations[h]
            ids=mapping(source)[start+1:end-1]
            return word_grams(parent.tokenizer.decode(ids.tolist()))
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
        def documents():
            # The sampler subsequently permutes windows in bounded groups. A
            # document's positions stay contiguous across the physical pack.
            for path in files:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                    for r in batch.to_pylist():
                        if r["quality"]=="screened" and r["source_sha256"] not in excluded:
                            yield r,mapping(r["source_file"])[r["start"]:r["end"]]
        material = dict(partitions_sha256=sha256(report_path), similarity_review_sha256=sha256(review),
                        parent_corpus_sha256=parent.fingerprint, index_sha256=report["index_sha256"])
        provenance=hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest()
        staged=Path(tmp)/"corpus"
        manifest=pack(documents(),parent.tokenizer,staged,block_tokens,provenance,
                      test_only=parent.manifest["test_only"])
        basis_counts = dict(db.execute(
            "SELECT research_basis_status, count(*) FROM read_parquet(?) GROUP BY research_basis_status",
            [str(staged/"records.parquet")],
        ).fetchall())
        result=dict(**material, revision=report["revision"], scope_sha256=report["scope_sha256"],
                    corpus_sha256=sha256(staged/"manifest.json"), split_counts=manifest["split_counts"],
                    research_basis_counts=basis_counts,
                    stored_token_bytes=2*manifest["tokens"], candidate_pairs_verified=checked,
                    near_duplicate_pair_matches=matched, quarantined=dict(Counter(excluded.values())),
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
