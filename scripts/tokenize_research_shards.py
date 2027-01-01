"""Tokenize all available approved papers, one checksum-verified source shard at a time."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model_as_a_paper.tokenizer import ByteBPE
from scripts.inventory_paper_text import sha256, write_json
from scripts.pack_paper_blocks import RECORD_SCHEMA
from scripts.paper_similarity import band_keys, word_grams


SCHEMA = pa.schema(list(RECORD_SCHEMA) + [
    ("quality", pa.string()), ("body_bytes", pa.int64()), ("characters", pa.int64()),
    ("distinct_word_grams", pa.int64()), ("bands", pa.list_(pa.binary(8))),
])


def body_quality(body, resolution):
    if len(body)<256 or "\x00" in body:
        return "short_or_nul"
    if resolution == "fallback":
        return "review_concatenated_files"
    start, end = r"\begin{document}", r"\end{document}"
    starts, ends = body.count(start), body.count(end)
    if starts and ends:
        start_at = body.find(start) + len(start)
        end_at = body.rfind(end)
        if end_at <= start_at:
            return "review_document_boundaries"
        content = body[start_at:end_at]
    elif not starts and not ends:
        declaration = re.search(r"\\(?:documentclass|documentstyle)\b", body)
        plain_end = re.search(r"\\(?:bye|end)\b", body)
        structure = re.search(
            r"\\(?:title|author|section\*?|subsection\*?|chapter\*?|maketitle)(?:\s|\{)"
            r"|\\begin\{abstract\}", body,
        )
        if not structure or not (declaration or plain_end):
            return "review_document_boundaries"
        content = body
    else:
        return "review_document_boundaries"
    if len(content.strip())<500 or (r"\includepdf" in content and len(content)<2000):
        return "review_wrapper_or_short_body"
    return "screened"


def tokenize(job):
    entry, scope, index, tokenizer_path, scratch, work = job
    name = entry["file"]
    src = scratch/name
    out = work/Path(name).stem
    tok = ByteBPE.load(tokenizer_path)
    identity = [entry["upstream_sha256"], scope["index_sha256"], tok.fingerprint, "body-screen-v2"]
    if out.exists():
        receipt = json.loads((out/"receipt.json").read_text())
        if receipt["identity"]!=identity or any(sha256(out/k)!=v for k,v in receipt["files"].items()):
            raise ValueError(f"previous token partition differs for {name}")
        return receipt
    if src.stat().st_size!=entry["upstream_bytes"] or sha256(src)!=entry["upstream_sha256"]:
        raise ValueError(f"source SHA-256 or size mismatch for {name}")
    with duckdb.connect() as db:
        db.read_parquet(str(index)).create_view("scope")
        plan = {r[0]: r[1:] for r in db.execute(
            "SELECT paper_id, group_id, split, text_sha256, basis, basis_status, reference, jurisdiction, "
            "conditions, license FROM scope WHERE shard=?", [name]
        ).fetchall()}
    counts, targets, body_bytes = Counter(), Counter(), Counter()
    total = 0
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        staged = Path(tmp)/"partition"
        staged.mkdir()
        with pq.ParquetFile(src) as source, (staged/"tokens.bin").open("wb") as sink, pq.ParquetWriter(
                staged/"records.parquet", SCHEMA, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=64, columns=["paper_id","text","license","resolution"]):
                metadata = []
                # Only materialize text for members of the research-use ledger.
                for i,pid in enumerate(batch.column(0).to_pylist()):
                    if pid not in plan:
                        continue
                    group, split, expected, basis, basis_status, rights_reference, rights_jurisdiction, conditions, license_url = plan.pop(pid)
                    body = batch.column(1)[i].as_py()
                    raw = body.encode("utf-8")
                    if batch.column(2)[i].as_py()!=license_url or hashlib.sha256(raw).hexdigest()!=expected:
                        raise ValueError(f"source body or licence mismatch for {pid}")
                    quality = body_quality(body, batch.column(3)[i].as_py())
                    pos = total
                    keys, ngrams = [], 0
                    if quality=="screened":
                        grams = word_grams(body)
                        ngrams, keys = len(grams), band_keys(grams)
                        if not keys:
                            quality = "review_insufficient_similarity_features"
                    if quality=="screened":
                        ids = [tok.bos_id, *tok.encode(body), tok.eos_id]
                        np.asarray(ids, dtype="<u2").tofile(sink)
                        total += len(ids)
                        targets[split] += len(ids)-1
                    counts[quality] += 1
                    body_bytes[quality] += len(raw)
                    metadata.append(dict(paper_id=pid, group_id=group, split=split, source_sha256=expected,
                                         license=license_url, research_basis=basis,
                                         research_basis_status=basis_status, rights_reference=rights_reference,
                                         rights_jurisdiction=rights_jurisdiction, license_conditions=conditions,
                                         source_repo=scope["source"],
                                         source_revision=scope["revision"], source_file=f"paper_text/{name}",
                                         kind="paper", version=None, start=pos, end=total, quality=quality,
                                         body_bytes=len(raw), characters=len(body), distinct_word_grams=ngrams, bands=keys))
                if metadata:
                    writer.write_table(pa.Table.from_pylist(metadata, schema=SCHEMA))
        if plan:
            raise ValueError("planned papers missing from upstream shard")
        files = {n:sha256(staged/n) for n in ("tokens.bin","records.parquet")}
        receipt = dict(shard=name, identity=identity, candidate_papers=sum(counts.values()), quality=dict(counts),
                       body_bytes=dict(body_bytes), target_tokens=dict(targets), token_file_bytes=2*total, files=files)
        write_json(staged/"receipt.json", receipt)
        os.rename(staged, out)
    print(name, dict(counts), dict(targets), flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","scope","tokenizer","scratch","work"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--workers", type=int, choices=range(1,9), default=3)
    p.add_argument("--wait-for-sources", action="store_true")
    a = p.parse_args()
    inventory = json.loads(a.inventory.read_text())
    scope = json.loads(a.scope.read_text())
    index = a.scope.parent/scope["index_file"]
    if scope["revision"]!=inventory["revision"] or sha256(index)!=scope["index_sha256"]:
        raise ValueError("scope and source index differ")
    a.work.mkdir(exist_ok=True, parents=True)
    pending = {r["file"]:r for r in inventory["shards"]}
    receipts = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        while pending:
            ready = [k for k in pending if (a.scratch/k).is_file()]
            if ready:
                jobs = [(pending[k], scope, index, a.tokenizer, a.scratch, a.work) for k in ready]
                receipts.extend(pool.map(tokenize, jobs))
                for k in ready:
                    del pending[k]
            if not a.wait_for_sources or not pending:
                break
            time.sleep(30)
    if not pending:
        if sum(r["candidate_papers"] for r in receipts)!=scope["candidate_papers"]:
            raise ValueError("research candidate coverage mismatch")
        write_json(a.work/"partitions.json", dict(revision=scope["revision"], scope_sha256=sha256(a.scope),
                   index_sha256=scope["index_sha256"], tokenizer_sha256=ByteBPE.load(a.tokenizer).fingerprint,
                   partitions=sorted(receipts,key=lambda r:r["shard"])))
    print(json.dumps({"completed":len(receipts), "pending_sources":len(pending)}))


if __name__=="__main__":
    main()
