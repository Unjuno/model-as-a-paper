"""Re-screen rejected v1 paper bodies under v2 without rebuilding accepted tokens."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model_as_a_paper.tokenizer import ByteBPE
from scripts.census_paper_bodies import download_shard
from scripts.inventory_paper_text import sha256, write_json
from scripts.paper_similarity import band_keys, word_grams
from scripts.tokenize_research_shards import SCHEMA, body_quality


def review_shard(entry, scope, index, tokenizer_path, scratch, work):
    name = entry["file"]
    stem = Path(name).stem
    base = work/stem
    original = json.loads((base/"receipt.json").read_text(encoding="utf-8"))
    tok = ByteBPE.load(tokenizer_path)
    expected_identity = [entry["upstream_sha256"], scope["index_sha256"], tok.fingerprint, "body-screen-v1"]
    if original.get("identity") != expected_identity:
        raise ValueError(f"expected a v1 base partition for {name}")
    if set(original.get("files", {})) != {"tokens.bin", "records.parquet"} or any(
            sha256(base/file) != digest for file,digest in original["files"].items()):
        raise ValueError(f"base partition checksum mismatch for {name}")
    base_hash = sha256(base/"receipt.json")
    identity = [base_hash, scope["index_sha256"], tok.fingerprint, "body-screen-v2"]
    root = work/"reviewed"
    out = root/stem
    if out.exists():
        receipt = json.loads((out/"receipt.json").read_text(encoding="utf-8"))
        if (receipt["identity"] != identity
                or any(sha256(out/file) != digest for file,digest in receipt["files"].items())):
            raise ValueError(f"reviewed partition differs for {name}")
        return receipt

    old_rows = pq.read_table(base/"records.parquet", columns=["paper_id", "quality"]).to_pylist()
    if len({r["paper_id"] for r in old_rows}) != len(old_rows):
        raise ValueError(f"duplicate paper IDs in base partition for {name}")
    rejected = {r["paper_id"]:r["quality"] for r in old_rows if r["quality"] != "screened"}
    original_quality = Counter(rejected.values())
    if not rejected:
        # Still publish an empty, verifiable reviewed partition for uniform coverage.
        pending = {}
    else:
        with duckdb.connect() as db:
            db.read_parquet(str(index)).create_view("scope")
            planned_rows = db.execute(
                "SELECT paper_id,group_id,split,text_sha256,basis,basis_status,reference,jurisdiction,conditions,license "
                "FROM scope WHERE shard=?", [name]
            ).fetchall()
        plan = {r[0]:r[1:] for r in planned_rows}
        if len(plan) != len(planned_rows):
            raise ValueError(f"duplicate paper IDs in scope index for {name}")
        pending = {pid:plan[pid] for pid in rejected if pid in plan}
        if len(pending) != len(rejected):
            raise ValueError(f"rejected records do not match the scope index for {name}")

    src = scratch/name
    if not src.is_file():
        download_shard(entry, scope["revision"], scratch)
    if src.stat().st_size != entry["upstream_bytes"] or sha256(src) != entry["upstream_sha256"]:
        raise ValueError(f"source SHA-256 or size mismatch for {name}")

    root.mkdir(parents=True, exist_ok=True)
    quality, targets, body_bytes = Counter(), Counter(), Counter()
    rescued = []
    total = 0
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)/"partition"
        staged.mkdir()
        with pq.ParquetFile(src) as source, (staged/"tokens.bin").open("wb") as sink, pq.ParquetWriter(
                staged/"records.parquet", SCHEMA, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=64, columns=["paper_id","text","license","resolution"]):
                metadata = []
                for i,pid in enumerate(batch.column(0).to_pylist()):
                    if pid not in pending:
                        continue
                    group,split,expected,basis,basis_status,rights_reference,rights_jurisdiction,conditions,license_url = pending.pop(pid)
                    body = batch.column(1)[i].as_py()
                    raw = body.encode("utf-8")
                    if batch.column(2)[i].as_py() != license_url or hashlib.sha256(raw).hexdigest() != expected:
                        raise ValueError(f"source body or licence mismatch for {pid}")
                    result = body_quality(body, batch.column(3)[i].as_py())
                    keys,ng = [],0
                    if result == "screened":
                        grams = word_grams(body)
                        ng,keys = len(grams),band_keys(grams)
                        if not keys:
                            result = "review_insufficient_similarity_features"
                    pos = total
                    if result == "screened":
                        ids = [tok.bos_id, *tok.encode(body), tok.eos_id]
                        np.asarray(ids,dtype="<u2").tofile(sink)
                        total += len(ids)
                        targets[split] += len(ids)-1
                        rescued.append(pid)
                    quality[result] += 1
                    body_bytes[result] += len(raw)
                    metadata.append(dict(
                        paper_id=pid, group_id=group, split=split, source_sha256=expected,
                        license=license_url, research_basis=basis, research_basis_status=basis_status,
                        rights_reference=rights_reference, rights_jurisdiction=rights_jurisdiction,
                        license_conditions=conditions, source_repo=scope["source"],
                        source_revision=scope["revision"], source_file=f"paper_text/{name}",
                        kind="paper", version=None, start=pos, end=total, quality=result,
                        body_bytes=len(raw), characters=len(body), distinct_word_grams=ng, bands=keys,
                    ))
                if metadata:
                    writer.write_table(pa.Table.from_pylist(metadata, schema=SCHEMA))
        if pending:
            raise ValueError(f"{len(pending)} rejected source rows missing from {name}")
        files = {file:sha256(staged/file) for file in ("tokens.bin", "records.parquet")}
        receipt = dict(
            shard=name, identity=identity, base_receipt_sha256=base_hash,
            reviewed_candidates=len(rejected), original_quality=dict(original_quality),
            resulting_quality=dict(quality), recovered_papers=len(rescued),
            recovered_tokens=sum(targets.values()), target_tokens=dict(targets),
            token_file_bytes=2*total, files=files,
        )
        write_json(staged/"receipt.json", receipt)
        os.rename(staged, out)
    return receipt


def _review_job(job):
    return review_shard(*job)


def review_all(inventory_path, scope_path, tokenizer_path, scratch, work, workers=2):
    inventory=json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    scope_path=Path(scope_path); scope=json.loads(scope_path.read_text(encoding="utf-8"))
    index=scope_path.parent/scope["index_file"]
    if inventory["revision"] != scope["revision"] or sha256(index) != scope["index_sha256"]:
        raise ValueError("inventory and scope differ")
    report_path=work/"partitions.json"
    report=json.loads(report_path.read_text(encoding="utf-8"))
    if (report["revision"] != scope["revision"] or report["index_sha256"] != scope["index_sha256"]
            or report["scope_sha256"] != sha256(scope_path)):
        raise ValueError("base partitions differ from the selected scope")
    base_entries={r["shard"]:r for r in report["partitions"]}
    if set(base_entries) != {r["file"] for r in inventory["shards"]}:
        raise ValueError("base partitions do not cover every source shard")
    tok=ByteBPE.load(tokenizer_path)
    if tok.fingerprint != report["tokenizer_sha256"]:
        raise ValueError("review tokenizer differs from base partitions")
    root=work/"reviewed"; root.mkdir(exist_ok=True)
    receipts=[]
    jobs=[(entry,scope,index,tokenizer_path,scratch,work) for entry in inventory["shards"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(_review_job,job) for job in jobs]
        for future in as_completed(futures):
            receipts.append(future.result())
            print(f"reviewed {len(receipts)} / {len(inventory['shards'])} shards",flush=True)
    by_shard={r["shard"]:r for r in receipts}
    receipts=[by_shard[entry["file"]] for entry in inventory["shards"]]
    reviewed_candidates=sum(r["reviewed_candidates"] for r in receipts)
    recovered_papers=sum(r["recovered_papers"] for r in receipts)
    recovered_tokens=sum(r["recovered_tokens"] for r in receipts)
    result=dict(
        revision=scope["revision"], scope_sha256=sha256(scope_path),
        index_sha256=scope["index_sha256"], tokenizer_sha256=tok.fingerprint,
        base_partitions_sha256=sha256(report_path), review_gate="body-screen-v2",
        base_gate="body-screen-v1", reviewed_candidates=reviewed_candidates,
        recovered_papers=recovered_papers, recovered_tokens=recovered_tokens,
        resulting_quality=dict(Counter({})), partitions=receipts,
    )
    quality=Counter()
    for r in receipts:
        quality.update(r["resulting_quality"])
    result["resulting_quality"]=dict(quality)
    write_json(root/"index.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","scope","tokenizer","scratch","work"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--workers",type=int,choices=range(1,5),default=2)
    a=p.parse_args()
    print(json.dumps(review_all(a.inventory,a.scope,a.tokenizer,a.scratch,a.work,a.workers),indent=2))


if __name__=="__main__":
    main()
