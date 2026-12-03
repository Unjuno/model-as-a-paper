"""Prepare a small, stratified GPU qualification corpus from the full research ledger."""
import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import tempfile

import duckdb
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

from model_as_a_paper.data import Corpus, prepare
from scripts.inventory_paper_text import sha256, write_json
from scripts.tokenize_research_shards import body_quality


def pilot_quality(record):
    reason = body_quality(record["text"], record["resolution"])
    if reason == "screened" and r"\section" not in record["text"]:
        return "requires_section_review"
    return reason


def extract_shard(entry, inventory_dir, scope, index, output, scratch, per_train, per_eval):
    shard = entry["file"]
    part = output / (shard + ".jsonl")
    receipt = part.with_suffix(".json")
    identity = [scope["index_sha256"], per_train, per_eval, "private-pilot-v2"]
    if receipt.is_file() and part.is_file():
        saved = json.loads(receipt.read_text())
        if saved["identity"] == identity and saved["sha256"] == sha256(part):
            return saved
        # The v2 body check is stricter. Reuse the verified raw selection and
        # preserve earlier exclusions without downloading the same draws again.
        if saved["identity"] == [*identity[:3],"private-pilot-v1"] and saved["sha256"] == sha256(part):
            counts, exclusions = Counter(), Counter(saved["excluded"])
            with tempfile.TemporaryDirectory(dir=output) as temp:
                staged = Path(temp)/part.name
                with part.open("rb") as src, staged.open("wb") as dest:
                    for line in src:
                        record = json.loads(line)
                        reason = pilot_quality(record)
                        if reason == "screened":
                            dest.write(line)
                            counts[record["planned_split"]] += 1
                        else:
                            exclusions[reason] += 1
                result = dict(saved, identity=identity, sha256=sha256(staged),
                              counts=dict(counts), excluded=dict(exclusions))
                os.replace(staged, part)
                write_json(receipt, result)
                return result
    projection = inventory_dir / shard
    if sha256(projection) != entry["projection_sha256"]:
        raise ValueError("projection differs from inventory")
    with duckdb.connect() as db:
        db.read_parquet(str(projection), file_row_number=True).create_view("projection")
        db.read_parquet(str(index)).create_view("reviewed")
        chosen = db.execute("""
            SELECT p.file_row_number, r.paper_id, r.text_sha256, r.group_id, r.split,
                   r.basis, r.basis_status, r.reference, r.jurisdiction, r.conditions, r.license
            FROM reviewed r JOIN projection p USING(paper_id, text_sha256)
            WHERE r.shard=? AND r.previous_split IS NULL AND r.basis IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY r.split ORDER BY sha256('gpu-pilot-17:' || r.paper_id))
                 <= CASE WHEN r.split='train' THEN ? ELSE ? END
            ORDER BY p.file_row_number
        """, [shard, per_train, per_eval]).fetchall()
    source_name = f"paper_text/{shard}"
    remote = f"datasets/{scope['source']}@{scope['revision']}/{source_name}"
    local = scratch / shard if scratch else None
    handle = (local.open("rb") if local and local.is_file()
              else HfFileSystem().open(remote, "rb", block_size=256 * 1024))
    counts = Counter()
    exclusions = Counter()
    with tempfile.TemporaryDirectory(dir=output) as tmp, handle, pq.ParquetFile(handle) as parquet:
        staged = Path(tmp) / part.name
        ends = list(accumulate(parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)))
        current = -1
        with staged.open("w", encoding="utf-8", newline="\n") as dest:
            for (offset, pid, digest, group_id, split, basis, basis_status,
                 rights_reference, rights_jurisdiction, license_conditions, license_url) in chosen:
                group = bisect_right(ends, offset)
                if current != group:
                    table = parquet.read_row_group(group, columns=["paper_id", "text", "license", "title", "resolution"])
                    current = group
                i = offset - (ends[group - 1] if group else 0)
                row = {col: table[col][i].as_py() for col in table.column_names}
                body = row.pop("text")
                if (row["paper_id"] != pid or row["license"] != license_url
                        or hashlib.sha256(body.encode("utf-8")).hexdigest() != digest):
                    raise ValueError(f"source mismatch for {pid}")
                reason = pilot_quality(dict(text=body, resolution=row["resolution"]))
                if reason != "screened":
                    exclusions[reason] += 1
                    continue
                record = dict(**row, kind="paper", text=body, source_repo=scope["source"],
                              source_revision=scope["revision"], source_file=source_name,
                              source_sha256=digest, version=None, research_basis=basis,
                              research_basis_status=basis_status, rights_reference=rights_reference,
                              rights_jurisdiction=rights_jurisdiction, license_conditions=license_conditions,
                              group_id=group_id.removeprefix("group:"), planned_split=split)
                dest.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[split] += 1
        result = dict(file=part.name, identity=identity, sha256=sha256(staged), counts=dict(counts),
                      screened=len(chosen), excluded=dict(exclusions))
        os.replace(staged, part)
        write_json(receipt, result)
    print(shard, dict(counts), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "scope", "previous-corpus", "work", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--per-train", type=int, default=4)
    p.add_argument("--per-eval", type=int, default=1)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    if min(a.per_train, a.per_eval) < 1 or a.output.exists():
        p.error("positive sample sizes and a new corpus output are required")
    inventory = json.loads(a.inventory.read_text())
    scope = json.loads(a.scope.read_text())
    index = a.scope.parent / scope["index_file"]
    if (scope["revision"] != inventory["revision"] or scope["source"] != inventory["source"]
            or scope["config"] != "paper_text" or sha256(index) != scope["index_sha256"]):
        raise ValueError("research scope or source identity mismatch")
    previous = Corpus(a.previous_corpus)
    if previous.manifest["test_only"]:
        p.error("the research pilot requires a tokenizer from a real paper corpus")
    a.work.mkdir(exist_ok=True, parents=True)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    def extract(entry):
        return extract_shard(entry, a.inventory.parent, scope, index, a.work, a.scratch, a.per_train, a.per_eval)
    with ThreadPoolExecutor(max_workers=a.workers) as workers:
        parts = list(workers.map(extract, inventory["shards"]))
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        src, staged = Path(tmp)/"papers.jsonl", Path(tmp)/"corpus"
        planned = {}
        with src.open("wb") as sink:
            for part in parts:
                with (a.work/part["file"]).open("rb") as f:
                    for line in f:
                        r = json.loads(line)
                        planned[r["paper_id"]] = (r["source_sha256"], "group:"+r["group_id"],
                                                  r["planned_split"], r["license"])
                        sink.write(line)
        manifest = prepare(src, staged, tokenizer_path=previous.path/"tokenizer.json",
                           allowed_licenses={x[3] for x in planned.values()})
        manifest.update(paper_sampling="complete-targets-v1", research_scope_sha256=sha256(a.scope),
                        prior_tokenizer_corpus_sha256=previous.fingerprint)
        write_json(staged/"manifest.json", manifest)
        data = Corpus(staged)
        actual = {r["paper_id"]: (r["source_sha256"], r["group_id"], r["split"], r["license"]) for r in data.records}
        if planned != actual or any(manifest["split_counts"][s] == 0 for s in ("train", "validation", "test")):
            raise ValueError("prepared pilot changed frozen membership or has an empty split")
        old_ids = {r["paper_id"] for r in previous.records}
        old_hashes = {r["source_sha256"] for r in previous.records}
        if old_ids.intersection(actual) or any(v[0] in old_hashes for v in actual.values()):
            raise ValueError("pilot includes a historical paper")
        report = dict(source=scope["source"], revision=scope["revision"], scope_sha256=sha256(a.scope),
                      population_index_sha256=scope["index_sha256"], tokenizer_sha256=data.tokenizer.fingerprint,
                      corpus_sha256=data.fingerprint, split_counts=manifest["split_counts"],
                      shards_consulted=len(parts), shards_with_accepted_papers=sum(bool(p["counts"]) for p in parts),
                      targets_by_split={s:sum(r["end"]-r["start"]-1 for r in data.records if r["split"]==s)
                                        for s in ("train","validation","test")},
                      stored_bytes=sum(p.stat().st_size for p in staged.iterdir()), parts=parts)
        write_json(staged/"research_pilot.json", report)
        del data  # Release Windows memmaps before committing the new directory.
        os.rename(staged, a.output)
    print(json.dumps({k:v for k,v in report.items() if k!="parts"}, indent=2))


if __name__ == "__main__":
    main()
