"""Resumable paper-data preparation for a Colab work directory and mounted Drive."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

from model_as_a_paper.data import Corpus
from scripts.inventory_paper_text import sha256, write_json


REVISION = "cee894837962fede5612cccf2a4c7cacf49b4c3a"
APPROVED_BASES = frozenset({"explicit-license", "individual-evidence", "paper-specific-exception"})


def install_file(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == source.stat().st_size and sha256(target) == expected:
        return
    tmp=target.with_name(target.name+".part-"+uuid.uuid4().hex)
    try:
        with source.open("rb") as src, tmp.open("xb") as dest:
            shutil.copyfileobj(src,dest,length=4*1024**2)
            dest.flush()
            os.fsync(dest.fileno())
        if sha256(tmp)!=expected:
            raise ValueError(f"Drive copy checksum mismatch for {target.name}")
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


def publish_corpus(source, target, extra=()):
    """Publish only after every declared block and requested sidecar is verified."""
    data=Corpus(source)
    if data.blocks is None:
        raise ValueError("expected compact paper blocks")
    plan=dict(data.manifest["files"])
    plan.update({"blocks/"+b["file"]:b["sha256"] for b in data.manifest["blocks"]})
    plan.update({n:sha256(source/n) for n in extra})
    plan["manifest.json"]=data.fingerprint
    def matches_target():
        return all((target/name).is_file() and sha256(target/name) == h for name,h in plan.items())
    if target.exists():
        if matches_target():
            return target
        if not (target/"manifest.json").exists():
            # A transport may have uploaded only some blocks before disconnect.
            # The manifest is the final availability marker on this path.
            for name, expected in plan.items():
                install_file(source/name, target/name, expected)
            if matches_target():
                return target
        raise ValueError("Drive corpus directory has a different or damaged release")
    staging=target.parent/("."+target.name+".assembling-"+data.fingerprint[:16])
    for name,expected in plan.items():
        install_file(source/name,staging/name,expected)
    try:
        os.rename(staging,target)
    except OSError:
        if not matches_target():
            raise
    return target


def run_module(name,*args):
    subprocess.run([sys.executable,"-m","scripts."+name,*map(str,args)],check=True)


def prepare_index(work, previous, evidence=None, exception_profile=None):
    inventory=work/"catalog"/REVISION/"inventory.json"
    if not inventory.is_file():
        run_module("inventory_paper_text","--revision",REVISION,"--output",work/"catalog")
    plan=work/"all-papers"/"paper_split.json"
    if not plan.is_file():
        run_module("plan_paper_corpus","--inventory",inventory,"--output",plan.parent,"--previous-corpus",previous)
    # An inventory profile is useful for counting candidates, not a training grant.
    exception_hash=sha256(exception_profile) if exception_profile else None
    evidence_hash = sha256(evidence) if evidence else None
    scope_key=hashlib.sha256(json.dumps(dict(evidence=evidence_hash,exception=exception_hash),
                                        sort_keys=True,separators=(",",":")).encode()).hexdigest()[:16]
    scope=work/("research-scope-"+scope_key)/"research_scope.json"
    if not scope.is_file():
        args = ["--evidence", evidence] if evidence else []
        if exception_profile:
            args += ["--exception-profile", exception_profile]
        run_module("research_paper_rights","--inventory",inventory,"--plan",plan,"--output",scope.parent,*args)
    ledger = json.loads(scope.read_text())
    if (ledger["revision"] != REVISION or ledger["evidence_sha256"] != evidence_hash
            or ledger["exception_profile_sha256"] != exception_hash
            or sha256(scope.parent/ledger["index_file"]) != ledger["index_sha256"]):
        raise ValueError("research ledger identity mismatch")
    return inventory,scope


def ensure_previous(work):
    previous=work/"tokenizer-source"
    if not previous.exists():
        run_module("setup_training","--source","sample","--revision",REVISION,"--output",previous)
    data=Corpus(previous)
    rows = sorted((r["paper_id"], r["group_id"], r["source_sha256"], r["split"]) for r in data.records)
    split_digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if (data.tokenizer.fingerprint!="302a77d4e808f1a5f5bf98730dcb7a0f4886649bdfa7af05d0f8632082c358ee"
            or split_digest != "33875877e4b111fa32c78d2b102b11e016fb616f449c59945e9ee2375b8c320b"):
        raise ValueError("historical tokenizer or paper split differs from the retained parent")
    return previous


def require_approved(data):
    bases = data.record_value_counts("research_basis_status")
    if not bases or not bases.keys() <= APPROVED_BASES:
        raise ValueError("unreviewed candidate or unknown research basis cannot be used for training")


def check_groups(table):
    """One canonical paper per group, with no edition or exact body alias."""
    import pyarrow.compute as pc
    for name in ("group_id", "paper_id", "source_sha256"):
        if table[name].null_count or pc.count_distinct(table[name]).as_py() != len(table):
            raise ValueError(f"missing or duplicate paper group, id or body ({name})")


def prepared_release(drive_data, pilot):
    """Adopt an offline release only with its final manifest and matching audit."""
    purpose = "smoke" if pilot else "pretraining"
    path = drive_data/("prepared-"+purpose+"-v1")
    if not path.exists():
        return None
    if not (path/"manifest.json").is_file():
        raise ValueError(f"unfinished {purpose} transfer, waiting for the verified manifest")
    report = release_audit(path, pilot)
    if (report.get("purpose") != purpose or report.get("source_shards") != 50
            or report.get("review_gate") != "body-screen-v2"
            or not report.get("inventory_sha256") or not report.get("inventory_audit_sha256")):
        raise ValueError("unexpected prepared release provenance")
    return path


def release_audit(path, pilot, *, inventory_only=False):
    data = Corpus(path)
    sampled = pilot and not (path/"research_audit.json").is_file()
    sidecar = "qualification-audit.json" if sampled else "research_audit.json"
    report = json.loads((path/sidecar).read_text(encoding="utf-8"))
    identity = data.manifest["input_sha256"] if sampled else data.fingerprint
    if (data.blocks is None or data.manifest["test_only"] or report["revision"] != REVISION
            or report["corpus_sha256"] != identity or report["split_counts"] != data.manifest["split_counts"]
            or (pilot != (sampled or report.get("purpose") == "smoke"))
            or (sampled and (report.get("body_gate") not in {"private-pilot-v2", "private-pilot-v3"}
                           or report["shards_consulted"] != 50
                           or report["pairs_with_jaccard_at_least_0_8"] or report["historical_near_duplicates"]))):
        raise ValueError("corpus audit does not describe this research release")
    if data.record_value_counts("split") != data.manifest["split_counts"]:
        raise ValueError("paper records differ from split counts")
    if not sampled and report.get("research_basis_counts") != data.record_value_counts("research_basis_status"):
        raise ValueError("corpus audit omits or miscounts research-use basis statuses")
    if report.get("purpose") is not None:
        import pyarrow.compute as pc
        table = data.blocks.records.table
        check_groups(table)
        shards = {f"paper_text/train-{i:05d}-of-00050.parquet" for i in range(50)}
        if (report.get("inventory_sha256") != data.manifest["input_sha256"]
                or set(data.record_unique_values("kind")) != {"paper"}
                or set(data.record_unique_values("source_repo")) != {"secemp9/arxiv-complete"}
                or set(data.record_unique_values("source_revision")) != {REVISION}
                or not set(data.record_unique_values("source_file")) <= shards
                or report.get("stored_token_bytes") != 2 * data.manifest["tokens"]):
            raise ValueError("prepared paper source identity differs")
        sizes = pc.subtract(pc.subtract(table["end"], table["start"]), 1)
        targets = {name: pc.sum(pc.filter(sizes, pc.equal(table["split"], name))).as_py()
                   for name in ("train", "validation", "test")}
        if targets != report.get("target_tokens"):
            raise ValueError("prepared paper target totals differ")
    if not inventory_only:
        require_approved(data)
    # Check completeness before adopting a release. PaperBlocks also verifies
    # the declared SHA-256 before opening each selected block for reading.
    for spec in data.manifest["blocks"]:
        block = path/"blocks"/spec["file"]
        if not block.is_file() or block.stat().st_size != spec["tokens"] * 2:
            raise ValueError(f"missing or partial token block {block.name}")
    data.require_holdouts()
    return report


def ensure_pilot(work, drive_data, evidence=None):
    if evidence is None:
        ready = prepared_release(drive_data, True)
        if ready is not None:
            return ready
    previous=ensure_previous(work)
    inventory,scope=prepare_index(work,previous,evidence)
    ledger=json.loads(scope.read_text())
    target=drive_data/("qualification-corpus-"+ledger["index_sha256"][:12])
    if (target/"manifest.json").is_file():
        release_audit(target, True)
        return target
    scope_key=ledger["index_sha256"][:12]
    raw=work/("research-pilot-"+scope_key)
    if not raw.exists():
        run_module("prepare_research_pilot","--inventory",inventory,"--scope",scope,"--previous-corpus",previous,
                   "--work",work/("pilot-extraction-"+scope_key),"--output",raw)
    audit=work/("qualification-audit-"+scope_key+".json")
    run_module("audit_research_pilot","--corpus",raw,"--previous-corpus",previous,"--output",audit)
    compact=work/("compact-pilot-"+scope_key)
    if not compact.exists():
        run_module("pack_paper_blocks","--from-pilot",raw,"--output",compact,"--block-tokens",1024*1024)
    shutil.copyfile(audit,compact/"qualification-audit.json")
    return publish_corpus(compact,target,extra=("qualification-audit.json",))


def ensure_full(work, drive_data, evidence=None):
    from scripts.finalize_research_corpus import finalize
    if evidence is None:
        ready = prepared_release(drive_data, False)
        if ready is not None:
            return ready
    previous=ensure_previous(work)
    inventory_file,scope_file=prepare_index(work,previous,evidence)
    scope=json.loads(scope_file.read_text())
    target=drive_data/("training-corpus-"+scope["index_sha256"][:12])
    partitions=drive_data/("token-partitions-"+scope["index_sha256"][:12])
    if (target/"manifest.json").is_file() and (target/"research_audit.json").is_file():
        release_audit(target, False)
        # A resumed upload may be visible in Drive before all its bytes are
        # durable. Preserve the separate source receipts on this path.
        return target
    inventory=json.loads(inventory_file.read_text())
    index=scope_file.parent/scope["index_file"]
    partitions.mkdir(parents=True,exist_ok=True)
    receipts=[]
    tokenizer_hash = Corpus(previous).tokenizer.fingerprint
    pending = []
    for entry in inventory["shards"]:
        name=entry["file"]
        part=partitions/Path(name).stem
        if (part/"receipt.json").is_file():
            r=json.loads((part/"receipt.json").read_text())
            census = json.loads((part/"body-census.json").read_text())
            if (r["identity"] != [entry["upstream_sha256"],scope["index_sha256"],tokenizer_hash,"body-screen-v2"]
                    or not all(sha256(part/k)==h for k,h in r["files"].items())
                    or census["source_sha256"] != entry["upstream_sha256"] or census["revision"] != REVISION
                    or census["row_stats_sha256"] != sha256(part/"body-stats.parquet")):
                raise ValueError(f"persistent partition differs for {name}")
        else:
            pending.append(entry)
            continue
        receipts.append(r)
        print(f"Verified source partitions {len(receipts)} / {len(inventory['shards'])}",flush=True)
    if pending:
        workers = min(2, len(pending))
        print(f"Preparing {len(pending)} remaining source partitions with {workers} CPU workers", flush=True)
        run_module("prepare_full_research_shards", "--inventory", inventory_file,
                   "--scope", scope_file, "--tokenizer", previous/"tokenizer.json",
                   "--partitions", partitions, "--work", work, "--workers", workers)
        for entry in pending:
            part = partitions/Path(entry["file"]).stem
            r = json.loads((part/"receipt.json").read_text())
            if (r["identity"] != [entry["upstream_sha256"],scope["index_sha256"],tokenizer_hash,"body-screen-v2"]
                    or any(sha256(part/k)!=v for k,v in r["files"].items())):
                raise ValueError(f"persistent partition differs for {entry['file']}")
            census = json.loads((part/"body-census.json").read_text())
            if (census["source_sha256"] != entry["upstream_sha256"] or census["revision"] != REVISION
                    or census["row_stats_sha256"] != sha256(part/"body-stats.parquet")):
                raise ValueError(f"persistent body census differs for {entry['file']}")
            receipts.append(r)
            print(f"Verified source partitions {len(receipts)} / {len(inventory['shards'])}",flush=True)
    if sum(r["candidate_papers"] for r in receipts)!=scope["candidate_papers"]:
        raise ValueError("full research-use population coverage mismatch")
    receipts_by_shard = {r["shard"]: r for r in receipts}
    receipts = [receipts_by_shard[entry["file"]] for entry in inventory["shards"]]
    write_json(partitions/"partitions.json",dict(revision=REVISION,index_sha256=scope["index_sha256"],
               scope_sha256=sha256(scope_file),tokenizer_sha256=tokenizer_hash,partitions=receipts))
    # Assemble immutable blocks on the persistent volume, so the local VM
    # only needs one source shard and its working token partition at a time.
    finalize(partitions,previous,target,8*1024**2)
    release_audit(target, False)
    # Remove this build's scratch partitions only after every published block
    # can be read back and matches its manifest, including the last block.
    for spec in json.loads((target/"manifest.json").read_text())["blocks"]:
        if sha256(target/"blocks"/spec["file"]) != spec["sha256"]:
            raise ValueError("Drive token block verification failed, keeping source partitions")
    _cleanup_verified_partitions(partitions)
    return target


def _cleanup_verified_partitions(path):
    """Remove only generated token partitions after the final corpus passes audit."""
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        # The durable corpus is already verified; a Drive cleanup failure must
        # not make the valid training data appear unusable.
        print(f"Could not remove verified intermediate partitions at {path}: {exc}", flush=True)
