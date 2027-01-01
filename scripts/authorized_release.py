"""Derive a training release from an already screened, immutable inventory.

The full inventory may contain unconfirmed candidates. No text is decoded,
normalised or re-tokenised. The tokenizer, paper groups and splits are inherited.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.compute as pc

from model_as_a_paper.data import Corpus, digest
from scripts.colab_paper_data import REVISION, check_groups, release_audit
from scripts.inventory_paper_text import write_json
from scripts.pack_paper_blocks import pack
from scripts.research_paper_rights import REVIEW


def check_paper(row):
    if (row["source_repo"] != "secemp9/arxiv-complete" or row["source_revision"] != REVISION
            or not row["source_file"].startswith("paper_text/") or row["kind"] != "paper"):
        raise ValueError("unexpected source for a screened paper")
    label = (row["license"] or "").removeprefix("https://").removeprefix("http://")
    if row["research_basis_status"] == "explicit-license":
        if (not row["research_basis"]
                or REVIEW.get(label) != (row["license_conditions"], row["research_basis"])):
            raise ValueError("paper licence does not support the reported basis")
        # Some older inventories stored a general statutory reference even for
        # a CC paper. Retain the exact licence URL as its evidence instead.
        row["rights_reference"] = row["license"]
    elif (row["research_basis_status"] != "individual-evidence"
          or row["research_basis"] != "individual-permission" or not row["rights_reference"]):
        raise ValueError("paper has no confirmed grant")


def derive(source, target, *, expected_manifest, pilot=False, block_tokens=8*1024**2):
    if target.exists() or digest(source/"manifest.json") != expected_manifest:
        raise ValueError("expected new output and verified inventory identity")
    inventory = release_audit(source, False, inventory_only=True)
    if inventory.get("review_gate") != "body-screen-v2":
        raise ValueError("expected completed body and similarity review")
    data = Corpus(source)
    table = data.blocks.records.table
    approved = pa.array(["explicit-license", "individual-evidence"])
    selected = table.filter(pc.is_in(table["research_basis_status"], value_set=approved))
    check_groups(selected)
    basis, targets, quotas = Counter(), Counter(), Counter()
    shards = set()

    def records():
        for batch in selected.to_batches(max_chunksize=1024):
            for row in batch.to_pylist():
                check_paper(row)
                start, end = row["start"], row["end"]
                split, shard = row["split"], row["source_file"]
                shards.add(shard)
                # A deterministic sample for transport and optimizer checks.
                # The main release has no length cutoff or per-shard quota.
                if pilot and (quotas[shard, split] >= (4 if split == "train" else 1)
                              or end-start > 65536):
                    continue
                quotas[shard, split] += 1
                basis[row["research_basis_status"]] += 1
                targets[split] += end-start-1
                if sum(basis.values()) % 50000 == 0:
                    print(f"Verified and copied {sum(basis.values())} papers", flush=True)
                yield row, data.blocks.read(start, end)

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        dest = Path(temp)/"release"
        manifest = pack(records(), data.tokenizer, dest, block_tokens, expected_manifest)
        if not pilot and sum(basis.values()) != len(selected):
            raise ValueError("incomplete selection")
        audit = dict(revision=REVISION, corpus_sha256=digest(dest/"manifest.json"),
                     inventory_sha256=expected_manifest, inventory_audit_sha256=digest(source/"research_audit.json"),
                     research_basis_counts=dict(basis), split_counts=manifest["split_counts"],
                     review_gate=inventory["review_gate"], source_shards=len(shards), target_tokens=dict(targets),
                     purpose="smoke" if pilot else "pretraining", stored_token_bytes=2*manifest["tokens"])
        write_json(dest/"research_audit.json", audit)
        release_audit(dest, pilot)
        os.rename(dest, target)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--expected-manifest", required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    print(json.dumps(derive(args.source, args.target, expected_manifest=args.expected_manifest, pilot=args.pilot)))


if __name__ == "__main__":
    main()
