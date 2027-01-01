"""Pack verified, split-assigned paper token partitions into an immutable corpus.

One block holds up to the requested token count, except for a single longer
paper. Offsets never cross files. A failed build leaves the destination free.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from model_as_a_paper.data import Corpus, digest
from scripts.inventory_paper_text import write_json


RECORD_SCHEMA = pa.schema([
    ("paper_id", pa.string()), ("group_id", pa.string()), ("version", pa.string()),
    ("source_sha256", pa.string()), ("license", pa.string()), ("source_repo", pa.string()),
    ("source_revision", pa.string()), ("source_file", pa.string()), ("research_basis", pa.string()),
    ("research_basis_status", pa.string()), ("rights_reference", pa.string()),
    ("rights_jurisdiction", pa.string()), ("license_conditions", pa.string()),
    ("kind", pa.string()), ("split", pa.string()), ("start", pa.int64()), ("end", pa.int64()),
])


def _validate_token_ids(ids, tokenizer):
    if np.max(ids) >= len(tokenizer.tokens) or np.min(ids) < 0:
        raise ValueError("invalid token in paper block")


def pack(papers, tokenizer, dest, block_tokens, provenance, *, test_only=False,
         token_ids_verified=False):
    if dest.exists() or block_tokens < 2:
        raise ValueError("a new output and a positive block capacity are required")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/"corpus"
        blocks = staged/"blocks"
        blocks.mkdir(parents=True)
        tokenizer.save(staged/"tokenizer.json")
        total = current = 0
        specs, rows = [], []
        counts = dict(train=0, validation=0, test=0)
        sink = None
        def finish_block():
            if sink is not None:
                sink.flush()
                os.fsync(sink.fileno())
                sink.close()
                path = Path(sink.name)
                specs.append(dict(file=path.name, sha256=digest(path), start=total-current, tokens=current))
        try:
            with pq.ParquetWriter(staged/"records.parquet", RECORD_SCHEMA, compression="zstd") as writer:
                for r, ids in papers:
                    if (r.get("source_kind") == "test_fixture" and not test_only
                            or r["kind"] != "paper" or not r.get("research_basis")
                            or r.get("research_basis_status") not in {
                                "explicit-license", "individual-evidence", "paper-specific-exception",
                                "statutory-exception-candidate",
                            }
                            or not r.get("rights_jurisdiction") or not r.get("license_conditions")
                            or r["split"] not in counts
                            or len(ids)<2 or ids[0]!=tokenizer.bos_id or ids[-1]!=tokenizer.eos_id):
                        raise ValueError("invalid paper or missing auditable rights basis")
                    # The corpus finalizer may skip this scan only after it has
                    # verified the SHA-256 receipts for every token partition
                    # and bound them to this tokenizer. Generic callers retain
                    # the defensive check by default.
                    if not token_ids_verified:
                        _validate_token_ids(ids, tokenizer)
                    if sink is None or (current and current+len(ids)>block_tokens):
                        finish_block()
                        sink = (blocks/f"tokens-{len(specs):06d}.bin").open("xb")
                        current = 0
                    np.asarray(ids, dtype="<u2").tofile(sink)
                    rows.append(dict(r, start=total, end=total+len(ids)))
                    current += len(ids)
                    total += len(ids)
                    counts[r["split"]] += 1
                    if len(rows) == 1024:
                        writer.write_table(pa.Table.from_pylist(rows, schema=RECORD_SCHEMA))
                        rows.clear()
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=RECORD_SCHEMA))
                finish_block()
        finally:
            if sink is not None and not sink.closed:
                sink.close()
        if not all(counts.values()):
            raise ValueError("empty split in packed corpus")
        manifest = dict(format="map-paper-blocks-v1", blocks=specs, tokens=total, split_counts=counts,
                        tokenizer_hash=tokenizer.fingerprint, vocab_size=tokenizer.capacity,
                        actual_vocab_size=len(tokenizer.tokens), tokenizer_training_paper_ids=[], test_only=test_only,
                        input_sha256=provenance, paper_sampling="complete-block-targets-v1",
                        files={n:digest(staged/n) for n in ("tokenizer.json", "records.parquet")})
        write_json(staged/"manifest.json", manifest)
        verified = Corpus(staged)
        verified.require_holdouts()
        del verified
        os.rename(staged, dest)
    return manifest


def from_pilot(source, output, block_tokens):
    corpus = Corpus(source)
    if corpus.blocks is not None or corpus.manifest["test_only"] or not (source/"research_pilot.json").is_file():
        raise ValueError("expected a verified paper research pilot")
    report = json.loads((source/"research_pilot.json").read_text())
    if report["corpus_sha256"] != corpus.fingerprint:
        raise ValueError("pilot report does not match its corpus")
    # Physical order interleaves source shards before the first small run.
    by_shard = {}
    for r in corpus.records:
        by_shard.setdefault(r["source_file"], []).append(r)
    def records():
        for i in range(max(map(len, by_shard.values()))):
            for group in by_shard.values():
                if i < len(group):
                    r = group[i]
                    yield r, corpus.tokens[r["start"]:r["end"]]
    return pack(records(), corpus.tokenizer, output, block_tokens, corpus.fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-tokens", type=int, default=8*1024**2)
    args = parser.parse_args()
    m = from_pilot(args.from_pilot, args.output, args.block_tokens)
    print(json.dumps({k:m[k] for k in ("format", "tokens", "split_counts", "tokenizer_hash")}))


if __name__ == "__main__":
    main()
