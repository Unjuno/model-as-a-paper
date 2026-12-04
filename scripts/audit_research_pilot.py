"""Check every pilot document and every cross-split pair before the GPU qualification run."""
import argparse
import hashlib
import json
from pathlib import Path

from model_as_a_paper.data import Corpus, canonical_id
from scripts.audit_paper_run import overlap_scores, shingles
from scripts.inventory_paper_text import write_json
from scripts.prepare_research_pilot import pilot_quality


def audit(path, parent_path):
    data, parent = Corpus(path), Corpus(parent_path)
    if data.tokenizer.fingerprint != parent.tokenizer.fingerprint:
        raise ValueError("pilot tokenizer differs from the retained parent")
    plan = json.loads((path/"research_pilot.json").read_text(encoding="utf-8"))
    if plan["corpus_sha256"] != data.fingerprint:
        raise ValueError("pilot audit scope differs from the source manifest")
    previous_ids = {canonical_id(r["paper_id"]) for r in parent.records}
    previous_hashes = {r["source_sha256"] for r in parent.records}
    groups, hashes, observed = {}, set(), {}
    for r in data.records:
        pid = r["paper_id"]
        ids = data.tokens[r["start"]:r["end"]]
        body = data.tokenizer.decode(ids[1:-1].tolist())
        h = hashlib.sha256(body.encode()).hexdigest()
        if (r["kind"] != "paper" or r["planned_split"] != r["split"] or not r["research_basis"]
                or pilot_quality(dict(text=body, resolution=r["resolution"])) != "screened"
                or canonical_id(pid) in previous_ids or h in previous_hashes
                or h != r["source_sha256"] or h in hashes or pid in observed):
            raise ValueError(f"pilot source/identity mismatch for {pid}")
        if groups.setdefault(r["group_id"], r["split"]) != r["split"]:
            raise ValueError("paper group spans multiple splits")
        hashes.add(h)
        observed[pid] = shingles(body)
    count, near, highest = overlap_scores(data.records, observed)
    if near:
        raise ValueError(f"{near} cross-split pairs require near-duplicate review")
    previous_pairs = previous_near = 0
    for old in parent.records:
        tokens = parent.tokens[old["start"]+1:old["end"]-1].tolist()
        old_grams = shingles(parent.tokenizer.decode(tokens))
        for new in data.records:
            if new["split"] == old["split"]:
                continue
            previous_pairs += 1
            new_grams = observed[new["paper_id"]]
            if min(len(old_grams), len(new_grams)) < .8*max(len(old_grams), len(new_grams)):
                continue
            shared = len(old_grams & new_grams)
            previous_near += shared/max(1,len(old_grams)+len(new_grams)-shared) >= .8
    if previous_near:
        raise ValueError("historical and pilot papers overlap across splits")
    return dict(corpus_sha256=data.fingerprint, tokenizer_sha256=data.tokenizer.fingerprint,
                revision=plan["revision"], scope_sha256=plan["scope_sha256"], body_gate="private-pilot-v3",
                population_index_sha256=plan["population_index_sha256"], shards_consulted=plan["shards_consulted"],
                papers=len(observed), split_counts=data.manifest["split_counts"],
                cross_split_pairs=count, max_cross_split_word_fivegram_jaccard=highest,
                pairs_with_jaccard_at_least_0_8=near, prior_ids_or_text_hashes_reused=0,
                historical_cross_split_pairs=previous_pairs, historical_near_duplicates=previous_near)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "previous-corpus", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    report = audit(args.corpus, args.previous_corpus)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
