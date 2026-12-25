"""Record use decisions for private, noncommercial research against a frozen census.

Every source row is retained in the inventory. A separate manifest selects
one evidenced copy per body. Row-specific grants or applicable exceptions
can be recorded for any licence label, including an absent one.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import duckdb

from scripts.inventory_paper_text import sha256, write_json


# Record the actual variants observed at this dataset revision. NC, SA and ND
# conditions are retained for audit even though the current use is private.
CC = "creativecommons.org/"
REVIEW = {
    CC + "licenses/by/4.0/": ("attribution", "cc-by-4.0"),
    CC + "licenses/by/3.0/": ("attribution", "cc-by-3.0"),
    CC + "publicdomain/zero/1.0/": ("cc0", "cc0-1.0"),
    CC + "licenses/by-sa/4.0/": ("attribution-sharealike", "cc-by-sa-4.0"),
    CC + "licenses/by-nc-sa/4.0/": ("attribution-noncommercial-sharealike", "cc-by-nc-sa-4.0"),
    CC + "licenses/by-nc-sa/3.0/": ("attribution-noncommercial-sharealike", "cc-by-nc-sa-3.0"),
    CC + "licenses/by-nc-nd/4.0/": ("attribution-noncommercial-no-sharing-adaptations", "cc-by-nc-nd-4.0"),
    CC + "licenses/publicdomain/": ("legacy-public-domain-territorial-review", None),
    "arxiv.org/licenses/nonexclusive-distrib/1.0/": ("distribution-grant-to-arxiv", None),
}


def load_exception_profile(path):
    if path is None:
        return None
    profile = json.loads(path.read_text(encoding="utf-8"))
    if (profile.get("basis") != "japan-copyright-act-30-4-candidate"
            or profile.get("jurisdiction") != "Japan"
            or profile.get("scope") != "private-noncommercial-research"
            or profile.get("status") != "candidate"
            or not profile.get("reference") or not profile.get("purpose")
            or not profile.get("conditions_to_verify") or not profile.get("decision_note")):
        raise ValueError("statutory exception profile must state the basis, scope, conditions, purpose and candidate status")
    return profile


def build(inventory_file, plan_file, output, evidence_file=None, exception_profile_file=None):
    inventory = json.loads(inventory_file.read_text())
    plan = json.loads(plan_file.read_text())
    exception_profile = load_exception_profile(exception_profile_file)
    index = plan_file.parent / plan["index_file"]
    if (plan["inventory_sha256"] != sha256(inventory_file) or sha256(index) != plan["index_sha256"]
            or plan.get("all_rows_with_id_and_digest") != inventory["rows"]):
        raise ValueError("expected complete, verified all-licence plan")
    projections = []
    for r in inventory["shards"]:
        f = inventory_file.parent / r["file"]
        if sha256(f) != r["projection_sha256"]:
            raise ValueError("source projection changed")
        projections.append(str(f))
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp, duckdb.connect() as db:
        db.read_parquet(projections, filename=True).create_view("source")
        db.read_parquet(str(index)).create_view("frozen")
        db.execute("CREATE TEMP TABLE rules(label VARCHAR, conditions VARCHAR, license_basis VARCHAR)")
        db.executemany("INSERT INTO rules VALUES (?, ?, ?)", [(url, *values) for url, values in REVIEW.items()])
        db.execute("CREATE TEMP TABLE exception_profile(basis VARCHAR, reference VARCHAR, jurisdiction VARCHAR)")
        if exception_profile is not None:
            db.execute("INSERT INTO exception_profile VALUES (?, ?, ?)", [
                exception_profile["basis"], exception_profile["reference"], exception_profile["jurisdiction"]
            ])
        db.execute("""CREATE TEMP TABLE reviewed(paper_id VARCHAR, digest VARCHAR, basis VARCHAR,
                      reference VARCHAR, jurisdiction VARCHAR, PRIMARY KEY(paper_id, digest))""")
        if evidence_file is not None:
            for line in evidence_file.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                if (entry["basis"] not in ("individual-permission", "applicable-exception")
                        or entry["scope"] != "private-noncommercial-research"
                        or not entry["reference"].strip() or not entry["jurisdiction"].strip()):
                    raise ValueError("paper-specific evidence, jurisdiction and approved use are required")
                db.execute("INSERT INTO reviewed VALUES (?, ?, ?, ?, ?)", [
                    entry["paper_id"], entry["sha256"], entry["basis"], entry["reference"], entry["jurisdiction"]
                ])
            if db.execute("""SELECT count(*) FROM reviewed e ANTI JOIN source s
                             ON s.paper_id=e.paper_id AND s.text_sha256=e.digest""").fetchone()[0]:
                raise ValueError("evidence does not refer to this edition of the paper")
        db.execute("""
            CREATE TEMP TABLE ledger AS
            SELECT s.paper_id, s.text_sha256, s.license, s.resolution, s.primary_category,
                   regexp_extract(s.filename, '(train-[0-9]+-of-[0-9]+[.]parquet)$', 1) AS shard,
                   f.group_id, f.split, f.previous_split,
                    coalesce(r.conditions, 'unconfirmed') AS conditions,
                    coalesce(e.basis, r.license_basis, x.basis) AS basis,
                    CASE WHEN e.basis = 'individual-permission' THEN 'individual-evidence'
                         WHEN e.basis IS NOT NULL THEN 'paper-specific-exception'
                         WHEN r.license_basis IS NOT NULL THEN 'explicit-license'
                         WHEN x.basis IS NOT NULL THEN 'statutory-exception-candidate'
                         ELSE 'awaiting-basis' END AS basis_status,
                    coalesce(e.reference, CASE WHEN r.license_basis IS NOT NULL THEN s.license END,
                             x.reference) AS reference,
                    coalesce(e.jurisdiction, CASE WHEN r.license_basis IS NOT NULL THEN 'Japan' END,
                             x.jurisdiction) AS jurisdiction
            FROM source s LEFT JOIN frozen f USING(text_sha256)
            LEFT JOIN rules r ON regexp_replace(s.license, '^https?://', '')=r.label
            LEFT JOIN reviewed e ON e.paper_id=s.paper_id AND e.digest=s.text_sha256
            LEFT JOIN exception_profile x ON true
        """)
        # Select a source copy with its own rights basis, preserving the global
        # split even when another alias carried different or unknown terms.
        db.execute("""
            CREATE TEMP VIEW usable AS SELECT * FROM ledger WHERE basis IS NOT NULL AND split IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY text_sha256
                ORDER BY CASE basis_status WHEN 'individual-evidence' THEN 0
                                           WHEN 'explicit-license' THEN 1 ELSE 2 END,
                         paper_id, shard) = 1
        """)
        staged = Path(tmp) / "private_research_candidates.parquet"
        db.sql("SELECT * FROM usable ORDER BY shard, paper_id").write_parquet(str(staged), compression="zstd")
        breakdown = db.execute("""
            SELECT license, conditions, basis, basis_status, count(*)
            FROM ledger GROUP BY ALL ORDER BY count(*) DESC
        """).fetchall()
        splits = dict(db.execute("SELECT split, count(*) FROM usable GROUP BY split").fetchall())
        report = {
            "source": plan["source"], "revision": plan["revision"], "config": "paper_text",
            "scope": "private noncommercial research; weights, generated samples and texts stay private",
            "stage": "research-use candidates prior to content and near-duplicate checks",
            "global_index_sha256": plan["index_sha256"], "source_rows": inventory["rows"],
            "evidence_sha256": sha256(evidence_file) if evidence_file else None,
            "exception_profile_sha256": sha256(exception_profile_file) if exception_profile_file else None,
            "exception_profile": exception_profile,
            "licenses": [dict(url=u, conditions=c, basis=b, basis_status=st, rows=n)
                         for u, c, b, st, n in breakdown],
            "rows_with_current_basis": sum(n for _, _, b, st, n in breakdown
                                            if b and st != "statutory-exception-candidate"),
            "rows_with_statutory_exception_candidate": sum(n for _, _, _, st, n in breakdown
                                                             if st == "statutory-exception-candidate"),
            "rows_awaiting_basis": sum(n for _, _, b, st, n in breakdown if not b),
            "split_counts": splits, "candidate_papers": sum(splits.values()),
            "index_file": staged.name, "index_sha256": sha256(staged),
        }
        os.replace(staged, output / staged.name)
        write_json(output / "research_scope.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--exception-profile", type=Path)
    a = p.parse_args()
    report = build(a.inventory, a.plan, a.output, a.evidence, a.exception_profile)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
