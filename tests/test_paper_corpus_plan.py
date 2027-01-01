import hashlib
import json
from types import SimpleNamespace

import pytest


def test_all_shard_split_groups_versions_duplicates_and_prior_exposure(tmp_path):
    db_module = pytest.importorskip("duckdb")
    from scripts.inventory_paper_text import sha256
    from scripts.plan_paper_corpus import build_plan

    def digest(s):
        return hashlib.sha256(s.encode()).hexdigest()

    license_url = "https://creativecommons.org/licenses/by/4.0/"
    rows = [(f"2401.{i:05d}", digest(str(i)), license_url) for i in range(200)]
    rows.extend([
        ("ambiguousv1", digest("v1"), license_url), ("ambiguousv2", digest("v2"), license_url),
        ("alias-for-v1", digest("v1"), license_url),
        ("duplicate", digest("0"), license_url), ("prior-conflict", digest("1"), license_url),
        ("unlicensed", digest("unknown"), None),
    ])
    receipts = []
    with db_module.connect() as db:
        for n in range(2):
            path = tmp_path / f"train-{n:05d}-of-00002.parquet"
            db.execute("CREATE OR REPLACE TEMP TABLE input(paper_id VARCHAR, text_sha256 VARCHAR, license VARCHAR)")
            db.executemany("INSERT INTO input VALUES (?, ?, ?)", rows[n::2])
            db.sql("SELECT *, 'single' AS resolution, 'math' AS primary_category FROM input").write_parquet(str(path))
            receipts.append(dict(file=path.name, projection_sha256=sha256(path)))
        inventory = tmp_path / "inventory.json"
        inventory.write_text(json.dumps(dict(source="fixture", revision="a" * 40, rows=len(rows),
                                             shard_count=2, shards=receipts)))
        previous = SimpleNamespace(fingerprint="prior", records=[
            dict(paper_id="duplicate", source_sha256=digest("0"), split="validation"),
            dict(paper_id="prior-conflict", source_sha256=digest("earlier-edition"), split="test"),
            dict(paper_id="2401.00001", source_sha256=digest("1"), split="train"),
        ])
        result = build_plan(inventory, tmp_path / "out", previous)
        index = tmp_path / "out" / result["index_file"]
        db.read_parquet(str(index)).create_view("frozen")
        assert result["candidate_papers"] == 200
        assert db.execute("SELECT count(*) FROM frozen WHERE license IS NULL").fetchone() == (1,)
        assert result["rows_quarantined_for_ambiguous_versions"] == 3
        assert result["prior_split_conflict_digests"] == 1
        assert db.execute("SELECT split FROM frozen WHERE text_sha256 = ?", [digest("0")]).fetchone() == ("validation",)
        assert db.execute("SELECT count(DISTINCT shard) FROM frozen").fetchone() == (2,)
        assert db.execute("SELECT count(DISTINCT text_sha256) FROM frozen").fetchone() == (200,)
        assert all(result["split_counts"][s] > 0 for s in ("train", "validation", "test"))
        from scripts.research_paper_rights import build
        rights = build(inventory, tmp_path / "out" / "paper_split.json", tmp_path / "research")
        assert rights["rows_awaiting_basis"] == 1
        assert rights["candidate_papers"] == 199
        evidence = tmp_path / "permission.jsonl"
        evidence.write_text(json.dumps(dict(paper_id="unlicensed", sha256=digest("unknown"),
                            basis="individual-permission", scope="private-noncommercial-research",
                            reference="fixture grant", jurisdiction="fixture")))
        with_grant = build(inventory, tmp_path / "out" / "paper_split.json", tmp_path / "reviewed", evidence)
        assert with_grant["candidate_papers"] == 200
        assert with_grant["rows_awaiting_basis"] == 0
        exception_profile = tmp_path / "japan-30-4.json"
        exception_profile.write_text(json.dumps(dict(
            basis="japan-copyright-act-30-4-candidate", jurisdiction="Japan",
            scope="private-noncommercial-research", status="candidate",
            reference="https://www.bunka.go.jp/seisaku/chosakuken/aiandcopyright.html",
            purpose="broad paper-genre generation research; not targeted reproduction of a source work",
            conditions_to_verify=["non-enjoyment purpose", "no unfair market harm"],
            decision_note="candidate, not a conclusion that the exception applies to every paper",
        )))
        with_exception = build(inventory, tmp_path / "out" / "paper_split.json",
                               tmp_path / "japan-candidates", exception_profile_file=exception_profile)
        assert with_exception["candidate_papers"] == 200
        assert with_exception["rows_with_statutory_exception_candidate"] == 1
        assert with_exception["rows_awaiting_basis"] == 0
        jp_index = (tmp_path / "japan-candidates" / with_exception["index_file"]).as_posix()
        assert db.execute(f"SELECT basis, basis_status, jurisdiction FROM read_parquet('{jp_index}') "
                          "WHERE paper_id='unlicensed'").fetchone() == (
            "japan-copyright-act-30-4-candidate", "statutory-exception-candidate", "Japan")
        assert db.execute(f"SELECT basis, basis_status FROM read_parquet('{jp_index}') "
                          "WHERE paper_id='2401.00000'").fetchone() == (
            "cc-by-4.0", "explicit-license")
        receipts[0]["projection_sha256"] = "0" * 64
        altered = json.loads(inventory.read_text())
        altered["shards"] = receipts
        inventory.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="checksum"):
            build_plan(inventory, tmp_path / "new", previous)
