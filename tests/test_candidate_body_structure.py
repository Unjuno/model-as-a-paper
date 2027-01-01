import pytest


def test_structure_audit_keeps_marker_anomalies_descriptive_and_checks_full_join(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import pyarrow.parquet as pq
    from scripts.audit_candidate_body_structure import audit
    from scripts.inventory_paper_text import sha256, write_json

    revision = "a" * 40
    shard = "train-00000-of-00001.parquet"
    source_hash = "b" * 64
    scope_index = tmp_path / "scope.parquet"
    candidates = [
        dict(paper_id="p1", resolution="single", split="train"),
        dict(paper_id="p2", resolution="resolved", split="validation"),
        dict(paper_id="p3", resolution="fallback", split="test"),
    ]
    pq.write_table(pa.Table.from_pylist(candidates), scope_index)
    stats_path = tmp_path / "body-census" / (shard.removesuffix(".parquet") + ".parquet")
    stats_path.parent.mkdir()
    stats = [
        dict(paper_id="p1", utf8_bytes=1200, characters=1200, document_starts=1,
             document_ends=1, contains_nul=False, pdf_wrapper=False),
        dict(paper_id="p2", utf8_bytes=1400, characters=1400, document_starts=1,
             document_ends=2, contains_nul=False, pdf_wrapper=False),
        dict(paper_id="p3", utf8_bytes=1600, characters=1600, document_starts=0,
             document_ends=0, contains_nul=False, pdf_wrapper=False),
    ]
    pq.write_table(pa.Table.from_pylist(stats), stats_path)
    row_stats_hash = sha256(stats_path)
    inventory = dict(source="fixture", config="paper_text", revision=revision,
                     rows=3, shards=[dict(file=shard, upstream_sha256=source_hash, rows=3)])
    scope = dict(revision=revision, candidate_papers=3, split_counts=dict(train=1,validation=1,test=1),
                 index_file=scope_index.name, index_sha256=sha256(scope_index))
    census = dict(revision=revision, shard_count=1, totals=dict(rows=3), shards=[
        dict(shard=shard, source_sha256=source_hash, row_stats_sha256=row_stats_hash)
    ])
    inv_path, scope_path = tmp_path / "inventory.json", tmp_path / "scope.json"
    census_path = stats_path.parent / "body_census.json"
    write_json(inv_path, inventory)
    write_json(scope_path, scope)
    write_json(census_path, census)

    report = audit(inv_path, scope_path, census_path)
    assert report["candidate_missing_from_census"] == 0
    assert report["body_structure_categories"]["single_marker_pair"]["papers"] == 1
    assert report["body_structure_categories"]["extra_end_marker"]["papers"] == 1
    assert report["body_structure_categories"]["fallback_path_concatenation"]["papers"] == 1
    assert "do not decide training inclusion" in report["interpretation"]


def test_structure_audit_rejects_stale_row_stats(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import pyarrow.parquet as pq
    from scripts.audit_candidate_body_structure import audit
    from scripts.inventory_paper_text import sha256, write_json

    revision = "a" * 40
    shard = "train-00000-of-00001.parquet"
    source_hash = "b" * 64
    scope_index = tmp_path / "scope.parquet"
    pq.write_table(pa.Table.from_pylist([dict(paper_id="p1", resolution="single", split="train")]), scope_index)
    stats_path = tmp_path / "body" / "train-00000-of-00001.parquet"
    stats_path.parent.mkdir()
    pq.write_table(pa.Table.from_pylist([dict(paper_id="p1", utf8_bytes=1200, characters=1200,
        document_starts=1, document_ends=1, contains_nul=False, pdf_wrapper=False)]), stats_path)
    write_json(tmp_path / "inventory.json", dict(source="fixture", config="paper_text", revision=revision,
        rows=1, shards=[dict(file=shard, upstream_sha256=source_hash, rows=1)]))
    write_json(tmp_path / "scope.json", dict(revision=revision, candidate_papers=1,
        split_counts=dict(train=1,validation=0,test=0), index_file=scope_index.name,
        index_sha256=sha256(scope_index)))
    write_json(stats_path.parent / "body_census.json", dict(revision=revision, shard_count=1, totals=dict(rows=1),
        shards=[dict(shard=shard, source_sha256=source_hash, row_stats_sha256="0"*64)]))
    with pytest.raises(ValueError, match="body-stat checksum"):
        audit(tmp_path / "inventory.json", tmp_path / "scope.json", stats_path.parent / "body_census.json")
