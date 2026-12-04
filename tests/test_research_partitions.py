import hashlib
import json
from pathlib import Path

import pytest


def test_previous_pilot_selection_applies_the_full_body_gate_without_redownloading(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    pytest.importorskip("huggingface_hub")
    from scripts.inventory_paper_text import sha256, write_json
    from scripts.prepare_research_pilot import extract_shard
    shard = "train-00000-of-00001.parquet"
    part = tmp_path/(shard+".jsonl")
    clean = r"\begin{document}\section{Results}"+" An example measurement."*120+r"\end{document}"
    wrapper = r"\begin{document}\includepdf{x}\end{document}\section{Archive}"+" unused tail"*150
    rows = [dict(text=body, resolution=resolution, planned_split=split) for body,resolution,split in (
        (clean, "single", "train"), (clean, "fallback", "test"), (wrapper, "resolved", "validation"))]
    part.write_text("".join(json.dumps(r)+"\n" for r in rows))
    write_json(part.with_suffix(".json"), dict(file=part.name, identity=["scope",4,1,"private-pilot-v1"],
               sha256=sha256(part), counts=dict(train=1,validation=1,test=1), screened=3, excluded={}))
    result = extract_shard({"file":shard}, tmp_path, {"index_sha256":"scope"}, None, tmp_path, None, 4, 1)
    assert result["counts"] == {"train":1} and sum(result["excluded"].values()) == 2
    assert result["excluded"] == {"review_concatenated_files":1,"review_wrapper_or_short_body":1}
    assert result["identity"][-1] == "private-pilot-v3" and result["sha256"] == sha256(part)
    assert json.loads(part.read_text()) == rows[0]


def test_tokenization_keeps_provenance_and_reviews_ambiguous_sources(tmp_path):
    pa=pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import pyarrow.parquet as pq
    from scripts.inventory_paper_text import sha256
    from scripts.tokenize_research_shards import tokenize
    from model_as_a_paper.tokenizer import ByteBPE
    raw,work=tmp_path/"raw",tmp_path/"work"
    raw.mkdir(); work.mkdir()
    name="train-00000-of-00001.parquet"
    text=(r"\begin{document}\section{Methods}"+"\n"
          +" ".join("Measurement number "+str(i)+" was compared in this experiment." for i in range(350))
          +r"\end{document}")
    rows=[dict(paper_id="p"+str(i),text=text+str(i),resolution=m,license="fixture") for i,m in
          enumerate(["single","fallback","single"])]
    pq.write_table(pa.Table.from_pylist(rows),raw/name)
    index=tmp_path/"research.parquet"
    use=[dict(paper_id=r["paper_id"],group_id="group:"+r["paper_id"],split="train",
              text_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),license="fixture",
              basis="fixture",basis_status="explicit-license",reference="fixture grant",
              jurisdiction="fixture",conditions="fixture conditions",shard=name) for r in rows[:2]]
    pq.write_table(pa.Table.from_pylist(use),index)
    tok=ByteBPE(capacity=300);tok_path=tmp_path/"tok.json";tok.save(tok_path)
    entry=dict(file=name,upstream_bytes=(raw/name).stat().st_size,upstream_sha256=sha256(raw/name))
    scope=dict(source="fixture",revision="1"*40,index_sha256=sha256(index))
    job=(entry,scope,index,tok_path,raw,work)
    result=tokenize(job)
    assert result["candidate_papers"]==2 and result["quality"]=={"screened":1,"review_concatenated_files":1}
    assert result["target_tokens"]["train"]==len(tok.encode(rows[0]["text"]))+1
    assert tokenize(job)==result
    record=pq.read_table(work/name.removesuffix(".parquet")/"records.parquet").to_pylist()[0]
    assert record["source_sha256"]==use[0]["text_sha256"] and record["research_basis"]=="fixture"
    assert record["research_basis_status"]=="explicit-license" and record["rights_reference"]=="fixture grant"


def test_v2_review_pass_recovers_resolved_marker_variants_without_text_leakage(tmp_path):
    pa=pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import pyarrow.parquet as pq
    from model_as_a_paper.tokenizer import ByteBPE
    from scripts.inventory_paper_text import sha256
    from scripts.review_research_partitions import review_shard
    from scripts.tokenize_research_shards import SCHEMA

    raw,scratch,work=tmp_path/"raw",tmp_path/"scratch",tmp_path/"work"
    raw.mkdir();scratch.mkdir();work.mkdir()
    name="train-00000-of-00001.parquet"
    prose=" ".join(f"Observation {i} compares measured values with the predicted distribution." for i in range(240))
    bodies=[
        r"\documentclass{article}\begin{document}\section{Results}"+prose
          +r"\begin{verbatim}\begin{document} sample \end{verbatim}"+prose
          +r"\end{document}\end{document}",
        r"\documentstyle{article}\title{Results}\section{Discussion}"+prose+r"\bye",
        r"\begin{document}\section{Fallback}"+prose+r"\end{document}",
    ]
    resolutions=["single","resolved","fallback"]
    source=[dict(paper_id=f"p{i}",text=bodies[i],license="fixture",resolution=resolutions[i])
            for i in range(3)]
    source_path=raw/name;pq.write_table(pa.Table.from_pylist(source),source_path)
    (scratch/name).write_bytes(source_path.read_bytes())
    index=tmp_path/"scope.parquet"
    plan=[dict(paper_id=f"p{i}",group_id=f"g{i}",split=split,
        text_sha256=hashlib.sha256(bodies[i].encode()).hexdigest(),basis="fixture",
        basis_status="explicit-license",reference="grant",jurisdiction="fixture",
        conditions="private",license="fixture",shard=name)
        for i,split in enumerate(("train","validation","test"))]
    pq.write_table(pa.Table.from_pylist(plan),index)
    tok=ByteBPE(capacity=300);tok_path=tmp_path/"tokenizer.json";tok.save(tok_path)
    entry=dict(file=name,upstream_bytes=source_path.stat().st_size,upstream_sha256=sha256(source_path))
    scope=dict(source="fixture",revision="a"*40,index_sha256=sha256(index))
    base=work/Path(name).stem;base.mkdir()
    base_records=[]
    for i,b in enumerate(bodies):
        base_records.append(dict(paper_id=f"p{i}",group_id=f"g{i}",version=None,
            source_sha256=hashlib.sha256(b.encode()).hexdigest(),license="fixture",source_repo="fixture",
            source_revision=scope["revision"],source_file=f"paper_text/{name}",research_basis="fixture",
            research_basis_status="explicit-license",rights_reference="grant",rights_jurisdiction="fixture",
            license_conditions="private",kind="paper",split=plan[i]["split"],start=0,end=0,
            quality="review_concatenated_files" if i==2 else "review_document_boundaries",
            body_bytes=0,characters=0,distinct_word_grams=0,bands=[]))
    pq.write_table(pa.Table.from_pylist(base_records,schema=SCHEMA),base/"records.parquet")
    (base/"tokens.bin").write_bytes(b"")
    receipt=dict(identity=[entry["upstream_sha256"],scope["index_sha256"],tok.fingerprint,"body-screen-v1"],
        files={f:sha256(base/f) for f in ("tokens.bin","records.parquet")})
    (base/"receipt.json").write_text(json.dumps(receipt))

    result=review_shard(entry,scope,index,tok_path,scratch,work)
    assert result["reviewed_candidates"]==3
    assert result["recovered_papers"]==2
    assert result["resulting_quality"]=={"screened":2,"review_concatenated_files":1}
    records=pq.read_table(work/"reviewed"/Path(name).stem/"records.parquet").to_pylist()
    assert sum(r["quality"]=="screened" for r in records)==2
    assert records[0]["start"]==0 and records[0]["end"]>0


def test_parallel_v2_review_matches_serial_receipts_and_partition_hashes(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import shutil
    import pyarrow as pa
    import pyarrow.parquet as pq
    from model_as_a_paper.tokenizer import ByteBPE
    from scripts.inventory_paper_text import sha256, write_json
    from scripts.review_research_partitions import review_all
    from scripts.tokenize_research_shards import tokenize

    raw=tmp_path/"raw";raw.mkdir()
    scratch=tmp_path/"scratch";scratch.mkdir()
    base=tmp_path/"base";base.mkdir()
    names=[f"train-{i:05d}-of-00002.parquet" for i in range(2)]
    rows=[];entries=[]
    for i,name in enumerate(names):
        body=(r"\begin{document}\section{Results} "
              +("A measured distribution changes with experimental conditions. "*30)
              +r"\end{document}")
        row=dict(paper_id=f"p{i}",text=body,license="fixture",resolution="fallback")
        pq.write_table(pa.Table.from_pylist([row]),raw/name)
        shutil.copyfile(raw/name,scratch/name)
        rows.append(dict(paper_id=f"p{i}",group_id=f"g{i}",split="train",
            text_sha256=hashlib.sha256(body.encode()).hexdigest(),basis="fixture",
            basis_status="explicit-license",reference="fixture",jurisdiction="fixture",
            conditions="private",license="fixture",shard=name))
        entries.append(dict(file=name,upstream_bytes=(raw/name).stat().st_size,
                            upstream_sha256=sha256(raw/name)))
    index=tmp_path/"index.parquet";pq.write_table(pa.Table.from_pylist(rows),index)
    tok=ByteBPE(capacity=300);tok_path=tmp_path/"tokenizer.json";tok.save(tok_path)
    scope=dict(source="fixture",revision="c"*40,index_file=index.name,
               index_sha256=sha256(index),candidate_papers=2)
    scope_path=tmp_path/"scope.json";write_json(scope_path,scope)
    receipts=[]
    for entry in entries:
        receipt=tokenize((entry,scope,index,tok_path,raw,base))
        part=base/Path(entry["file"]).stem
        receipt["identity"][-1]="body-screen-v1"
        write_json(part/"receipt.json",receipt)
        receipts.append(receipt)
    report=dict(revision=scope["revision"],scope_sha256=sha256(scope_path),
                index_sha256=scope["index_sha256"],tokenizer_sha256=tok.fingerprint,
                partitions=sorted(receipts,key=lambda r:r["shard"]))
    write_json(base/"partitions.json",report)

    serial=tmp_path/"serial";parallel=tmp_path/"parallel"
    serial.mkdir();parallel.mkdir()
    shutil.copyfile(base/"partitions.json",serial/"partitions.json")
    shutil.copyfile(base/"partitions.json",parallel/"partitions.json")
    for name in names:
        shutil.copytree(base/Path(name).stem,serial/Path(name).stem)
        shutil.copytree(base/Path(name).stem,parallel/Path(name).stem)
    inventory_path=tmp_path/"inventory.json"
    write_json(inventory_path,dict(revision=scope["revision"],shards=entries))
    one=review_all(inventory_path,scope_path,tok_path,scratch,serial,workers=1)
    two=review_all(inventory_path,scope_path,tok_path,scratch,parallel,workers=2)
    assert one==two
    for name in names:
        stem=Path(name).stem
        for filename in ("receipt.json","tokens.bin","records.parquet"):
            assert sha256(serial/"reviewed"/stem/filename)==sha256(parallel/"reviewed"/stem/filename)
    assert sha256(serial/"reviewed"/"index.json")==sha256(parallel/"reviewed"/"index.json")



def test_finalizer_quarantines_verified_near_copy_across_splits(tmp_path, monkeypatch):
    pa=pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    import pyarrow.parquet as pq
    from model_as_a_paper.data import Corpus
    from scripts.finalize_research_corpus import finalize
    from scripts.inventory_paper_text import sha256, write_json
    from scripts.tokenize_research_shards import tokenize
    from test_training import build
    parent=Corpus(build(tmp_path))
    raw,work=tmp_path/"inputs",tmp_path/"partitions"
    raw.mkdir();work.mkdir()
    name="train-00000-of-00001.parquet"
    def body(topic):
        return (r"\begin{document}\section{Analysis}"+"\n"
                +" ".join(f"{topic}{i} {topic}lemma {topic}sample {topic}bound" for i in range(400))
                +r"\end{document}")
    similar=body("orbit")
    recovered=(r"\documentclass{article}\begin{document}\section{Results}"+body("recovered")
               +r"\begin{verbatim}\begin{document} sample \end{verbatim}"+body("recovered_tail")
               +r"\end{document}\end{document}")
    bodies=[body("graph"), body("algebra"), body("spacetime"), similar,
            similar.replace("orbit37 ", "changed "), recovered]
    splits=["train","validation","test","train","test","train"]
    source=[dict(paper_id=str(i), text=t, resolution="single", license="fixture") for i,t in enumerate(bodies)]
    pq.write_table(pa.Table.from_pylist(source),raw/name)
    rows=[dict(paper_id=str(i),group_id=f"group:{i}",split=splits[i],shard=name,
               text_sha256=hashlib.sha256(t.encode()).hexdigest(),basis="fixture",basis_status="explicit-license",
               reference="fixture grant",jurisdiction="fixture",conditions="fixture conditions",license="fixture")
          for i,t in enumerate(bodies)]
    index=tmp_path/"index.parquet";pq.write_table(pa.Table.from_pylist(rows),index)
    entry=dict(file=name,upstream_bytes=(raw/name).stat().st_size,upstream_sha256=sha256(raw/name))
    scope=dict(source="fixture",revision="b"*40,index_sha256=sha256(index))
    receipt=tokenize((entry,scope,index,parent.path/"tokenizer.json",raw,work))
    base_part=work/Path(name).stem
    base_records=pq.read_table(base_part/"records.parquet").to_pylist()
    rescued=next(r for r in base_records if r["paper_id"]=="5")
    first_token=rescued["start"]
    rescued["quality"]="review_document_boundaries"
    rescued["start"]=rescued["end"]=0
    rescued["distinct_word_grams"]=0
    rescued["bands"]=[]
    pq.write_table(pa.Table.from_pylist(base_records,schema=pq.read_schema(base_part/"records.parquet")),
                   base_part/"records.parquet",compression="zstd")
    (base_part/"tokens.bin").write_bytes((base_part/"tokens.bin").read_bytes()[:first_token*2])
    receipt["identity"][-1]="body-screen-v1"
    receipt["quality"]["screened"]-=1
    receipt["quality"]["review_document_boundaries"]=1
    receipt["body_bytes"]["screened"]-=rescued["body_bytes"]
    receipt["body_bytes"]["review_document_boundaries"]=rescued["body_bytes"]
    # The v1 partition never stored tokens for a rejected document.
    receipt["target_tokens"]["train"] -= len(parent.tokenizer.encode(source[5]["text"])) + 1
    receipt["token_file_bytes"]=2*first_token
    receipt["files"]={f:sha256(base_part/f) for f in ("tokens.bin","records.parquet")}
    write_json(base_part/"receipt.json",receipt)
    base_report=dict(revision=scope["revision"],index_sha256=scope["index_sha256"],
               tokenizer_sha256=parent.tokenizer.fingerprint,scope_sha256="fixture",partitions=[receipt])
    write_json(work/"partitions.json",base_report)
    from scripts.review_research_partitions import review_shard
    supplement=review_shard(entry,scope,index,parent.path/"tokenizer.json",raw,work)
    write_json(work/"reviewed"/"index.json",dict(
        revision=scope["revision"],scope_sha256="fixture",index_sha256=scope["index_sha256"],
        tokenizer_sha256=parent.tokenizer.fingerprint,base_partitions_sha256=sha256(work/"partitions.json"),
        review_gate="body-screen-v2",base_gate="body-screen-v1",
        reviewed_candidates=supplement["reviewed_candidates"],recovered_papers=supplement["recovered_papers"],
        recovered_tokens=supplement["recovered_tokens"],resulting_quality=supplement["resulting_quality"],
        partitions=[supplement]))
    from scripts import finalize_research_corpus as finalizer
    def interrupt(path, data):
        if path.name == "research_audit.json":
            raise OSError("injected audit write failure")
        write_json(path, data)
    with monkeypatch.context() as m:
        m.setattr(finalizer, "write_json", interrupt)
        with pytest.raises(OSError, match="injected audit write failure"):
            finalize(work, parent.path, tmp_path/"full", 5000)
    assert not (tmp_path/"full").exists()
    report=finalize(work,parent.path,tmp_path/"full",5000)
    assert report["split_counts"]==dict(train=2,validation=1,test=1)
    assert report["near_duplicate_pair_matches"]==1
    assert report["quarantined"]=={"near_duplicate_across_splits":2}
    assert report["research_basis_counts"]=={"explicit-license":4}
    assert report["recovered_papers"]==1 and report["recovered_tokens"]>0
    assert Corpus(tmp_path/"full").manifest["test_only"]
