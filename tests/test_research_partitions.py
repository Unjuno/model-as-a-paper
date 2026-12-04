import hashlib
import json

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
    bodies=[body("graph"), body("algebra"), body("spacetime"), similar, similar.replace("orbit37 ", "changed ")]
    splits=["train","validation","test","train","test"]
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
    write_json(work/"partitions.json", dict(revision=scope["revision"],index_sha256=scope["index_sha256"],
               tokenizer_sha256=parent.tokenizer.fingerprint,scope_sha256="fixture",partitions=[receipt]))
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
    assert report["split_counts"]==dict(train=1,validation=1,test=1)
    assert report["near_duplicate_pair_matches"]==1
    assert report["quarantined"]=={"near_duplicate_across_splits":2}
    assert report["research_basis_counts"]=={"explicit-license":3}
    assert Corpus(tmp_path/"full").manifest["test_only"]
