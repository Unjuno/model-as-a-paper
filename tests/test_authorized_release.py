import json
from collections import Counter

import numpy as np
import pytest

from model_as_a_paper.data import Corpus, digest
from test_paper_blocks import make_corpus


def screened(tmp_path, *, alias=False):
    from scripts.colab_paper_data import REVISION
    from scripts.pack_paper_blocks import pack
    src, rows = make_corpus(tmp_path, test_only=False)
    for i, (row, _) in enumerate(rows):
        row.update(source_repo='secemp9/arxiv-complete', source_revision=REVISION,
                   source_file='paper_text/train-00000-of-00050.parquet',
                   license='https://creativecommons.org/licenses/by/4.0/',
                   license_conditions='attribution', research_basis='cc-by-4.0',
                   rights_jurisdiction='Japan')
        if alias and i == 3:
            row['group_id'] = rows[0][0]['group_id']
    rows[2][0].update(research_basis_status='statutory-exception-candidate',
                      research_basis='japan-copyright-act-30-4-candidate', license=None)
    dest = tmp_path / 'screened'
    manifest = pack(rows, Corpus(src).tokenizer, dest, 100, 'fixture')
    report = dict(revision=REVISION, corpus_sha256=digest(dest/'manifest.json'),
                  split_counts=manifest['split_counts'], review_gate='body-screen-v2',
                  research_basis_counts=Counter(r['research_basis_status'] for r, _ in rows))
    (dest/'research_audit.json').write_text(json.dumps(report))
    return dest, rows


def test_release_rejects_unreviewed_candidates_and_swapped_counts(tmp_path):
    from scripts.colab_paper_data import release_audit
    path, _ = screened(tmp_path)
    with pytest.raises(ValueError, match='candidate'):
        release_audit(path, False)
    audit = path/'research_audit.json'
    info = json.loads(audit.read_text())
    info['research_basis_counts'] = {'explicit-license': 1, 'statutory-exception-candidate': 3}
    audit.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='miscounts'):
        release_audit(path, False)


def test_derive_keeps_paper_tokens_and_splits_and_checks_identifiers(tmp_path):
    from scripts.authorized_release import derive
    from scripts.colab_paper_data import release_audit
    source, rows = screened(tmp_path)
    target = tmp_path/'selected'
    derive(source, target, expected_manifest=digest(source/'manifest.json'))
    data = Corpus(target)
    assert data.tokenizer.fingerprint == Corpus(source).tokenizer.fingerprint
    assert release_audit(target, False)['research_basis_counts'] == {'explicit-license': 3}
    assert data.manifest['split_counts'] == {'train': 1, 'validation': 1, 'test': 1}
    for r, (original, tokens) in zip(data.records, [rows[0], rows[1], rows[3]], strict=True):
        for key in ('paper_id','group_id','split','source_sha256','license'):
            assert r[key] == original[key]
        assert np.array_equal(data.blocks.read(r['start'], r['end']), tokens)
    assert len(Corpus(source).records) == 4
    with pytest.raises(ValueError, match='identity'):
        derive(source, tmp_path/'wrong', expected_manifest='f'*64)


def test_leaked_group_or_partial_copy_never_publishes_a_release(tmp_path):
    from scripts.authorized_release import derive
    from scripts.colab_paper_data import release_audit
    src, _ = screened(tmp_path, alias=True)
    with pytest.raises(ValueError, match='group'):
        derive(src, tmp_path/'unsafe', expected_manifest=digest(src/'manifest.json'))
    assert not (tmp_path/'unsafe').exists()
    sub = tmp_path/'clean'
    sub.mkdir()
    good, _ = screened(sub)
    derive(good, sub/'safe', expected_manifest=digest(good/'manifest.json'))
    next((sub/'safe'/'blocks').glob('*.bin')).unlink()
    with pytest.raises(ValueError, match='block'):
        release_audit(sub/'safe', False)


def test_partial_drive_transfer_and_wrong_release_role_are_rejected(tmp_path):
    from scripts.authorized_release import derive
    from scripts.colab_paper_data import ensure_full, ensure_pilot, release_audit
    src, _ = screened(tmp_path)
    target = tmp_path/'prepared-smoke-v1'
    derive(src, target, expected_manifest=digest(src/'manifest.json'), pilot=True)
    with pytest.raises(ValueError, match='audit does not describe'):
        release_audit(target, False)
    with pytest.raises(ValueError, match='provenance'):
        ensure_pilot(tmp_path/'work', tmp_path)  # The fixture has only one source shard.
    (tmp_path/'prepared-pretraining-v1').mkdir()
    with pytest.raises(ValueError, match='unfinished'):
        ensure_full(tmp_path/'work', tmp_path)
