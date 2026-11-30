import json
import pytest
import torch

from scripts.colab_checkpoint import lock, restore, snapshot, verify


def build_run(path, steps=3, tokens=30):
    path.mkdir()
    torch.save({'format':'map-checkpoint-v1', 'counters':{'steps':steps, 'tokens':tokens},
                'train_config':{'seq_len':16}, 'tokenizer_hash':'tok',
                'corpora':{'new':'corpus', 'replay':None}}, path/'step-000000003-deadbeef.pt')
    import hashlib
    name = 'step-000000003-deadbeef.pt'
    digest = hashlib.sha256((path/name).read_bytes()).hexdigest()
    (path/'latest.json').write_text(json.dumps({'file':name, 'sha256':digest}))


def test_drive_snapshot_restore_checks_hash_and_training_identity(tmp_path):
    local = tmp_path/'local'; build_run(local); drive = tmp_path/'drive'; restored = tmp_path/'restored'
    expected = snapshot(local, drive)
    pointer = json.loads((drive/'committed.json').read_text())
    assert verify(drive/pointer['directory']) == expected
    assert restore(drive, restored, expected_config={'seq_len':16}, expected_tokenizer='tok',
                   expected_corpora={'new':'corpus', 'replay':None}) == expected
    with pytest.raises(ValueError, match='config mismatch'):
        restore(drive, tmp_path/'wrong', expected_config={'seq_len':32})


def test_incomplete_drive_snapshot_is_never_adopted(tmp_path):
    drive = tmp_path/'drive'; committed = drive/'broken'; committed.mkdir(parents=True)
    (drive/'committed.json').write_text(json.dumps({'directory':'broken','sha256':'bad'}))
    (committed/'latest.json').write_text('{"file":"missing.pt","sha256":"bad"}')
    with pytest.raises(ValueError, match='invalid Drive snapshot pointer'):
        restore(drive, tmp_path/'restore')


def test_snapshot_lock_prevents_double_writer(tmp_path):
    local = tmp_path/'local'; build_run(local); drive = tmp_path/'drive'; drive.mkdir()
    (drive/'.colab-writer.lock').write_text('other session')
    with pytest.raises(RuntimeError, match='another Colab'):
        snapshot(local, drive)


def test_training_lock_covers_full_session(tmp_path):
    drive = tmp_path/'drive'
    lock(drive)
    with pytest.raises(RuntimeError, match='training lock'):
        lock(drive)
    lock(drive, release=True)
    assert lock(drive)['pid'] > 0


def test_interrupted_pointer_commit_preserves_previous_drive_checkpoint(tmp_path, monkeypatch):
    import scripts.colab_checkpoint as helper
    local = tmp_path/'local'; build_run(local); drive = tmp_path/'drive'
    first = snapshot(local, drive)
    pointer_before = (drive/'committed.json').read_bytes()
    original_replace = helper.os.replace
    def fail_pointer(source, destination):
        if str(destination).endswith('committed.json'):
            raise OSError('injected Drive pointer interruption')
        return original_replace(source, destination)
    monkeypatch.setattr(helper.os, 'replace', fail_pointer)
    with pytest.raises(OSError, match='pointer interruption'):
        snapshot(local, drive)
    assert (drive/'committed.json').read_bytes() == pointer_before
    monkeypatch.setattr(helper.os, 'replace', original_replace)
    assert restore(drive,tmp_path/'restored') == first
