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


def test_initial_drive_reference_survives_later_commits(tmp_path):
    from shutil import copyfile
    initial, later, drive = (tmp_path/n for n in ('initial', 'later', 'drive'))
    build_run(initial, steps=0, tokens=0)
    build_run(later, steps=10, tokens=100)
    first = snapshot(initial, drive)
    copyfile(drive/'committed.json', drive/'initial.json')
    final = snapshot(later, drive)
    assert restore(drive, tmp_path/'baseline', pointer_name='initial.json') == first
    assert restore(drive, tmp_path/'current') == final
    with pytest.raises(ValueError, match='unknown'):
        restore(drive, tmp_path/'unknown', pointer_name='../other.json')


def test_failed_full_restore_keeps_preexisting_run_and_its_metadata(tmp_path, monkeypatch):
    import shutil
    from scripts import colab_checkpoint
    old, new, drive = (tmp_path/x for x in ('old','new','drive'))
    build_run(old)
    build_run(new, steps=7, tokens=70)
    (old/'metrics.jsonl').write_text('old log')
    (new/'metrics.jsonl').write_text('new log')
    snapshot(new, drive)
    expected = verify(old)
    copy = shutil.copy2
    def fail_on_model(src, dst):
        if src.suffix == '.pt':
            raise OSError('injected restore disconnect')
        return copy(src, dst)
    original_iter = type(old).iterdir
    def ordered(path):
        return iter(sorted(original_iter(path), key=lambda f: f.suffix == '.pt'))
    monkeypatch.setattr(type(old), 'iterdir', ordered)
    monkeypatch.setattr(colab_checkpoint.shutil, 'copy2', fail_on_model)
    with pytest.raises(OSError, match='disconnect'):
        restore(drive, old)
    assert verify(old) == expected
    assert (old/'metrics.jsonl').read_text() == 'old log'


def test_chunked_drive_checkpoint_restores_with_verified_parts(tmp_path):
    local = tmp_path/'local'; build_run(local); drive = tmp_path/'drive'
    expected = snapshot(local, drive)
    pointer = json.loads((drive/'committed.json').read_text())
    source = drive/pointer['directory']
    latest = json.loads((source/'latest.json').read_text())
    checkpoint = source/latest['file']
    content = checkpoint.read_bytes()
    import hashlib
    parts=[]
    for i, block in enumerate((content[:len(content)//2],content[len(content)//2:])):
        name=f'checkpoint.part{i:02d}'; path=source/name; path.write_bytes(block)
        parts.append({'file':name,'bytes':len(block),'sha256':hashlib.sha256(block).hexdigest()})
    checkpoint.unlink()
    latest.update(bytes=len(content),parts=parts)
    (source/'latest.json').write_text(json.dumps(latest))

    restored = tmp_path/'restored'
    actual = restore(drive,restored,expected_config={'seq_len':16},expected_tokenizer='tok',
                     expected_corpora={'new':'corpus','replay':None})
    assert actual == expected
    assert verify(restored) == expected
    assert (restored/latest['file']).read_bytes() == content


def test_incomplete_chunked_drive_checkpoint_is_not_adopted(tmp_path):
    local = tmp_path/'local'; build_run(local); drive = tmp_path/'drive'
    snapshot(local,drive)
    pointer=json.loads((drive/'committed.json').read_text())
    source=drive/pointer['directory']; latest=json.loads((source/'latest.json').read_text())
    content=(source/latest['file']).read_bytes(); import hashlib
    name='checkpoint.part00'; (source/name).write_bytes(content[:len(content)//2])
    latest.update(bytes=len(content),parts=[{'file':name,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}])
    (source/latest['file']).unlink(); (source/'latest.json').write_text(json.dumps(latest))

    restored=tmp_path/'restored'
    with pytest.raises(ValueError,match='chunk'):
        restore(drive,restored)
    assert not (restored/latest['file']).exists()
    assert not (restored/'latest.json').exists()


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
