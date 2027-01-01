"""Drive snapshot, verification and single-writer helpers for Colab runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid


SIDECARS = ('config.json', 'tokenizer.json', 'metrics.jsonl', 'last_run.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _check_sidecars(path, expected, steps):
    required = {'config.json', 'tokenizer.json'}
    if steps:
        required.add('metrics.jsonl')
    if not isinstance(expected, dict) or set(expected).difference(SIDECARS):
        raise ValueError('invalid Drive snapshot file list')
    for name in SIDECARS:
        file = path/name
        if name not in expected:
            if name in required or file.exists():
                raise ValueError(f'Drive snapshot file list differs for {name}')
        elif not file.is_file() or sha256(file) != expected[name]:
            raise ValueError(f'Drive snapshot checksum mismatch for {name}')


def verify(run):
    run = Path(run)
    pointer = json.loads((run/'latest.json').read_text(encoding='utf-8'))
    filename = pointer['file']
    if Path(filename).name != filename or not filename.endswith('.pt'):
        raise ValueError('invalid checkpoint pointer')
    if sha256(run/filename) != pointer['sha256']:
        raise ValueError('checkpoint SHA-256 mismatch')
    import torch
    state = torch.load(run/filename, map_location='cpu', weights_only=True)
    if state.get('format') != 'map-checkpoint-v1':
        raise ValueError('unsupported checkpoint format')
    return {'file': filename, 'sha256': pointer['sha256'],
            'steps': state['counters']['steps'], 'tokens': state['counters']['tokens'],
            'train_config': state['train_config'], 'tokenizer_hash': state['tokenizer_hash'],
            'corpora': state['corpora']}


def snapshot(run, drive_run, *, owner=None):
    from model_as_a_paper.training import atomic_json
    run, drive_run = Path(run), Path(drive_run)
    metadata = verify(run)
    drive_run.mkdir(parents=True, exist_ok=True)
    check_writer(drive_run, owner)
    lock = drive_run/'.colab-writer.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError('another Colab session holds the checkpoint lock') from exc
    try:
        os.write(fd, json.dumps({'pid': os.getpid(), 'checkpoint': metadata['file']}).encode())
        os.close(fd); fd = None
        current = drive_run/'committed.json'
        previous = json.loads(current.read_text(encoding='utf-8')) if current.exists() else None
        previous_directory = previous['directory'] if previous is not None else None
        staging = Path(tempfile.mkdtemp(prefix='.snapshot-', dir=drive_run))
        try:
            sidecars = {name: sha256(run/name) for name in SIDECARS if (run/name).is_file()}
            for name in (metadata['file'], 'latest.json', *sidecars):
                shutil.copy2(run/name, staging/name)
            _check_sidecars(staging, sidecars, metadata['steps'])
            copied = verify(staging)
            if copied != metadata:
                raise ValueError('snapshot verification differs from local checkpoint')
            committed_name = f"snapshot-step-{metadata['steps']:09d}-{metadata['sha256'][:12]}-{uuid.uuid4().hex[:8]}"
            committed = drive_run/committed_name
            check_writer(drive_run, owner)
            os.replace(staging, committed)
            pointer_tmp = drive_run/'.committed.json.tmp'
            with pointer_tmp.open('w', encoding='utf-8') as f:
                f.write(json.dumps({'directory':committed_name, 'sha256':metadata['sha256'],
                                    'steps':metadata['steps'], 'tokens':metadata['tokens'],
                                    'sidecars':sidecars})+'\n')
                f.flush(); os.fsync(f.fileno())
            check_writer(drive_run, owner)
            if previous is not None and previous.get('sha256') != metadata['sha256']:
                atomic_json(drive_run/'previous-committed.json', previous)
                check_writer(drive_run, owner)
            os.replace(pointer_tmp, current)
            try:
                _prune_superseded_snapshots(drive_run, previous_directory=previous_directory)
            except OSError:
                # Persistence already committed; a cleanup failure is not a failed save.
                pass
            return metadata
        finally:
            if staging.exists(): shutil.rmtree(staging)
    finally:
        if fd is not None: os.close(fd)
        lock.unlink(missing_ok=True)


def pin_observation(drive_run, metadata, *, owner):
    """Retain an evaluated snapshot independently of the rolling recovery pair."""
    from model_as_a_paper.training import atomic_json
    drive_run = Path(drive_run)
    check_writer(drive_run, owner)
    pointer = json.loads((drive_run/'committed.json').read_text(encoding='utf-8'))
    if any(pointer.get(key) != metadata[key] for key in ('steps', 'tokens', 'sha256')):
        raise ValueError('observation and latest Drive commit differ')
    name = f"milestone-{metadata['tokens']}.json"
    path = drive_run/name
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != pointer:
            raise ValueError('refusing to overwrite a different observation')
    else:
        check_writer(drive_run, owner)
        atomic_json(path, pointer)
    return name


def _prune_superseded_snapshots(drive_run, *, previous_directory=None):
    """Keep initial, observed, current and immediately previous committed snapshots.

    This is deliberately called only after committed.json points at a fully
    copied and verified snapshot. A failed or interrupted upload therefore
    cannot delete the last usable checkpoint.
    """
    drive_run = Path(drive_run)
    pattern = re.compile(r"snapshot-step-(\d{9})-[0-9a-f]{12}-[0-9a-f]{8}")
    protected = set()
    if (isinstance(previous_directory, str) and pattern.fullmatch(previous_directory)
            and (drive_run/previous_directory).is_dir()):
        protected.add(previous_directory)
    for pointer_path in (drive_run/"committed.json", drive_run/"initial.json", drive_run/"previous-committed.json",
                         *drive_run.glob('milestone-*.json')):
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            name = pointer.get("directory")
        except FileNotFoundError:
            continue
        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            return  # A failed read must not authorize deleting a pinned generation.
        if (isinstance(name, str) and pattern.fullmatch(name)
                and (drive_run/name).is_dir()):
            protected.add(name)

    snapshots = []
    for path in drive_run.iterdir():
        match = pattern.fullmatch(path.name)
        if not match or not path.is_dir() or path.is_symlink():
            continue
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            continue
        snapshots.append((int(match.group(1)), modified, path))
    snapshots.sort(reverse=True)
    protected.update(path.name for _, _, path in snapshots[:2])
    for _, _, path in snapshots:
        if path.name in protected:
            continue
        try:
            shutil.rmtree(path)
        except OSError:
            # The committed and initial pointers remain valid if Drive refuses cleanup.
            continue


def _check_expected(metadata, pointer, expected_config, expected_tokenizer, expected_corpora):
    if metadata['sha256'] != pointer['sha256']:
        raise ValueError('Drive snapshot checkpoint SHA-256 mismatch')
    for key in ('steps', 'tokens'):
        if key in pointer and pointer[key] != metadata[key]:
            raise ValueError(f'Drive checkpoint {key} counter mismatch')
    if expected_config is not None and metadata['train_config'] != expected_config:
        raise ValueError('Drive checkpoint learning config mismatch')
    if expected_tokenizer is not None and metadata['tokenizer_hash'] != expected_tokenizer:
        raise ValueError('Drive checkpoint tokenizer mismatch')
    if expected_corpora is not None and metadata['corpora'] != expected_corpora:
        raise ValueError('Drive checkpoint corpus mismatch')


def _restore_chunked(source, destination, pointer, latest,
                     expected_config, expected_tokenizer, expected_corpora):
    filename = latest.get('file')
    parts = latest.get('parts')
    if (not isinstance(filename, str) or Path(filename).name != filename or
            not filename.endswith('.pt') or not isinstance(parts, list) or not parts):
        raise ValueError('invalid chunked checkpoint manifest')
    names=[]
    for part in parts:
        name=part.get('file') if isinstance(part, dict) else None
        if (not isinstance(name, str) or Path(name).name != name or name == filename or
                name in names or type(part.get('bytes')) is not int or part['bytes'] < 0 or
                not isinstance(part.get('sha256'), str) or len(part['sha256']) != 64):
            raise ValueError('invalid checkpoint chunk entry')
        names.append(name)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.restore-stage-', dir=destination.parent))
    try:
        for item in source.iterdir():
            if not item.is_file() or item.name in names or item.name == filename:
                continue
            temp=staging/(item.name+'.restore.tmp')
            shutil.copy2(item,temp)
            if sha256(temp) != sha256(item):
                raise ValueError(f'restore copy mismatch: {item.name}')
            os.replace(temp,staging/item.name)

        checkpoint_tmp=staging/(filename+'.restore.tmp')
        digest=hashlib.sha256(); total=0
        with checkpoint_tmp.open('wb') as output:
            for part in parts:
                chunk=source/part['file']
                chunk_digest=hashlib.sha256(); chunk_size=0
                with chunk.open('rb') as input_file:
                    for block in iter(lambda:input_file.read(1024*1024),b''):
                        output.write(block); digest.update(block); chunk_digest.update(block)
                        total+=len(block); chunk_size+=len(block)
                if chunk_size != part['bytes'] or chunk_digest.hexdigest() != part['sha256']:
                    raise ValueError(f'checkpoint chunk integrity mismatch: {part["file"]}')
            output.flush(); os.fsync(output.fileno())
        if ('bytes' in latest and latest['bytes'] != total) or digest.hexdigest() != latest.get('sha256'):
            raise ValueError('reassembled checkpoint chunk hash or size mismatch')
        os.replace(checkpoint_tmp,staging/filename)
        staged_metadata=verify(staging)
        _check_expected(staged_metadata,pointer,expected_config,expected_tokenizer,expected_corpora)
        if 'sidecars' in pointer:
            _check_sidecars(staging, pointer['sidecars'], staged_metadata['steps'])

        destination.mkdir(parents=True,exist_ok=True)
        # Publish the checkpoint and metadata first, then latest.json as the local commit marker.
        for item in staging.iterdir():
            if item.name == 'latest.json': continue
            os.replace(item,destination/item.name)
        os.replace(staging/'latest.json',destination/'latest.json')
        return verify(destination)
    finally:
        if staging.exists(): shutil.rmtree(staging)


def restore(drive_run, run, expected_config=None, expected_tokenizer=None, expected_corpora=None,
            *, pointer_name='committed.json'):
    drive_run = Path(drive_run)
    if (pointer_name not in ('committed.json', 'initial.json', 'previous-committed.json')
            and not re.fullmatch(r'milestone-[0-9]+\.json', pointer_name)):
        raise ValueError('unknown Drive checkpoint pointer')
    pointer = json.loads((drive_run/pointer_name).read_text(encoding='utf-8'))
    directory = pointer['directory']
    if Path(directory).name != directory or not directory.startswith('snapshot-step-'):
        raise ValueError('invalid Drive snapshot pointer')
    source, destination = drive_run/directory, Path(run)
    latest=json.loads((source/'latest.json').read_text(encoding='utf-8'))
    if not (source/latest.get('file','')).is_file() and latest.get('parts'):
        return _restore_chunked(source,destination,pointer,latest,
                                expected_config,expected_tokenizer,expected_corpora)
    metadata = verify(source)
    _check_expected(metadata,pointer,expected_config,expected_tokenizer,expected_corpora)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=destination.parent) as tmp:
        staged = Path(tmp)
        for item in source.iterdir():
            if item.is_file():
                shutil.copy2(item, staged/item.name)
                if sha256(staged/item.name) != sha256(item):
                    raise ValueError(f'restore copy mismatch: {item.name}')
        if verify(staged) != metadata:
            raise ValueError('restored checkpoint differs from the committed source')
        if 'sidecars' in pointer:
            _check_sidecars(staged, pointer['sidecars'], metadata['steps'])
        destination.mkdir(parents=True, exist_ok=True)
        for item in staged.iterdir():
            if item.name != 'latest.json':
                os.replace(item, destination/item.name)
        os.replace(staged/'latest.json', destination/'latest.json')
    return verify(destination)


def recover_previous(drive_run, work, *, expected_config, expected_tokenizer, expected_corpora):
    """Explicitly roll back a damaged latest commit. Never bypass an identity mismatch."""
    from model_as_a_paper.training import atomic_json

    drive_run, work = Path(drive_run), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    owner = lock(drive_run)
    try:
        current = drive_run/'committed.json'
        previous = drive_run/'previous-committed.json'
        if (drive_run/'.colab-writer.lock').exists():
            raise RuntimeError('another Colab session holds the checkpoint lock')
        broken = current.read_bytes() if current.is_file() else None
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            if broken is not None:
                try:
                    # Check the latest without desired settings. A good snapshot
                    # from a different experiment must never be rolled back.
                    restore(drive_run, Path(tmp)/'current')
                except (FileNotFoundError, ValueError, KeyError, TypeError):
                    pass
                else:
                    raise ValueError('latest Drive commit is still valid')
            old = previous.read_bytes()
            result = restore(drive_run, Path(tmp)/'previous', pointer_name=previous.name,
                             expected_config=expected_config, expected_tokenizer=expected_tokenizer,
                             expected_corpora=expected_corpora)
            if (old != previous.read_bytes() or
                    broken != (current.read_bytes() if current.is_file() else None)):
                raise RuntimeError('Drive pointer changed during recovery')
            if broken is not None:
                (drive_run/f'rejected-{uuid.uuid4().hex}.json').write_bytes(broken)
            check_writer(drive_run, owner)
            atomic_json(current, json.loads(old))
            return result
    finally:
        lock(drive_run, release=True, owner=owner)


def check_writer(drive_run, owner):
    """Fence a stale runtime that resumed after the operator recovered a lock."""
    path = Path(drive_run)/'.training-writer.lock'
    if owner is None:
        if path.exists():
            raise RuntimeError('another Colab session holds the training lock')
        return
    if (not path.is_file() or not owner.get('nonce')
            or json.loads(path.read_text(encoding='utf-8')) != owner):
        raise RuntimeError('Colab training lock ownership changed')


def lock(drive_run, *, release=False, owner=None):
    """Hold a Drive-level single-writer lock for the entire training invocation."""
    drive_run = Path(drive_run); drive_run.mkdir(parents=True, exist_ok=True)
    path = drive_run/'.training-writer.lock'
    if release:
        if owner is not None:
            check_writer(drive_run, owner)
        path.unlink(missing_ok=True)
        if owner is None:
            (drive_run/'.colab-writer.lock').unlink(missing_ok=True)
        return {'released': True}
    payload = {'pid':os.getpid(), 'created_unix':__import__('time').time(), 'nonce':uuid.uuid4().hex}
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError('Drive training lock exists; inspect active Colab sessions before resuming') from exc
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(payload, f); f.flush(); os.fsync(f.fileno())
    check_writer(drive_run, payload)
    return payload


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('verify', 'snapshot', 'restore', 'lock', 'unlock'):
        s = sub.add_parser(name)
        if name == 'verify': s.add_argument('--run', required=True)
        elif name == 'snapshot':
            s.add_argument('--run', required=True); s.add_argument('--drive-run', required=True)
        elif name in ('restore',):
            s.add_argument('--drive-run', required=True); s.add_argument('--run', required=True)
        else: s.add_argument('--drive-run', required=True)
    a = p.parse_args(argv)
    result = (verify(a.run) if a.command == 'verify' else snapshot(a.run, a.drive_run)
              if a.command == 'snapshot' else restore(a.drive_run, a.run)
              if a.command == 'restore' else lock(a.drive_run, release=a.command == 'unlock'))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__': main()
