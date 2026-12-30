from pathlib import Path
import ast
import json
import os
import re
import subprocess
import tempfile
import pytest


def code_cells():
    path = Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb'
    return [''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells']
            if c['cell_type'] == 'code']


def test_colab_checkout_cell_can_be_rerun_from_repository_directory(tmp_path):
    source = code_cells()[1]
    commit = re.search(r"COMMIT = '([0-9a-f]{40})'", source).group(1)
    remote = tmp_path/'remote'
    subprocess.run(['git', 'init', '-q', '-b', 'feat/trainable-map44m', str(remote)], check=True)
    git = ['git', '-C', str(remote), '-c', 'user.name=test', '-c', 'user.email=test@localhost']
    subprocess.run([*git, 'commit', '-q', '--allow-empty', '-m', 'source'], check=True)
    desired = subprocess.check_output(['git', '-C', str(remote), 'rev-parse', 'HEAD'], text=True).strip()
    notebook = remote/'notebooks'/'train_colab.ipynb'
    notebook.parent.mkdir()
    notebook.write_text(json.dumps({'cells': [{}, {}, {'source': [f"COMMIT = '{desired}'\n"]}]}), encoding='utf-8')
    subprocess.run([*git, 'add', 'notebooks/train_colab.ipynb'], check=True)
    subprocess.run([*git, 'commit', '-q', '-m', 'publish notebook pin'], check=True)
    import pathlib
    namespace = dict(pathlib=pathlib, json=json, os=os, subprocess=subprocess, tempfile=tempfile, re=re)
    source = source.replace("'https://github.com/Unjuno/model-as-a-paper.git'", repr(str(remote)))
    source = source.replace("'/content'", repr(str(tmp_path))).replace(commit, desired)
    current = Path.cwd()
    try:
        exec(source, namespace)
        assert Path.cwd() == namespace['ROOT']
        exec(source, namespace)
        assert Path.cwd() == namespace['ROOT']
    finally:
        os.chdir(current)


def test_colab_dataset_audit_exposes_license_version_and_split_provenance():
    source = '\n'.join(code_cells())
    assert "record['kind'] == 'paper'" in source
    assert "licenses[record['license']]" in source and "record['research_basis']" in source
    assert "record['research_basis_status']" in source and "rights_basis_status" in source
    assert "record.get('version')" in source and 'version_unknown' in source
    assert "groups[record['group_id']].add(record['split'])" in source
    assert "record['source_file'].startswith('paper_text/')" in source
    assert source.index('ensure_pilot(WORK') < source.index('smoke(10)') < source.index('smoke(20)')
    assert source.index('smoke(20)') < source.index('ensure_full(WORK') < source.index('run_session(cfg, FULL')


def test_rollback_is_disabled_by_default_and_validates_each_run_separately():
    cells = code_cells()
    assert "ROLL_BACK_DAMAGED_TRAINING = False" in cells[3]
    assert "ROLL_BACK_DAMAGED_SMOKE = False" in cells[3]
    for i, name, corpus in ((6, 'SMOKE_DRIVE', 'pilot'), (9, 'DRIVE_RUN', 'data')):
        assert f"recover_previous({name}, WORK" in cells[i]
        assert f"expected_tokenizer={corpus}.tokenizer.fingerprint" in cells[i]
        assert f"'new': {corpus}.fingerprint" in cells[i]


def test_colab_pins_dataset_and_generates_privately():
    cells = code_cells()
    for cell in cells:
        ast.parse(cell)
    assert 'if not torch.cuda.is_available()' in cells[0]
    assert "'cee894837962fede5612cccf2a4c7cacf49b4c3a'" in cells[3] and 'DATA_REVISION == REVISION' in cells[3]
    assert 'PARENT = None' in cells[5]
    assert "INITIALIZATION = 'from-scratch'" in cells[5]
    assert 'json.dumps([cfg, pilot.fingerprint, INITIALIZATION, SAMPLER_PROTOCOL,' in cells[6]
    assert "'sampler': SAMPLER_PROTOCOL" in cells[-3]
    assert 'restore(BASE/' not in cells[5] and 'PARENT_SHA' not in cells[5]
    assert 'observe_checkpoint(RUN, DRIVE_RUN, corpus=data)' in cells[-2]
    assert 'training_milestones(current, limit, batch_tokens=UPDATE_TOKENS)' in cells[-2]
    assert 'observe_initial(DRIVE_RUN, WORK, cfg, data)' in cells[-2]
    assert 'microbatch=MAIN_MICROBATCH' in cells[-2]
    assert 'compile_model=MAIN_COMPILE_MODEL' in cells[-2]
    assert 'pin_milestone=True' in cells[-2]
    assert "initialization': 'from-scratch'" in cells[-3]
    assert 'limit = one_pass if MAX_TRAIN_TOKENS is None else int(MAX_TRAIN_TOKENS)' in cells[-3]
    assert 'warmup_tokens=warmup' in cells[-3] and 'cooldown_start=limit-cooldown' in cells[-3]
    assert "pointer_name='initial.json'" in cells[-1]
    assert 'automatic_validation_gate_passed' in cells[-1]
    assert 'section_repeat_medians' in cells[-1] and 'value >= 0.50' in cells[-1]
    assert "'--include-test'" in cells[-1] and "'test_used_for_selection': False" in cells[-1]
    assert 'generated_text' in cells[-1] and "saved['tokens'] < limit" in cells[-1]
    assert "'completion':" not in cells[-1]
    assert "verify_smoke(smoke_run" in cells[7]


def test_compile_is_enabled_only_for_measured_colab_gpu_precision_pairs():
    source = code_cells()[5]
    assert "device.name == 'NVIDIA L4'" in source
    assert "if 'T4' in device.name.upper():" in code_cells()[0]
    assert "Tesla T4" not in source
    assert "str(torch.__version__) == '2.14.1+cu130'" in source
    assert "PRECISION == 'bf16'" in source
    assert "PRECISION in ('bf16', 'fp16')" in source


@pytest.mark.parametrize("name,version,precision,expected", [
    ("NVIDIA A100-SXM4-40GB", "2.14.1+cu130", "bf16", (16, True)),
    ("NVIDIA A100-SXM4-40GB", "2.14.1+cu130", "fp16", (8, False)),
    ("NVIDIA A100-SXM4-40GB", "2.10.0+cu128", "bf16", (8, False)),
    ("NVIDIA L4", "2.14.1+cu130", "bf16", (8, True)),
    ("unknown", "2.14.1+cu130", "bf16", (8, False)),
])
def test_main_runtime_profile_keeps_smoke_cost_and_batch_fixed(name, version, precision, expected):
    from types import SimpleNamespace

    source = code_cells()[5]
    knobs = source[source.index('COMPILE_MODEL ='):source.index("cfg = json.loads")]
    ns = dict(device=SimpleNamespace(name=name, total_memory=40*2**30),
              torch=SimpleNamespace(__version__=version), PRECISION=precision,
              native_bf16=True, SEQ_LEN=1024, LONG_SEQ_LEN=2048)
    exec(knobs, ns)
    assert ns['MICROBATCH'] == 8 and ns['UPDATE_TOKENS'] == 32768
    assert (ns['MAIN_MICROBATCH'], ns['MAIN_COMPILE_MODEL']) == expected
    for context in (1024, 2048):
        assert ns['MAIN_ACCUMULATION'][context] * context * ns['MAIN_MICROBATCH'] == 32768
    if "A100" in name:
        assert ns['COMPILE_MODEL'] is False


def test_colab_keeps_map44_scientific_context_and_optimizer_batch():
    source = code_cells()[5]
    assert 'SEQ_LEN = 1024' in source
    assert 'LONG_SEQ_LEN = 2048' in source
    assert 'SWITCH_AFTER_TOKENS = 400_000_000' in source
    assert 'UPDATE_TOKENS = 32768' in source
    assert 'GRADIENT_ACCUMULATION = UPDATE_TOKENS//(SEQ_LEN*MICROBATCH)' in source
    assert 'long_seq_len=LONG_SEQ_LEN' in source
    assert 'switch_after_tokens=SWITCH_AFTER_TOKENS' in source
    assert 'long_seq_len=None' not in source


def test_persistent_corpora_are_namespaced_by_research_scope(tmp_path, monkeypatch):
    from scripts import colab_paper_data as data

    work, drive, previous = tmp_path/'work', tmp_path/'drive', tmp_path/'parent'
    work.mkdir(); drive.mkdir(); previous.mkdir()
    scope_dir = tmp_path/'scope'
    scope_dir.mkdir()
    scope = scope_dir/'research_scope.json'
    scope.write_text(json.dumps({'index_sha256': 'a'*64}), encoding='utf-8')
    inventory = tmp_path/'inventory.json'
    inventory.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(data, 'ensure_previous', lambda _work: previous)
    monkeypatch.setattr(data, 'prepare_index', lambda *_args: (inventory, scope))
    audit_fails = {'value': False}

    def audit(_path, _pilot):
        if audit_fails['value']:
            raise RuntimeError('injected corpus audit failure')
        return {}

    monkeypatch.setattr(data, 'release_audit', audit)

    pilot = drive/('qualification-corpus-'+'a'*12)
    full = drive/('training-corpus-'+'a'*12)
    pilot.mkdir(); (pilot/'manifest.json').write_text('{}', encoding='utf-8')
    full.mkdir(); (full/'manifest.json').write_text('{}', encoding='utf-8')
    (full/'research_audit.json').write_text('{}', encoding='utf-8')
    partitions = drive/('token-partitions-'+'a'*12)
    partitions.mkdir(); (partitions/'generated-token-partition.bin').write_bytes(b'generated intermediate')
    (drive/'qualification-corpus-v2').mkdir()
    (drive/'training-corpus').mkdir()

    assert data.ensure_pilot(work, drive) == pilot
    audit_fails['value'] = True
    with pytest.raises(RuntimeError, match='injected corpus audit failure'):
        data.ensure_full(work, drive)
    assert partitions.exists()
    audit_fails['value'] = False
    assert data.ensure_full(work, drive) == full
    # Finding a release on reconnect does not authorize disposal of another
    # invocation's partitions. Only a freshly completed, rehashed build does.
    assert (partitions/'generated-token-partition.bin').read_bytes() == b'generated intermediate'


def test_observation_points_resume_at_the_next_distinct_token_target():
    from scripts.colab_research_run import training_milestones
    assert list(training_milestones(0, 20_000_000)) == [10_000_000, 20_000_000]
    assert list(training_milestones(100_000_000, 1_000_000_000)) == [500_000_000, 1_000_000_000]
    assert list(training_milestones(500_000_000, 500_000_000)) == []
    aligned = list(training_milestones(0, 100_000_001, batch_tokens=32768))
    assert aligned == [306*32768, 1526*32768, 100_000_001]
    assert list(training_milestones(aligned[0], 100_000_001, batch_tokens=32768)) == aligned[1:]
    assert list(training_milestones(9_999_999, 10_000_001, batch_tokens=32768)) == [10_000_001]
    with pytest.raises(ValueError):
        list(training_milestones(0, 10_000_001, batch_tokens=0))


def test_verified_partition_cleanup_failure_keeps_the_corpus_usable(tmp_path, monkeypatch, capsys):
    from scripts import colab_paper_data as data

    partitions = tmp_path/'token-partitions'
    partitions.mkdir()
    marker = partitions/'generated-partition.bin'
    marker.write_bytes(b'generated intermediate')

    def fail_cleanup(_path):
        raise PermissionError('injected Drive cleanup failure')

    monkeypatch.setattr(data.shutil, 'rmtree', fail_cleanup)
    data._cleanup_verified_partitions(partitions)

    assert marker.is_file()
    assert 'Could not remove verified intermediate partitions' in capsys.readouterr().out


def test_parallel_shard_worker_commits_receipt_only_after_all_verified_files(tmp_path, monkeypatch):
    import types
    from scripts import prepare_full_research_shards as workers
    from scripts.inventory_paper_text import sha256, write_json

    scope = {'index_sha256': 'a' * 64}
    entry = {'file': 'train-00000-of-00001.parquet', 'upstream_sha256': 'b' * 64}
    tokenizer = tmp_path/'tokenizer.json'
    tokenizer.write_text('{}', encoding='utf-8')
    partitions, work = tmp_path/'drive', tmp_path/'work'
    partitions.mkdir(); work.mkdir()
    install_order = []
    install = workers.install_file

    def record_install(source, target, expected):
        install_order.append(target.name)
        install(source, target, expected)

    def census(_entry, revision, scratch, output):
        source = output/_entry['file']
        source.write_bytes(b'body stats')
        result = {'source_sha256': _entry['upstream_sha256'], 'revision': revision,
                  'row_stats_sha256': sha256(source)}
        write_json(source.with_suffix('.json'), result)
        return result

    def tokenize_job(job):
        _entry, _scope, _index, _tokenizer, _scratch, temp = job
        local = temp/Path(_entry['file']).stem
        local.mkdir()
        (local/'tokens.bin').write_bytes(b'tokens')
        (local/'records.parquet').write_bytes(b'records')
        receipt = {'shard': _entry['file'], 'identity': [_entry['upstream_sha256'], _scope['index_sha256'],
                    'c' * 64, 'body-screen-v2'], 'files': {name: sha256(local/name)
                    for name in ('tokens.bin', 'records.parquet')}}
        write_json(local/'receipt.json', receipt)
        return receipt

    monkeypatch.setattr(workers, 'Corpus', lambda _path: types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(fingerprint='c' * 64)))
    monkeypatch.setattr(workers, 'census_shard', census)
    monkeypatch.setattr(workers, 'tokenize', tokenize_job)
    monkeypatch.setattr(workers, 'install_file', record_install)

    receipt = workers.prepare_one((entry, 'revision-1', scope, tmp_path/'index.parquet', tokenizer,
                                   partitions, work))

    part = partitions/Path(entry['file']).stem
    assert receipt['shard'] == entry['file']
    assert all((part/name).is_file() for name in ('tokens.bin', 'records.parquet',
                                                   'body-stats.parquet', 'body-census.json', 'receipt.json'))
    assert install_order[-1] == 'receipt.json'


@pytest.mark.parametrize('fault', ['clean', 'short', 'replacement', 'missing', 'duplicate', 'mismatch', 'nan', 'blank'])
def test_validation_screen_requires_complete_scorable_passages(fault):
    from collections import defaultdict
    from statistics import median
    from textwrap import dedent
    import math

    rows = [dict(section=s, temperature=t, paper_id=str(i), generated_tokens=192,
                 generated_text='Valid continuation', generated_4gram=0.1)
            for s in ('abstract', 'introduction', 'methods', 'discussion')
            for t in (0.0, 0.8) for i in range(3)]
    if fault == 'short':
        rows[0].update(generated_tokens=2, generated_4gram=None)
    elif fault == 'replacement':
        rows[0]['generated_text'] += '\ufffd'
    elif fault == 'missing':
        rows.pop()
    elif fault == 'duplicate':
        rows[0] = rows[1].copy()
    elif fault == 'mismatch':
        rows[0]['paper_id'] = 'different'
    elif fault == 'nan':
        rows[0]['generated_4gram'] = float('nan')
    elif fault == 'blank':
        rows[0]['generated_text'] = ' '
    source = code_cells()[-1]
    screen = source[source.index('    rows = paired_report'):source.index("    print({'full_validation'")]
    env = dict(paired_report={'later': {'rows': rows}}, initial=dict(nll=2, bpb=2),
               candidate=dict(nll=1, bpb=1), defaultdict=defaultdict, median=median, math=math)
    exec(dedent(screen), env)
    assert env['validation_gate_passed'] is (fault == 'clean')


def test_main_checkpoint_position_is_pinned_across_milestones(tmp_path):
    audit, main = code_cells()[-3:-1]
    source = audit[audit.index('def checkpoint_position'):audit.index("print('再開位置")]
    ns = dict(STORE=tmp_path, RUN_NAME='run', json=json, ROLL_BACK_DAMAGED_TRAINING=False)
    exec(source, ns)
    assert ns['expected_checkpoint'] == (0, None)
    run = tmp_path/'run'
    run.mkdir()
    pointer = run/'committed.json'
    pointer.write_text(json.dumps(dict(tokens=32768, sha256='a'*64)))
    exec(source, ns)
    assert ns['expected_checkpoint'] == (32768, 'a'*64)
    pointer.write_text('{')
    with pytest.raises(json.JSONDecodeError):
        exec(source, ns)
    ns['ROLL_BACK_DAMAGED_TRAINING'] = True
    exec(source, ns)
    assert ns['expected_checkpoint'] is None
    assert "expected_checkpoint = (fixed['tokens'], fixed['sha256'])" in main
    assert 'expected_checkpoint=expected_checkpoint' in main
    assert "expected_checkpoint = (result['saved_tokens'], result['checkpoint_sha256'])" in main
