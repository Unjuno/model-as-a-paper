from pathlib import Path
import ast
import json
import os
import re
import subprocess
import tempfile


def code_cells():
    path = Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb'
    return [''.join(c['source']) for c in json.loads(path.read_text(encoding='utf-8'))['cells']
            if c['cell_type'] == 'code']


def test_colab_checkout_cell_can_be_rerun_from_repository_directory(tmp_path):
    source = code_cells()[1]
    commit = re.search(r"COMMIT = '([0-9a-f]{40})'", source).group(1)
    remote = tmp_path/'remote'
    subprocess.run(['git', 'init', '-q', str(remote)], check=True)
    subprocess.run(['git', '-C', str(remote), '-c', 'user.name=test', '-c', 'user.email=test@localhost',
                    'commit', '-q', '--allow-empty', '-m', 'fixture'], check=True)
    desired = subprocess.check_output(['git', '-C', str(remote), 'rev-parse', 'HEAD'], text=True).strip()
    import pathlib
    namespace = dict(pathlib=pathlib, os=os, subprocess=subprocess, tempfile=tempfile)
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
    assert "record.get('version')" in source and 'version_unknown' in source
    assert "groups[record['group_id']].add(record['split'])" in source
    assert "record['source_file'].startswith('paper_text/')" in source
    assert source.index('ensure_pilot(WORK') < source.index('smoke(10)') < source.index('smoke(20)')
    assert source.index('smoke(20)') < source.index('ensure_full(WORK') < source.index('run_session(cfg, FULL')


def test_colab_pins_dataset_and_generates_privately():
    cells = code_cells()
    for cell in cells:
        ast.parse(cell)
    assert 'if not torch.cuda.is_available()' in cells[0]
    assert "'cee894837962fede5612cccf2a4c7cacf49b4c3a'" in cells[3] and 'DATA_REVISION == REVISION' in cells[3]
    assert 'restore(BASE/' in cells[5] and 'PARENT_SHA' in cells[5]
    assert 'sample_continuations' in cells[-1] and "dest = DRIVE_RUN/" in cells[-1]
    assert 'print(samples)' not in cells[-1]
