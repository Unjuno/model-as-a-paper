from pathlib import Path
import json
import re


def test_colab_checkout_cell_can_be_rerun_from_repository_directory():
    notebook = json.loads((Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb').read_text(encoding='utf-8'))
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    source = ''.join(code_cells[1]['source'])

    # The previous successful execution changes cwd to ROOT. A rerun must
    # leave that directory before deleting it, or git inherits a deleted cwd.
    assert source.index("os.chdir('/content')") < source.index('shutil.rmtree(ROOT)')
    assert "git(['git','fetch','--depth=1','origin',COMMIT])" in source
    commit = re.search(r"COMMIT = '([0-9a-f]{40})'", source)
    assert commit and commit.group(1) == 'f73c3b846e380b5d7cd840693b84590cb49777b2'


def test_colab_dataset_audit_exposes_license_version_and_split_provenance():
    notebook = json.loads((Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb').read_text(encoding='utf-8'))
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    source = ''.join(code_cells[4]['source'])

    assert "record['kind'] == 'paper'" in source
    assert 'license_counts' in source
    assert "record.get('version')" in source and 'version_warnings' in source
    assert 'paper_splits' in source and 'group_splits' in source
    assert 'additional_rows_same_paper_id' in source


def test_colab_pins_dataset_and_uses_a_paper_continuation():
    import ast
    notebook = json.loads((Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb').read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    for cell in cells:
        ast.parse(cell)
    assert "'--revision',DATA_REVISION" in cells[4]
    assert "'cee894837962fede5612cccf2a4c7cacf49b4c3a'" in cells[4]
    assert "'--continuation'" in cells[-1]
    assert cells[-2].index('lock(DRIVE_RUN)') < cells[-2].index('restore(DRIVE_RUN, RUN, **expected)')
