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
    assert commit and commit.group(1) == '3e6bd6523224b135c156422dec83f04690a93df0'


def test_colab_dataset_audit_exposes_license_version_and_split_provenance():
    notebook = json.loads((Path(__file__).parents[1] / 'notebooks' / 'train_colab.ipynb').read_text(encoding='utf-8'))
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    source = ''.join(code_cells[4]['source'])

    assert "record['kind'] == 'paper'" in source
    assert 'license_counts' in source
    assert "record.get('version')" in source and 'version_warnings' in source
    assert 'paper_splits' in source and 'group_splits' in source
    assert 'additional_rows_same_paper_id' in source
