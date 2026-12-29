import pytest

from scripts.continuation_word_repeats import summarize, word_repeats


def test_disjoint_repeats_and_overlapping_windows():
    assert word_repeats('a a a a a a a') == dict(windows=4, repeats=3, longest_disjoint_words=3)
    assert word_repeats('One two three four. ONE two three four') == dict(
        windows=2, repeats=1, longest_disjoint_words=4)


@pytest.mark.parametrize('boundary', [r'\alpha ', '.', '1', '{'])
def test_no_join_across_boundaries(boundary):
    result = word_repeats('one two ' + boundary + 'three four')
    assert result['windows'] == result['longest_disjoint_words'] == 0


def test_private_aggregate():
    sample = dict(temperature=0.8, seed=17, utf8_valid=True, text='private prose', prompt='secret')
    report = dict(tokens=42, samples=[sample])
    assert summarize(report) == dict(tokens=42, samples=[dict(
        temperature=0.8, seed=17, windows=0, repeats=0, longest_disjoint_words=0)])
    sample['utf8_valid'] = False
    with pytest.raises(ValueError):
        summarize(report)


def test_command_after_brace_is_excluded():
    assert word_repeats(r'{\alpha one two three')['windows'] == 0
