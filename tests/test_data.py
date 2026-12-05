import json
import numpy as np
import pytest
from model_as_a_paper.tokenizer import ByteBPE
from model_as_a_paper.data import prepare, Corpus, WindowDataset, StatefulStream


def test_partial_research_windows_resume_without_skipping_or_repeating_targets():
    import numpy as np
    class Windows:
        identity = "fixed-papers:train:4"
        def __len__(self):
            return 3
        def __getitem__(self, i):
            y = np.arange(i * 4, (i + 1) * 4)
            return y.copy(), y, np.ones(4, dtype=int)
    data = Windows()
    stream = StatefulStream(data, 17, preserve_targets=True)
    seen = []
    for step in range(6):
        _, y, _ = stream.next()
        labels = y[y != -100]
        seen.extend(labels[:2].tolist())
        if len(labels) > 2:
            stream.retain_tail(2)
        if step == 2:
            saved = stream.state_dict()
            stream = StatefulStream(data, 17, preserve_targets=True)
            stream.load_state_dict(saved)
    assert sorted(seen) == list(range(12))
    assert stream.pending is None and stream.cursor == 3


def rows(n=15):
    return [dict(paper_id=f'TEST-{i}', group_id=f'family-{i}', version='fixture',
                 license='TEST-ONLY', source_kind='test_fixture',
                 text=f'Paper {i}. Conditions and counterexamples. \\alpha + x = y. ' * 3)
            for i in range(n)]


def write_rows(tmp_path, items):
    p = tmp_path / 'input.jsonl'
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in items))
    return p


def test_bpe_utf8_math_roundtrip_and_saved_identity(tmp_path):
    text = '条件 x ≤ 3。\\frac{α}{β} = 2\n\t A  B <sep>🙂'
    tok = ByteBPE.train([text * 5], vocab_size=300, min_frequency=2)
    assert tok.decode(tok.encode(text)) == text
    assert tok.sep_id not in tok.encode('<sep>')
    tok.save(tmp_path / 'tok.json')
    other = ByteBPE.load(tmp_path / 'tok.json')
    assert other.fingerprint == tok.fingerprint
    assert other.encode(text) == tok.encode(text)


def test_bpe_reuses_pieces_across_documents_with_identical_token_ids():
    class CountingByteBPE(ByteBPE):
        def __init__(self):
            super().__init__([(97, 98), (260, 99)], capacity=300)
            self.piece_encodes = 0

        def _compute_piece(self, piece):
            self.piece_encodes += 1
            return super()._compute_piece(piece)

    tok = CountingByteBPE()
    assert tok.encode('abc abc') == [261, 32, 261]
    first_document_encodes = tok.piece_encodes
    assert first_document_encodes == 2
    assert tok.encode('abc') == [261]
    assert tok.piece_encodes == first_document_encodes


def test_bpe_repeated_regex_matches_skip_redundant_utf8_encoding(monkeypatch):
    from model_as_a_paper import tokenizer as tokenizer_module

    class TrackedText(str):
        encode_calls = 0

        def encode(self, *args, **kwargs):
            type(self).encode_calls += 1
            return super().encode(*args, **kwargs)

    class FixedMatches:
        def findall(self, _text):
            return [TrackedText('alpha'), TrackedText(' '),
                    TrackedText('alpha')]

    monkeypatch.setattr(tokenizer_module, '_PATTERN', FixedMatches())
    tok = ByteBPE()

    actual = tok.encode('ignored input')

    assert actual == [*b'alpha alpha']
    assert TrackedText.encode_calls == 2


def test_bpe_piece_cache_matches_uncached_reference_for_unicode_and_long_pieces():
    import random
    from model_as_a_paper.tokenizer import pieces

    tok = ByteBPE.train([
        ('Theorem 1: $\\alpha + \\beta = 3.14$.\n'
         'We prove \u00e9quality, 東京, and \u03c9 repeated. ' * 40),
        (' ' * 80) + ('\\mathcal{F}_{i,j} ∈ ℝ². ' * 30),
    ], vocab_size=320, min_frequency=2)

    def uncached(text):
        output = []
        for piece in pieces(text):
            word = tuple(piece)
            while len(word) > 1:
                selected = min(((tok.ranks[p], p) for p in zip(word, word[1:])
                                if p in tok.ranks), default=None)
                if selected is None:
                    break
                rank, pair = selected
                word = tok._merge(word, pair, 260 + rank)
            output.extend(word)
        return output

    texts = [
        'paper-text ' * 100,
        '\\frac{\\partial^2 E}{\\partial t^2} = \u03b1\u2013\u03b2\u2264 1.25\n',
        ('x' * 130) + ' ' + (' ' * 150) + '\\begin{align}a&=b\\end{align}',
        ''.join(random.Random(19).choices('abc XYZ_123{}\\λ日本', k=900)),
    ]
    for text in texts:
        expected = uncached(text)
        assert tok.encode(text) == expected
        # Cross-document reuse must preserve the same exact token IDs.
        assert tok.encode(text) == expected


def test_findall_piece_fast_path_matches_legacy_finditer_chunks_and_token_ids():
    import random
    from model_as_a_paper.tokenizer import _PATTERN, pieces

    texts = [
        'Theorem 1: $\\alpha + \\beta = 3.14$.\nWe prove équality, 東京, and ω repeated. ' * 40,
        (' ' * 80) + ('\\mathcal{F}_{i,j} ∈ ℝ². ' * 30),
        ('x' * 130) + ' ' + (' ' * 150) + '\\begin{align}a&=b\\end{align}',
        ''.join(random.Random(19).choices('abc XYZ_123{}\\λ日本', k=900)),
        'ends with a newline\n',
    ]

    def legacy_pieces(text):
        for match in _PATTERN.finditer(text):
            raw = match.group().encode('utf-8', errors='strict')
            for start in range(0, len(raw), 64):
                yield raw[start:start + 64]

    tok = ByteBPE.train(texts, vocab_size=320, min_frequency=2)
    for text in texts:
        assert list(pieces(text)) == list(legacy_pieces(text))
        expected = tok.encode(text)
        tok._piece_cache.clear()
        assert tok.encode(text) == expected


def test_heap_bpe_piece_encoding_matches_reference_merge_order():
    import random
    from model_as_a_paper.tokenizer import ByteBPE, pieces

    texts = [
        ('Theorem 17: $\\alpha + \\beta = 3.14$; 東京 Ω. ' * 30),
        ''.join(random.Random(731).choices('abcdef XYZ_123{}\\λ日本', k=2400)),
        ('x' * 64) + (' ' * 64) + ('\\begin{align}a&=b\\end{align}' * 20),
    ]
    tok = ByteBPE.train(texts, vocab_size=512, min_frequency=1)

    def reference(piece):
        word = tuple(piece)
        while len(word) > 1:
            choices = ((tok.ranks[pair], pair)
                       for pair in zip(word, word[1:]) if pair in tok.ranks)
            selected = min(choices, default=None)
            if selected is None:
                break
            rank, pair = selected
            word = tok._merge(word, pair, 260 + rank)
        return word

    checked = set()
    for text in texts:
        for piece in pieces(text):
            if piece not in checked:
                assert tok._compute_piece(piece) == reference(piece)
                checked.add(piece)
    assert len(checked) > 100


def test_bpe_merges_reduce_positions_and_deterministic():
    text = 'abcdefgh abcdefgh abcdefgh ' * 40
    a = ByteBPE.train([text], vocab_size=280)
    b = ByteBPE.train([text], vocab_size=280)
    assert len(a.encode(text)) < len(text.encode()) / 3
    assert a.fingerprint == b.fingerprint


def test_data_refuses_fixtures_by_default_and_unverified_corrections(tmp_path):
    p = write_rows(tmp_path, rows())
    with pytest.raises(ValueError): prepare(p, tmp_path/'a', vocab_size=300)
    r = rows(1)[0]; r.pop('text')
    r.update(kind='correction', prompt='question', answer='answer', verified=False)
    p = write_rows(tmp_path, [r])
    with pytest.raises(ValueError):
        prepare(p, tmp_path/'b', vocab_size=300, allow_test_data=True, min_chars=1)


def test_group_and_duplicate_split_isolation_and_next_token(tmp_path):
    data = rows()
    data.append(dict(data[0], paper_id='other', group_id='different'))
    data.append(dict(data[1], paper_id='TEST-1v2', group_id='changed', text=data[1]['text']+'revision'))
    p = write_rows(tmp_path, data)
    prepare(p, tmp_path/'corpus', vocab_size=300, allow_test_data=True, min_chars=1)
    c = Corpus(tmp_path/'corpus')
    seen = {}
    for r in c.records:
        for key in (r['group_id'], r['paper_id'].split('v')[0]):
            assert key not in seen or seen[key] == r['split']
            seen[key] = r['split']
    d = WindowDataset(c, 'train', 16)
    x, y, sizes = d[0]
    start, end = d.windows[0]
    assert np.array_equal(x[:end-start-1], c.tokens[start:end-1])
    assert np.array_equal(y[:end-start-1], c.tokens[start+1:end])
    assert (y[end-start-1:] == -100).all()
    assert sizes[y == -100].sum() == 0


def test_response_only_mask_and_no_empty_target_windows(tmp_path):
    data = rows(1)
    tok = ByteBPE.train([data[0]['text']], vocab_size=300)
    tok.save(tmp_path/'tok.json')
    r = data[0]; r.pop('text')
    r.update(kind='correction', prompt='Question: ' * 50, answer='Yes.', verified=True,
             evidence=[{'paper_id':'TEST-0', 'version':'fixture', 'span':'test only'}],
             verification='software fixture, not a scientific validation')
    p = write_rows(tmp_path, [r])
    prepare(p, tmp_path/'sft', tokenizer_path=tmp_path/'tok.json',
            allow_test_data=True, min_chars=1, split='train')
    c = Corpus(tmp_path/'sft'); d = WindowDataset(c, 'train', 4096)
    actual = []
    for i in range(len(d)):
        x, y, _ = d[i]
        assert (y != -100).any()
        actual.extend(y[y != -100].tolist())
    assert actual == tok.encode('Yes.') + [tok.eos_id]


def test_tokenizer_uses_only_train_records(tmp_path):
    data = rows()
    p = write_rows(tmp_path, data)
    prepare(p, tmp_path/'corpus', vocab_size=300, allow_test_data=True, min_chars=1)
    c = Corpus(tmp_path/'corpus')
    train_ids = set(c.manifest['tokenizer_training_paper_ids'])
    eval_ids = {r['paper_id'] for r in c.records if r['split'] != 'train'}
    assert train_ids.isdisjoint(eval_ids)
    assert train_ids


def test_stream_resume_exact_and_corruption_rejected(tmp_path):
    p = write_rows(tmp_path, rows())
    prepare(p, tmp_path/'corpus', vocab_size=300, allow_test_data=True, min_chars=1)
    c = Corpus(tmp_path/'corpus'); d = WindowDataset(c, 'train', 16)
    a = StatefulStream(d, seed=9)
    for _ in range(3): a.next()
    state = a.state_dict()
    expected = [a.next()[0] for _ in range(5)]
    b = StatefulStream(d, seed=100); b.load_state_dict(state)
    for x in expected: assert np.array_equal(x, b.next()[0])
    with (tmp_path/'corpus'/'tokens.bin').open('r+b') as f: f.write(b'\x00\x00')
    with pytest.raises(ValueError, match='hash'):
        Corpus(tmp_path/'corpus')


def test_preparation_never_overwrites_existing_data(tmp_path):
    p = write_rows(tmp_path, rows())
    out = tmp_path/'existing'; out.mkdir(); (out/'precious.txt').write_text('keep')
    with pytest.raises(FileExistsError):
        prepare(p, out, vocab_size=300, allow_test_data=True, min_chars=1)
    assert (out/'precious.txt').read_text() == 'keep'
