"""Compare held-out author continuations and model generations at the same paper prefixes."""
import argparse
from collections import defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from statistics import median

import torch

from model_as_a_paper.cli import load_model
from model_as_a_paper.data import Corpus
from model_as_a_paper.training import atomic_json, generate
from scripts.evaluate_paper_continuations import check_evaluation_corpus, repeated_fourgram_fraction, split_records


SECTIONS = {
    'abstract': re.compile(r'\\begin\{abstract\}'),
    'introduction': re.compile(r'\\section\*?\s*\{\s*introduction\s*\}', re.I),
    'methods': re.compile(r'\\section\*?\s*\{\s*(?:materials and methods|methods?|methodology)\s*\}', re.I),
    'discussion': re.compile(r'\\section\*?\s*\{\s*(?:discussion(?: and conclusions?)?|conclusions? and discussion)\s*\}', re.I),
}
END = re.compile(r'\\(?:end\{(?:abstract|document)\}|(?:sub)*section\*?\s*\{)')
WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
LENGTH = 192
SEED = 17


def passage(text, section, tokenizer):
    document = text.partition(r'\begin{document}')[2].partition(r'\end{document}')[0]
    for header in SECTIONS[section].finditer(document):
        # A commented-out heading does not start a passage.
        if '%' in document[document.rfind('\n', 0, header.start())+1:header.start()]:
            continue
        following = document[header.end():header.end()+8192]
        end = END.search(following)
        if end:
            following = following[:end.start()]
        words = list(WORD.finditer(following[:400]))
        if len(words) < 13:
            continue
        boundary = words[12].start()
        prompt = header.group() + following[:boundary]
        prefix = tokenizer.encode(prompt)
        combined = tokenizer.encode(header.group() + following)
        reference = combined[len(prefix):len(prefix)+LENGTH]
        if len(reference) == LENGTH and combined[:len(prefix)] == prefix:
            return prompt, reference


def select(corpus, per_section=3):
    rank = lambda r: hashlib.sha256(('map44m-passage-v1:'+r['source_sha256']).encode()).digest()
    rows = heapq.nsmallest(512, split_records(corpus, 'validation',
                                             ['paper_id', 'source_sha256', 'start', 'end']), key=rank)
    if not rows:
        raise ValueError('empty validation split')
    selected = []
    counts = defaultdict(int)
    for record in rows:
        if all(counts[s] == per_section for s in SECTIONS):
            break
        start, stop = record['start']+1, record['end']-1
        ids = corpus.blocks.read(start, stop) if corpus.blocks else corpus.tokens[start:stop]
        body = corpus.tokenizer.decode(ids.tolist())
        for section in SECTIONS:
            if counts[section] == per_section:
                continue
            example = passage(body, section, corpus.tokenizer)
            if example:
                prompt, reference = example
                selected.append((record['paper_id'], section, prompt, reference))
                counts[section] += 1
    return selected


def compare(path, corpus, passages, device, parent_corpus=None, *, seeds=None):
    model, tok, state = load_model(path, device)
    check_evaluation_corpus(state, tok, corpus, parent_corpus)
    identity = state['_sha256']
    del state
    results = []
    decoding = [(0.0, SEED)] + [(0.8, seed) for seed in (seeds or (SEED,))]
    for pid, section, prompt, reference in passages:
        if len(tok.encode(prompt))+1+LENGTH > model.cfg.max_seq_len:
            raise ValueError('model context is too small for the comparison protocol')
        for temperature, seed in decoding:
            torch.manual_seed(seed)
            output = generate(model, tok, prompt, LENGTH, temperature, question=False)
            ids = output['generated_ids']
            if ids and ids[-1] == tok.eos_id:
                ids = ids[:-1]
            # If EOS occurs early, compare to an equally long author continuation.
            row = dict(paper_id=pid, section=section, prompt=prompt, temperature=temperature,
                                generated_tokens=len(ids), finished_eos=output['finished_eos'],
                                reference_4gram=repeated_fourgram_fraction(reference[:len(ids)]),
                                generated_4gram=repeated_fourgram_fraction(ids), generated_text=output['text'])
            if seeds is not None:
                row['seed'] = seed if temperature else None
            results.append(row)
    return dict(checkpoint=identity, rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('earlier', 'later', 'corpus', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--earlier-training-corpus', type=Path)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seeds', type=int, nargs='+', help='sampling seeds for temperature 0.8 (default: 17)')
    a = p.parse_args()
    if a.seeds is not None and (len(set(a.seeds)) != len(a.seeds)
                               or any(not 0 <= seed < 2**64 for seed in a.seeds)):
        p.error('--seeds requires distinct integers from 0 through 2**64 - 1')
    torch.set_num_threads(a.threads)
    corpus = Corpus(a.corpus)
    passages = select(corpus)
    parent = Corpus(a.earlier_training_corpus) if a.earlier_training_corpus else None
    report = dict(protocol='map44m-passage-v1', corpus=corpus.fingerprint, device=a.device,
                  torch=str(torch.__version__), seed=SEED, max_tokens=LENGTH)
    if a.seeds is not None:
        report.update(protocol='map44m-passage-v2', seeds=a.seeds)
        del report['seed']
    for label, path, training in [('earlier', a.earlier, parent), ('later', a.later, None)]:
        report[label] = compare(path, corpus, passages, a.device, training, seeds=a.seeds)
        for temperature in (0.0, 0.8):
            rows = [r for r in report[label]['rows'] if r['temperature']==temperature]
            scored = [r for r in rows if r['generated_4gram'] is not None]
            print(json.dumps(dict(checkpoint=label, temperature=temperature, passages=len(rows),
                                 scored=len(scored), early_eos=sum(r['finished_eos'] for r in rows),
                                 reference_median=median(r['reference_4gram'] for r in scored) if scored else None,
                                 generated_median=median(r['generated_4gram'] for r in scored) if scored else None)),
                  flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output, report)


if __name__ == '__main__':
    main()
