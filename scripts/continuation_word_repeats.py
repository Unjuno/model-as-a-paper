"""Summarize private MAP continuation reports without printing prompts or prose."""
import argparse
import json
from pathlib import Path
import re


def word_repeats(text):
    """Count repeated four-word spans and longest disjoint repeat within an output."""
    # Break on markup and punctuation so removing them cannot join unrelated spans.
    runs = [re.findall('[a-z]+', part) for part in
            re.split(r'\\[a-z]+|[^a-z\s]', text.lower())]
    grams = [tuple(run[i:i+4]) for run in runs for i in range(len(run)-3)]
    # A separator resets common suffix lengths. Cap at the distance between ends
    # so a periodic run cannot match itself through overlapping spans.
    words = [word for run in runs if run for word in (*run, None)]
    suffix = [0] * (len(words) + 1)
    longest = 0
    for i, word in enumerate(words):
        for j in range(i-1, -1, -1):
            suffix[j+1] = min(i-j, suffix[j]+1) if word and word == words[j] else 0
            longest = max(longest, suffix[j+1])
    return dict(windows=len(grams), repeats=len(grams)-len(set(grams)),
                longest_disjoint_words=longest)


def summarize(report):
    rows = []
    for sample in report['samples']:
        if not sample['utf8_valid'] or not sample['text'].strip():
            raise ValueError('Invalid or empty continuation')
        rows.append(dict(temperature=float(sample['temperature']), seed=int(sample['seed']),
                         **word_repeats(sample['text'])))
    return dict(tokens=int(report['tokens']), samples=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    for path in parser.parse_args().reports:
        print(json.dumps(summarize(json.loads(path.read_text(encoding='utf-8'))), allow_nan=False))
