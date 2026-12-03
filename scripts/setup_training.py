"""One explicit, bounded path from paper JSONL to preflighted training corpus.

Default downloads only the 26 MB arxiv-complete sample, not all arXiv.
No cloud account operation, model training, GPU allocation, or charge occurs.
"""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from model_as_a_paper.data import prepare
from model_as_a_paper.readiness import preflight


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', help='existing paper-only JSONL; omit to fetch selected HF source')
    p.add_argument('--source', choices=['sample','paper-text'], default='sample')
    p.add_argument('--revision', default='main', help='Hugging Face commit or ref to resolve once')
    p.add_argument('--output', default='data/papers')
    p.add_argument('--config', default='configs/map44.json')
    p.add_argument('--max-papers', type=int, default=256)
    p.add_argument('--max-download-mib', type=int, default=64)
    p.add_argument('--max-shards', type=int, default=3)
    p.add_argument('--max-scan-mib', type=int, default=256)
    p.add_argument('--max-output-mib', type=int, default=192)
    p.add_argument('--category-prefix', action='append', default=[])
    p.add_argument('--min-chars', type=int, default=1000)
    p.add_argument('--vocab-size', type=int, default=16384)
    p.add_argument('--allow-test-data', action='store_true')
    a = p.parse_args(argv)
    output = Path(a.output)
    if output.exists(): p.error('output already exists; refusing overwrite')
    if min(a.max_papers, a.max_download_mib, a.max_shards, a.max_scan_mib, a.max_output_mib) <= 0:
        p.error('positive limits required')
    cfg = json.loads(Path(a.config).read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=output.name+'.setup-') as tmp:
        staged = Path(tmp) / 'corpus'
        src = Path(a.input) if a.input else Path(tmp) / 'source.jsonl'
        if a.input:
            if not src.is_file(): p.error('input JSONL not found')
        else:
            if a.source == 'sample':
                script = 'fetch_arxiv_sample.py'
                options = ['--max-download-mib', str(a.max_download_mib)]
            else:
                script = 'fetch_arxiv_papers.py'
                options = ['--max-shards', str(a.max_shards), '--max-scan-mib', str(a.max_scan_mib),
                           '--max-output-mib', str(a.max_output_mib), '--min-chars', str(a.min_chars)]
                for prefix in a.category_prefix:
                    options.extend(['--category-prefix', prefix])
            fetch_args = [sys.executable, str(Path(__file__).parent/script), '--output', str(src),
                          '--max-papers', str(a.max_papers), '--revision', a.revision, *options]
            with redirect_stdout(sys.stderr):
                subprocess.run(fetch_args, stdout=subprocess.DEVNULL, check=True)
        prepare(src, staged, vocab_size=a.vocab_size, min_chars=a.min_chars, allow_test_data=a.allow_test_data)
        result = preflight(cfg, staged, allow_test_data=a.allow_test_data)
        if not a.input:
            os.replace(src, staged / 'source.jsonl')
        os.rename(staged, output)
    result['source_jsonl'] = str(src if a.input else output / 'source.jsonl')
    result['source_mode'] = 'local-jsonl' if a.input else a.source
    result['prepared_corpus'] = str(output)
    result['actions_executed'] = 'CPU data preparation and local preflight only; no CUDA, Modal or GPU jobs'
    result['suggested_next_command'] = (
        f'python -m model_as_a_paper.cli bench --config {a.config} '
        f'--data {output} --steps 2 --device cuda'
    )
    result['warning'] = ('HF sample is for pipeline verification; it is not enough for '
                         'a scientifically capable model. License and provenance review is mandatory.')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
