"""CPU checks of instrumentation and rejection paths. No GPU timings asserted."""
import json
from types import SimpleNamespace

import pytest
import torch

from model_as_a_paper.data import Corpus
from model_as_a_paper.model import ModelConfig
from model_as_a_paper.training import TrainConfig, Trainer, train
from scripts import benchmark_colab as benchmark
from test_paper_blocks import make_corpus
from test_training import config


def test_benchmark_rejects_unrequested_devices_and_unbounded_updates(monkeypatch, tmp_path):
    out = tmp_path/'report.json'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        benchmark.calibrate({}, tmp_path, output=out)
    with pytest.raises(RuntimeError, match='CUDA'):
        benchmark.compare_smoke({}, tmp_path, tmp_path, microbatch=8)
    for option in [dict(steps=0), dict(steps=101), dict(microbatches=(0,)), dict(warmup=-1)]:
        with pytest.raises(ValueError, match='invalid calibration'):
            benchmark.calibrate({}, tmp_path, output=out, **option)
    assert not out.exists()


def test_measure_and_compare_report_only_aggregate_metrics(tmp_path, monkeypatch):
    path, _ = make_corpus(tmp_path, test_only=False)
    cfg = config()
    cfg['training'].update(seq_len=16, long_seq_len=32, batch_tokens=7, switch_after_tokens=50)
    train_cfg = TrainConfig(**cfg['training'])
    device = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: 'test fixture',
                             synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                             max_memory_allocated=lambda: 128)
    monkeypatch.setattr(benchmark, 'torch', SimpleNamespace(cuda=device, equal=torch.equal,
                                                           version=SimpleNamespace(cuda='fixture')))
    worker = Trainer(Corpus(path), ModelConfig(**cfg['model']), train_cfg, 'cpu')
    result = benchmark._measure(worker, 16, 2, 3, 1)
    assert result['measured_steps'] == 3 and worker.counters['tokens'] == 4 * 7
    assert set(result) == {'context', 'microbatch', 'compiled', 'measured_steps', 'warmup_steps',
                           'median_update_tps', 'wall_tps', 'including_warmup_tps', 'first_seconds',
                           'peak_allocated_mib', 'final_loss'}
    run = tmp_path/'run'
    train(cfg, path, run, steps=10, token_limit=70, seconds=60, device='cpu')
    train(cfg, path, run, steps=10, token_limit=140, seconds=60, device='cpu', resume=True)

    def cpu_trainer(data, model, settings, device, compile_model):
        return Trainer(data, model, settings, 'cpu', compile_model=compile_model)

    monkeypatch.setattr(benchmark, 'Trainer', cpu_trainer)
    monkeypatch.setattr(benchmark, 'release_audit', lambda p, pilot: None)
    report = benchmark.compare_smoke(cfg, path, run, microbatch=2)
    assert report['counters_and_sampler_equal'] and report['max_abs_weight_diff'] == 0
    assert set(report['max_abs_differences'].values()) == {0}
    with pytest.raises(ValueError, match='matching'):
        benchmark.compare_smoke(cfg, path, run, microbatch=4)
    log = run/'metrics.jsonl'
    rows = [json.loads(row) for row in log.read_text().splitlines()]
    rows[10]['tokens'] -= 1
    log.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='counters'):
        benchmark.compare_smoke(cfg, path, run, microbatch=2)
