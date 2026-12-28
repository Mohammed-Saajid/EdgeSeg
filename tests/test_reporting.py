import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from edgeseg.reporting import generate_report


@dataclass
class Metric:
    key: str
    value: float
    step: int
    timestamp: int = 0


class FakeClient:
    def __init__(self, training=None, evaluation=None, histories=None, manifest=None):
        self.runs = {run.info.run_id: run for run in (training, evaluation) if run}
        self.histories = histories or {}
        self.manifest = manifest

    def get_run(self, run_id):
        if run_id not in self.runs:
            raise KeyError(run_id)
        return self.runs[run_id]

    def get_metric_history(self, run_id, key):
        return self.histories.get((run_id, key), [])

    def list_artifacts(self, run_id):
        return [type('Artifact', (), {'path': 'best.pt'})()]

    def search_runs(self, experiment_ids, filter_string):
        return [run for run in self.runs.values()
                if run.data.tags.get('parent_run_id') == filter_string.split("'")[1]]

    def download_artifacts(self, run_id, path, dst_path):
        if path != 'manifest.json' or self.manifest is None:
            raise FileNotFoundError(path)
        manifest_path = Path(dst_path) / path
        manifest_path.write_text(json.dumps(self.manifest))
        return str(manifest_path)


def _run(run_id, params=None, tags=None, metrics=None, start=1000, end=11000):
    info = type('Info', (), {'run_id': run_id, 'experiment_id': 'exp-1',
                             'start_time': start, 'end_time': end})()
    data = type('Data', (), {'params': params or {}, 'tags': tags or {},
                             'metrics': metrics or {}})()
    return type('Run', (), {'info': info, 'data': data})()


def test_report_selects_best_epoch_and_matching_validation_loss(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-E00', 'loss': 'ce',
                                   'data_root': '/data/camvid', 'git_commit_sha': 'abc123'},
                 metrics={'val/miou': 0.72, 'train/loss': 0.2, 'train/miou': 0.6,
                          'val/loss': 0.3, 'val/iou/road': 0.8})
    histories = {
        ('train-1', 'val/miou'): [Metric('val/miou', .5, 0), Metric('val/miou', .8, 1),
                                  Metric('val/miou', .7, 2)],
        ('train-1', 'val/loss'): [Metric('val/loss', .9, 0), Metric('val/loss', .4, 1),
                                  Metric('val/loss', .2, 2)],
        ('train-1', 'train/loss'): [Metric('train/loss', .5, 0), Metric('train/loss', .2, 2)],
        ('train-1', 'train/miou'): [Metric('train/miou', .3, 0), Metric('train/miou', .6, 2)],
        ('train-1', 'val/iou/road'): [Metric('val/iou/road', .7, 1)],
    }
    report_path = tmp_path / 'results.md'
    generate_report('train-1', report_path, client=FakeClient(train, histories=histories))
    report = report_path.read_text()
    assert 'Best validation mIoU | 0.800000' in report
    assert 'Best epoch (1-based) | 2' in report
    assert 'Validation loss at best epoch | 0.400000' in report
    assert 'Final training loss | 0.200000' in report
    assert 'Total training duration | 10.000 seconds' in report
    assert 'abc123' in report


def test_report_includes_only_linked_test_metrics_and_checkpoint_provenance(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-E01'}, metrics={})
    evaluation = _run('eval-1', params={'training_run_id': 'train-1',
                                       'checkpoint_path': '/runs/best.pt',
                                       'checkpoint_sha256': 'deadbeef'},
                      metrics={'test/miou': .4, 'test/pixel_accuracy': .8,
                               'test/loss': .6, 'test/iou/road': .5,
                               'test/iou/void': float('nan')})
    histories = {('eval-1', key): [Metric(key, value, 0)] for key, value in
                 evaluation.data.metrics.items()}
    path = tmp_path / 'results.md'
    generate_report('train-1', path, 'eval-1', FakeClient(train, evaluation, histories))
    report = path.read_text()
    assert 'Test mIoU | 0.400000' in report
    assert 'Pixel accuracy | 0.800000' in report
    assert 'Test loss | 0.600000' in report
    assert 'Checkpoint used: `/runs/best.pt`' in report
    assert 'Checkpoint SHA-256: `deadbeef`' in report
    assert 'IoU: void | Unavailable (NaN)' in report
    assert 'not treated as zero' in report


def test_missing_evaluation_and_missing_metrics_are_reported_as_unavailable(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-E00'}, metrics={})
    client = FakeClient(train)
    path = tmp_path / 'results.md'
    generate_report('train-1', path, 'missing-eval', client)
    report = path.read_text()
    assert 'Evaluation run `missing-eval` was not found.' in report
    assert 'Test metrics are unavailable' in report
    assert 'Final training loss | Unavailable' in report
    assert 'Best validation mIoU | Unavailable' in report


def test_unlinked_evaluation_is_rejected_and_report_generation_is_idempotent(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-E00'})
    evaluation = _run('eval-1', params={'training_run_id': 'other-run'},
                      metrics={'test/miou': .8})
    client = FakeClient(train, evaluation)
    path = tmp_path / 'results.md'
    generate_report('train-1', path, 'eval-1', client)
    first = path.read_bytes()
    generate_report('train-1', path, 'eval-1', client)
    assert path.read_bytes() == first
    assert 'is not linked to the requested training run' in first.decode()
    assert 'Test metrics are unavailable' in first.decode()


def test_nan_validation_metrics_are_ignored_and_missing_training_run_raises(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-E00'},
                 metrics={'val/miou': float('nan')})
    client = FakeClient(train, histories={('train-1', 'val/miou'):
                                         [Metric('val/miou', float('nan'), 0)]})
    path = tmp_path / 'results.md'
    generate_report('train-1', path, client=client)
    assert 'Best validation mIoU | Unavailable' in path.read_text()
    with pytest.raises(ValueError, match='Training run'):
        generate_report('absent', path, client=client)


def test_retrospective_report_reads_git_and_dataset_identity_from_manifest(tmp_path):
    train = _run('train-1', params={'experiment': 'edgeseg-e00-baseline',
                                   'data_root': '/data/camvid'})
    client = FakeClient(train, manifest={'git_commit': 'oldsha',
                                         'dataset_hashes': {'train/a.png': 'abc'}})
    path = tmp_path / 'results.md'
    generate_report('train-1', path, client=client)
    report = path.read_text()
    assert 'Git commit SHA | oldsha' in report
    assert 'Dataset fingerprint SHA-256 | ' in report
    assert 'oldsha' in report
