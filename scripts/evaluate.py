import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from edgeseg.config import load_config
from edgeseg.dataset import CamVidDataset
from edgeseg.evaluator import evaluate
from edgeseg.instrumentation.tracker import Tracker
from edgeseg.losses import build_loss
from edgeseg.model import build_model
from edgeseg.reporting import default_report_path, generate_report


def _git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ''


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _log_evaluation(tracker, metrics, matrix, class_names, config_path, split):
    namespace = 'test' if split == 'test' else 'validation'
    logged = {f'{namespace}/miou': metrics['miou'],
              f'{namespace}/pixel_accuracy': metrics['pixel_accuracy']}
    if 'loss' in metrics:
        logged[f'{namespace}/loss'] = metrics['loss']
    for name, value in zip(class_names, metrics['per_class_iou']):
        logged[f'{namespace}/iou/{name}'] = value
    tracker.metrics(logged, step=0)

    # Keep artifacts small and portable; the full matrix is also printed by the CLI.
    with tempfile.TemporaryDirectory() as temp_dir:
        matrix_path = Path(temp_dir) / 'test_confusion_matrix.json'
        matrix_path.write_text(json.dumps({
            'classes': class_names,
            'confusion_matrix': matrix.tolist(),
        }, indent=2))
        tracker.artifact(matrix_path, artifact_path='evaluation')
        tracker.artifact(config_path, artifact_path='evaluation')


def run_evaluation(config_path, checkpoint, split='val', use_mlflow=False,
                   training_run_id=None):
    cfg = load_config(config_path)
    config_values = cfg.model_dump(mode='json')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = CamVidDataset(cfg.data_root, split, cfg.height, cfg.width, cfg.ignore_class,
                            mask_color_tolerance=cfg.mask_color_tolerance)
    train = CamVidDataset(cfg.data_root, 'train', cfg.height, cfg.width, cfg.ignore_class,
                          mask_color_tolerance=cfg.mask_color_tolerance)
    cfg.encoder_weights = None
    model = build_model(cfg, len(dataset.names)).to(device)
    checkpoint_state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint_state['model'])
    training_run_id = (training_run_id or
                       (checkpoint_state.get('provenance') or {}).get('run_id'))
    metrics, matrix = evaluate(model, DataLoader(dataset, batch_size=cfg.batch_size,
                                                  num_workers=cfg.workers),
                               build_loss(cfg, train, device), device, len(dataset.names))
    print(json.dumps({'classes': dataset.names, 'metrics': metrics,
                      'confusion': matrix.tolist()}, indent=2))

    if use_mlflow:
        params = {**config_values, 'checkpoint_path': str(Path(checkpoint).resolve()),
                  'checkpoint_sha256': _sha256(checkpoint), 'dataset_split': split,
                  'training_run_id': training_run_id or '', 'git_commit_sha': _git_commit()}
        tracker = Tracker(cfg.experiment, params, training_run_id)
        evaluation_run_id = tracker.run.info.run_id
        try:
            _log_evaluation(tracker, metrics, matrix, dataset.names, config_path, split)
        finally:
            tracker.close()
        if split == 'test' and training_run_id:
            report_path = default_report_path(cfg.experiment)
            generate_report(training_run_id, report_path, evaluation_run_id)
            print(f'Report written to {report_path}')
    return metrics, matrix

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--mlflow', action='store_true', help='Log results to MLflow')
    p.add_argument('--training-run-id', help='Associate the evaluation with its training run')
    args=p.parse_args()
    run_evaluation(args.config, args.checkpoint, args.split, args.mlflow, args.training_run_id)

if __name__=='__main__':
    main()
