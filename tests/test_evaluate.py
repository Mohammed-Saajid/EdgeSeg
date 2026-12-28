import json
import sys

import torch

from edgeseg.instrumentation import tracker as tracker_module
from edgeseg.instrumentation.tracker import Tracker
import scripts.evaluate as evaluate_script
from edgeseg.evaluator import evaluate


def test_mlflow_evaluation_metrics_artifacts_and_run_association(tmp_path, monkeypatch):
    calls = {'params': [], 'metrics': [], 'artifacts': [], 'runs': [], 'experiments': []}
    mlflow = tracker_module.mlflow
    monkeypatch.setattr(mlflow, 'set_experiment', lambda name: calls['experiments'].append(name))
    monkeypatch.setattr(mlflow, 'start_run', lambda tags=None: calls['runs'].append(tags) or object())
    monkeypatch.setattr(mlflow, 'log_params', lambda params: calls['params'].append(params))
    monkeypatch.setattr(mlflow, 'log_metrics',
                        lambda metrics, step: calls['metrics'].append((metrics, step)))
    monkeypatch.setattr(mlflow, 'log_artifact',
                        lambda path, artifact_path=None: calls['artifacts'].append(
                            (path, artifact_path, open(path).read())))
    monkeypatch.setattr(mlflow, 'end_run', lambda status: None)

    config_path = tmp_path / 'config.yaml'
    config_path.write_text('data_root: /tmp/data\n')
    checkpoint = tmp_path / 'model.pt'
    checkpoint.write_bytes(b'weights')
    matrix = torch.tensor([[4, 1], [2, 3]])
    metrics = {'miou': 0.7, 'pixel_accuracy': 0.8, 'loss': 0.4,
               'per_class_iou': [0.6, 0.8]}
    tracker = Tracker('my-experiment', {'checkpoint_path': str(checkpoint),
                                        'training_run_id': 'train-123'}, 'train-123')
    evaluate_script._log_evaluation(tracker, metrics, matrix, ['road', 'tree'],
                                    config_path, 'test')
    tracker.close()

    assert calls['experiments'] == ['my-experiment']
    assert calls['runs'] == [{'parent_run_id': 'train-123'}]
    assert calls['params'] == [{'checkpoint_path': str(checkpoint),
                                'training_run_id': 'train-123'}]
    assert calls['metrics'] == [({'test/miou': 0.7, 'test/pixel_accuracy': 0.8,
                                  'test/loss': 0.4, 'test/iou/road': 0.6,
                                  'test/iou/tree': 0.8}, 0)]
    assert [artifact[1] for artifact in calls['artifacts']] == ['evaluation', 'evaluation']
    matrix_artifact = json.loads(calls['artifacts'][0][2])
    assert matrix_artifact['classes'] == ['road', 'tree']
    assert matrix_artifact['confusion_matrix'] == matrix.tolist()
    assert calls['artifacts'][1][2] == config_path.read_text()


def test_evaluation_cli_keeps_old_arguments_and_requires_test_opt_in():
    parser_args = []
    monkeypatch = __import__('pytest').MonkeyPatch()
    monkeypatch.setattr(evaluate_script, 'run_evaluation',
                        lambda *args: parser_args.append(args))
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--config', 'c.yaml',
                                      '--checkpoint', 'm.pt'])
    evaluate_script.main()
    assert parser_args == [('c.yaml', 'm.pt', 'val', False, None)]
    monkeypatch.undo()


def test_evaluator_does_not_change_weights_or_optimizer_state():
    model = torch.nn.Conv2d(1, 2, kernel_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.ones(1, 1, 2, 2)).sum().backward()
    optimizer.step()
    weights = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer_state = optimizer.state_dict()
    batch = (torch.ones(1, 1, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long))
    evaluate(model, [batch], torch.nn.CrossEntropyLoss(), torch.device('cpu'), 2)
    assert all(torch.equal(weights[key], value) for key, value in model.state_dict().items())
    current_optimizer_state = optimizer.state_dict()
    assert current_optimizer_state['param_groups'] == optimizer_state['param_groups']
    for key, values in optimizer_state['state'].items():
        assert all(torch.equal(values[name], current_optimizer_state['state'][key][name])
                   for name in values)
