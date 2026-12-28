import pytest
from pydantic import ValidationError
from edgeseg.config import Config, load_config
from pathlib import Path
import random
import numpy as np
import torch
from edgeseg.instrumentation.reproducibility import seed_all
from edgeseg.instrumentation.reproducibility import seed_worker

def test_invalid_batch_size():
    with pytest.raises(ValidationError):
        Config(data_root='data',batch_size=1)

def test_determinism_modes_and_legacy_values():
    assert Config(data_root='data').deterministic == 'warn'
    assert Config(data_root='data', deterministic=True).deterministic == 'warn'
    assert Config(data_root='data', deterministic=False).deterministic == 'off'
    assert Config(data_root='data', deterministic='warn').deterministic == 'warn'

def test_checkpoint_upload_interval_validation():
    assert Config(data_root='data', checkpoint_upload_interval=2).checkpoint_upload_interval == 2
    with pytest.raises(ValidationError):
        Config(data_root='data', checkpoint_upload_interval=0)
    assert Config(data_root='data').mask_color_tolerance == 64.0
    with pytest.raises(ValidationError):
        Config(data_root='data', mask_color_tolerance=-1)

def test_smoke_config_is_one_epoch_with_profiling_off():
    cfg=load_config(Path(__file__).parents[1]/'configs'/'smoke_test.yaml')
    assert cfg.epochs == 1
    assert cfg.profile is False
    assert cfg.mask_color_tolerance == 64.0

def test_seed_all_repeats_python_numpy_and_torch_streams():
    seed_all(123, 'warn')
    first=(random.random(), np.random.random(), torch.rand(1))
    seed_all(123, 'warn')
    second=(random.random(), np.random.random(), torch.rand(1))
    assert first[:2] == second[:2]
    torch.testing.assert_close(first[2], second[2])
    seed_all(123, 'off')

def test_worker_seed_initializes_python_and_numpy(monkeypatch):
    monkeypatch.setattr(torch, 'initial_seed', lambda: 12345)
    seed_worker(0)
    first=(random.random(),np.random.random())
    seed_worker(0)
    assert first == (random.random(),np.random.random())
    monkeypatch.setattr(torch, 'initial_seed', lambda: 54321)
    seed_worker(1)
    assert first != (random.random(),np.random.random())
