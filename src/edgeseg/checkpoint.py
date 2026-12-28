import os
import tempfile
import shutil
import random
import numpy as np
import torch
from .distributed import unwrap

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best, rng, config,
                    provenance=None):
    path = os.fspath(path)
    parent = os.path.dirname(path) or '.'
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{os.path.basename(path)}.', suffix='.tmp', dir=parent)
    os.close(fd)
    try:
        torch.save(dict(model=unwrap(model).state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                        best=best, rng=rng, config=config, provenance=provenance or {}), tmp)
        with open(tmp, 'rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def restore_checkpoint(path, model, optimizer, scheduler, scaler, rank=0):
    state = torch.load(path, map_location='cpu', weights_only=False)
    unwrap(model).load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    rng = state['rng'][rank]
    random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
    if rng['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng['cuda'])
    return state['epoch'] + 1, state['best']


def checkpoint_upload_due(epoch, total_epochs, interval):
    """Return whether a zero-based completed epoch should upload latest."""
    if total_epochs < 1 or interval < 1:
        raise ValueError('total_epochs and interval must be positive')
    if not 0 <= epoch < total_epochs:
        raise ValueError('epoch must be a completed epoch index')
    return (epoch + 1) % interval == 0 or epoch == total_epochs - 1


def copy_checkpoint_atomic(source, destination):
    destination = os.fspath(destination)
    parent = os.path.dirname(destination) or '.'
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{os.path.basename(destination)}.', suffix='.tmp', dir=parent)
    os.close(fd)
    try:
        shutil.copyfile(source, tmp)
        with open(tmp, 'rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp, destination)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
