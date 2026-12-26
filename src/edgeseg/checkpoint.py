import os
import random
import numpy as np
import torch
from .distributed import unwrap

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best, rng, config):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(model=unwrap(model).state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                    best=best, rng=rng, config=config), tmp)
    os.replace(tmp, path)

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
