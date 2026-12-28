import hashlib
import os
import platform
import random
import subprocess
import sys
from importlib import metadata
import numpy as np
import torch
from pathlib import Path

def seed_all(seed, deterministic='warn'):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    modes = {'strict': (True, False), 'warn': (True, True), 'off': (False, False)}
    if isinstance(deterministic, bool):  # compatibility for direct callers
        deterministic = 'warn' if deterministic else 'off'
    enabled, warn_only = modes[deterministic]
    torch.backends.cudnn.benchmark = not enabled
    torch.backends.cudnn.deterministic = enabled
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def seed_worker(_worker_id):
    """Seed Python and NumPy from the worker seed assigned by DataLoader."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def manifest(root: Path, dataset_fingerprinting: bool = False, determinism_mode='warn'):
    def command(*args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    hashes = fingerpring_dataset(dataset_path=root) if dataset_fingerprinting else None
    return {'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
            'cuda': torch.version.cuda, 'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'git_commit': command('git','rev-parse','HEAD'), 'git_status': command('git','status','--porcelain'),
            'dependencies': sorted(f'{d.metadata["Name"]}=={d.version}'
                                  for d in metadata.distributions()
                                  if d.metadata.get('Name')), 'dataset_hashes': hashes,
            'world_size': os.environ.get('WORLD_SIZE','1'),
            'determinism_mode': determinism_mode}
    
def fingerpring_dataset(dataset_path: Path):
    hashes = {}
    for path in sorted(dataset_path.rglob('*')):
        if path.is_file() and path.suffix in {'.png', '.csv'}:
            hashes[str(path.relative_to(dataset_path))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
    
