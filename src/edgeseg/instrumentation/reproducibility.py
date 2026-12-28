import hashlib
import os
import platform
import random
import subprocess
import sys
import numpy as np
import torch
from pathlib import Path

def seed_all(seed, deterministic):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(
        deterministic,
        warn_only=True,
        )

def manifest(root: Path, dataset_fingerprinting: bool = False):
    def command(*args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    hashes = fingerpring_dataset(dataset_path=root) if dataset_fingerprinting else None
    return {'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
            'cuda': torch.version.cuda, 'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'git_commit': command('git','rev-parse','HEAD'), 'git_status': command('git','status','--porcelain'),
            'dependencies': command(sys.executable,'-m','pip','freeze'), 'dataset_hashes': hashes,
            'world_size': os.environ.get('WORLD_SIZE','1')}
    
def fingerpring_dataset(dataset_path: Path):
    hashes = {}
    for path in sorted(dataset_path.rglob('*')):
        if path.is_file() and path.suffix in {'.png', '.csv'}:
            hashes[str(path.relative_to(dataset_path))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
    
