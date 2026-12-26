import os
import torch
import torch.distributed as dist

def setup():
    world = int(os.environ.get('WORLD_SIZE', 1)) # number of processes participating in the distributed training.
    rank = int(os.environ.get('RANK', 0)) # Globally identifiable ID for processes if there are more than 1 process across all GPUs
    local = int(os.environ.get('LOCAL_RANK', 0)) # Similarly per device
    device = torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1: # Intializing the process group
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    return rank, world, device

def reduce_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor) # sums a tensor across all processes
    return tensor

def unwrap(model):
    return getattr(model, 'module', model)
