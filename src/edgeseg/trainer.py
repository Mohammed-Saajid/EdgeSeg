import time
import torch
from .metrics import update_confusion, calculate_metrics
from .distributed import reduce_sum

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, n, amp, profiler=None):
    model.train()
    matrix = torch.zeros((n,n), dtype=torch.int64, device=device)
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for x,y in loader:
        with torch.profiler.record_function('transfer'): # Measuring transfer op
            x,y = x.to(device, non_blocking=True), y.to(device, non_blocking=True) # Moving X and y to device
        optimizer.zero_grad(set_to_none=True) # To prevent Nans
        
        with torch.profiler.record_function('forward'), torch.autocast(device.type, enabled=amp): # Measuring forward pass ops
            logits = model(x) # Forward pass
            loss = criterion(logits,y) # Loss calculation
            
        with torch.profiler.record_function('backward'): # Measuring backpropagation
            scaler.scale(loss).backward() # Scaling loss 
            
        with torch.profiler.record_function('optimizer'): # Measuring Optimization
            scaler.step(optimizer); scaler.update()
            
        update_confusion(matrix, logits.detach(), y)
        if hasattr(criterion, 'epoch_stats'):
            loss_sum, loss_weight = criterion.epoch_stats(logits.detach(), y)
        else:
            loss_sum, loss_weight = loss.detach() * x.size(0), loss.new_tensor(x.size(0))
        totals += torch.stack((loss_sum.double(), loss_weight.double(),
                               loss.new_tensor(x.size(0)).double()))
        if profiler:
            profiler.step()
    reduce_sum(matrix); reduce_sum(totals)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter()-start, dtype=torch.float64, device=device)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
                        dtype=torch.float64, device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
        torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
    elapsed = elapsed.item()
    result = calculate_metrics(matrix)
    result.update(loss=(totals[0]/totals[1]).item() if totals[1] else float('nan'),
                  images_per_second=totals[2].item()/elapsed,
                  epoch_seconds=elapsed, peak_vram_bytes=peak.item())
    return result
