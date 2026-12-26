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
        totals += torch.stack(
            (
                loss.detach().double()*x.size(0), # Accumulated batch-size-weighted loss
                loss.new_tensor(x.size(0)).double(), # Total number of images processed
                loss.new_tensor(1).double())) # Total number of batch iterations
        if profiler:
            profiler.step()
    reduce_sum(matrix); reduce_sum(totals)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    result = calculate_metrics(matrix)
    result.update(loss=(totals[0]/totals[1]).item(), images_per_second=totals[1].item()/elapsed,
                  epoch_seconds=elapsed, peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0)
    return result
