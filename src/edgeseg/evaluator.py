import torch
from .metrics import update_confusion, calculate_metrics

@torch.inference_mode()
def evaluate(model, loader, criterion, device, n):
    model.eval()
    matrix = torch.zeros((n,n), dtype=torch.int64, device=device)
    loss_sum, count = 0., 0.
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        logits = model(x)
        if hasattr(criterion, 'epoch_stats'):
            batch_sum, batch_count = criterion.epoch_stats(logits, y)
            loss_sum += batch_sum.item()
            count += batch_count.item()
        else:
            loss_sum += criterion(logits,y).item()*x.size(0)
            count += x.size(0)
        update_confusion(matrix, logits,y)
    result = calculate_metrics(matrix)
    result['loss'] = loss_sum/count if count else float('nan')
    return result, matrix.cpu()
