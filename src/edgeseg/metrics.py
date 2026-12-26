import torch

@torch.no_grad()
def update_confusion(matrix, logits, target):
    n = matrix.shape[0]
    pred = logits.argmax(1)
    valid = (target >= 0) & (target < n)
    ids = target[valid] * n + pred[valid]
    matrix.add_(torch.bincount(ids, minlength=n*n).reshape(n,n))

def calculate_metrics(matrix):
    m = matrix.double()
    tp = m.diag()
    union = m.sum(0) + m.sum(1) - tp
    iou = torch.where(union > 0, tp / union, float('nan'))
    return {'miou': iou.nanmean().item(), 'pixel_accuracy': (tp.sum()/m.sum()).item(),
            'per_class_iou': iou.cpu().tolist()}
