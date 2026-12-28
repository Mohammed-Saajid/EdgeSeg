import pytest
import torch
from edgeseg.metrics import calculate_metrics, update_confusion

def test_known_confusion():
    result=calculate_metrics(torch.tensor([[8,2],[1,9]]))
    assert result['miou']==pytest.approx((8/11+9/12)/2)
    assert result['pixel_accuracy']==pytest.approx(.85)

def test_ignore_pixels():
    matrix=torch.zeros(2,2,dtype=torch.long)
    update_confusion(matrix,torch.tensor([[[[2.,0.]],[[0.,2.]]]]),torch.tensor([[[0,255]]]))
    assert matrix.tolist()==[[1,0],[0,0]]

def test_confusion_matrix_and_absent_class_policy():
    # Void (255) is ignored. Absent class 2 gets NaN IoU and is omitted by mIoU.
    matrix=torch.zeros(3,3,dtype=torch.long)
    logits=torch.tensor([[[[9.,0.,0.,9.]],[[0.,9.,0.,0.]],[[0.,0.,0.,0.]]]])
    targets=torch.tensor([[[0,1,255,0]]])
    update_confusion(matrix,logits,targets)
    assert matrix.tolist()==[[2,0,0],[0,1,0],[0,0,0]]
    result=calculate_metrics(matrix)
    assert result['per_class_iou'][:2] == [1.,1.]
    assert result['per_class_iou'][2] != result['per_class_iou'][2]
    assert result['miou'] == 1.
    assert result['pixel_accuracy'] == 1.

def test_distributed_confusion_sum_matches_global_counts():
    rank0=torch.tensor([[1,1],[0,2]])
    rank1=torch.tensor([[2,0],[1,1]])
    merged=rank0+rank1
    result=calculate_metrics(merged)
    assert result['pixel_accuracy'] == pytest.approx(6/8)
    assert result['per_class_iou'] == pytest.approx([3/5, 3/5])

def test_empty_confusion_returns_nan_metrics():
    result=calculate_metrics(torch.zeros(2,2,dtype=torch.long))
    assert result['miou'] != result['miou']
    assert result['pixel_accuracy'] != result['pixel_accuracy']
