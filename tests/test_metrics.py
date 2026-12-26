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
