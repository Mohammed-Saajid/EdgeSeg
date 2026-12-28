import torch
import torch.nn.functional as F
from edgeseg.config import Config
from edgeseg.losses import build_loss


class ClassDataset:
    names = ['a', 'b']


def test_ce_epoch_stats_use_valid_pixel_denominator():
    criterion = build_loss(Config(data_root='unused', loss='ce'), ClassDataset(),
                           torch.device('cpu'))
    logits_a = torch.tensor([[[[2., 0.]], [[0., 1.]]]])
    targets_a = torch.tensor([[[0, 255]]])
    logits_b = torch.tensor([[[[0., 1., 0.]], [[1., 0., 2.]]]])
    targets_b = torch.tensor([[[1, 255, 1]]])
    numerator_a, denominator_a = criterion.epoch_stats(logits_a, targets_a)
    numerator_b, denominator_b = criterion.epoch_stats(logits_b, targets_b)
    expected = (F.cross_entropy(logits_a, targets_a, ignore_index=255, reduction='sum') +
                F.cross_entropy(logits_b, targets_b, ignore_index=255, reduction='sum')) / 3
    assert denominator_a.item() + denominator_b.item() == 3
    torch.testing.assert_close((numerator_a + numerator_b) /
                               (denominator_a + denominator_b), expected)
