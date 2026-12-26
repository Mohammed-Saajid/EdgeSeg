import torch
import torch.nn.functional as F
from .dataset import IGNORE
from src.edgeseg.config import Config

def build_loss(cfg: Config, dataset: torch.utils.data.Dataset, device: torch.device):
    weights = None
    n = len(dataset.names) # Number of classes
    
    if cfg.loss == 'weighted_ce': # if loss is weighted cross entropy
        counts = torch.zeros(n, dtype=torch.float64) # Initializing a zero tensor with number of classes as the length
        for _, y in dataset:
            counts += torch.bincount(y[y != IGNORE], minlength=n) # Freq of each class in each mask
        weights = counts.clamp_min(1).rsqrt().float().to(device)  # Class weights calculation
        weights /= weights.mean() # Weights normalizing
    
    def loss(logits, target):
        valid = target != IGNORE # Getting the valid logits that is omitting the IGNORE or 255 val
        """
        Logits shape: (Batch Size, Num of Classes, Height, Weight)
        target: (Batch, height, Weight)
        weights: (Number of classes,)
        """
        
        if not valid.any():
            return logits.sum() * 0 # If all the values are invalid return a full zero tensor
        
        ce = F.cross_entropy(logits, target, weight=weights, ignore_index=IGNORE) # calculating Loss
        if cfg.loss != 'ce_dice':
            return ce
        
        # For Dice loss
        probs = logits.float().softmax(1) * valid[:,None]
        onehot = F.one_hot(target.masked_fill(~valid, 0), n).permute(0,3,1,2) * valid[:,None]
        dice = (2*(probs*onehot).sum((0,2,3))+1e-6)/(probs.sum((0,2,3))+onehot.sum((0,2,3))+1e-6)
        return ce + 1 - dice.mean()
    
    return loss
