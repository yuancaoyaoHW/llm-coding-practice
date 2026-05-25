import torch
import torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=1.0):
    d_pos = (anchor - positive).norm(p=2, dim=-1)
    d_neg = (anchor - negative).norm(p=2, dim=-1)
    return torch.clamp(d_pos - d_neg + margin, min=0).mean()
