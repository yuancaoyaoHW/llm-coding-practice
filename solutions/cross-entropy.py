import torch
import torch.nn.functional as F

def cross_entropy_loss(logits, targets):
    log_probs = F.log_softmax(logits, dim=-1)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
