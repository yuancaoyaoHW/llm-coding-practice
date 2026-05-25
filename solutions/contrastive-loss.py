import torch
import torch.nn.functional as F

def contrastive_loss(features_a, features_b, temperature=0.07):
    logits = features_a @ features_b.T / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)
