import torch

def token_accuracy(logits, targets, ignore_index=-100):
    preds = logits.argmax(dim=-1)
    mask = (targets != ignore_index)
    correct = ((preds == targets) & mask).sum().float()
    total = mask.sum().float().clamp(min=1)
    return correct / total
