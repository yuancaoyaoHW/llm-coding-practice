import torch
import torch.nn.functional as F

def compute_perplexity(logits, targets):
    # logits: (..., V); targets: (...)
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return torch.exp(nll.mean())
