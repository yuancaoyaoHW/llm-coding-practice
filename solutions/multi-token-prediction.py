import torch
import torch.nn.functional as F

def multi_token_prediction_loss(hidden_states, heads, targets):
    # hidden: (B, S, D); heads: list of (D, V); targets: (B, S, N) where N=len(heads)
    losses = []
    for i, head in enumerate(heads):
        logits = hidden_states @ head  # (B, S, V)
        tgt = targets[..., i]  # (B, S)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        losses.append(loss)
    return torch.stack(losses).mean()
