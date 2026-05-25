import torch
import math

def prefix_tuning_forward(Q, K, V, prefix_k, prefix_v):
    # Q: (B, S, D), K/V: (B, S, D), prefix_k/v: (P, D)
    B = Q.size(0)
    P = prefix_k.size(0)
    pk = prefix_k.unsqueeze(0).expand(B, P, -1)
    pv = prefix_v.unsqueeze(0).expand(B, P, -1)
    K_full = torch.cat([pk, K], dim=1)
    V_full = torch.cat([pv, V], dim=1)
    d_k = Q.size(-1)
    scores = Q @ K_full.transpose(-2, -1) / math.sqrt(d_k)
    return torch.softmax(scores, dim=-1) @ V_full
