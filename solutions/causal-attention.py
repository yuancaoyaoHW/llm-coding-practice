import torch
import math

def causal_attention(Q, K, V):
    d_k = Q.size(-1)
    S = Q.size(-2)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=Q.device), diagonal=1)
    scores = scores.masked_fill(mask, float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    return attn @ V
