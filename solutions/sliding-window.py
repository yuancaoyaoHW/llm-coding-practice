import torch
import math

def sliding_window_attention(Q, K, V, window_size):
    d_k = Q.size(-1)
    S = Q.size(-2)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    idx = torch.arange(S, device=Q.device)
    # mask True where |i - j| > window_size
    mask = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > window_size
    scores = scores.masked_fill(mask, float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    return attn @ V
