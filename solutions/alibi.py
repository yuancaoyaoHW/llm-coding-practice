import torch
import math

def alibi_attention(Q, K, V, num_heads):
    # Q/K/V: (B, S, D); reshape to multi-head
    B, S, D = Q.shape
    H = num_heads
    Dh = D // H
    q = Q.view(B, S, H, Dh).transpose(1, 2)
    k = K.view(B, S, H, Dh).transpose(1, 2)
    v = V.view(B, S, H, Dh).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
    # ALiBi 斜率：m_h = 2^(-8*h/H)
    slopes = torch.tensor([2 ** (-8 * (i + 1) / H) for i in range(H)], device=Q.device)
    pos = torch.arange(S, device=Q.device)
    rel = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().float()  # (S, S)
    bias = -slopes.view(1, H, 1, 1) * rel.view(1, 1, S, S)
    scores = scores + bias
    attn = torch.softmax(scores, dim=-1)
    out = attn @ v
    return out.transpose(1, 2).reshape(B, S, D)
