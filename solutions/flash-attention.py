import torch
import math

def flash_attention(Q, K, V, block_size=32):
    B, S, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(Q)
    m = torch.full((B, S, 1), float('-inf'))
    l = torch.zeros(B, S, 1)
    for j in range(0, S, block_size):
        Kj = K[:, j:j+block_size]
        Vj = V[:, j:j+block_size]
        Sij = (Q @ Kj.transpose(-2, -1)) * scale  # (B, S, bj)
        mij = Sij.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, mij)
        Pij = torch.exp(Sij - m_new)
        lij = Pij.sum(dim=-1, keepdim=True)
        alpha = torch.exp(m - m_new)
        l = alpha * l + lij
        out = alpha * out + Pij @ Vj
        m = m_new
    return out / l
