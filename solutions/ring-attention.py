import torch
import math

def ring_attention(Q, K, V, num_devices):
    B, S, D = Q.shape
    block = S // num_devices
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(Q)
    m = torch.full((B, S, 1), float('-inf'))
    l = torch.zeros(B, S, 1)
    for i in range(num_devices):
        Kj = K[:, i*block:(i+1)*block]
        Vj = V[:, i*block:(i+1)*block]
        Sij = (Q @ Kj.transpose(-2, -1)) * scale
        mij = Sij.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, mij)
        Pij = torch.exp(Sij - m_new)
        lij = Pij.sum(dim=-1, keepdim=True)
        alpha = torch.exp(m - m_new)
        l = alpha * l + lij
        out = alpha * out + Pij @ Vj
        m = m_new
    return out / l
