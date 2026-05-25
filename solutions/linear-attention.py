import torch
import torch.nn.functional as F

def linear_attention(Q, K, V):
    phi_q = F.elu(Q) + 1
    phi_k = F.elu(K) + 1
    # kv: (B, D, D_v)
    kv = phi_k.transpose(-2, -1) @ V
    # k_sum: (B, D)
    k_sum = phi_k.sum(dim=-2)
    num = phi_q @ kv
    den = (phi_q * k_sum.unsqueeze(-2)).sum(dim=-1, keepdim=True) + 1e-6
    return num / den
