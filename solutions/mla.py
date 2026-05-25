import torch
import math

def mla_attention(X, W_dkv, W_uk, W_uv, W_q, num_heads):
    # 与 reference 实现完全一致的算子顺序（防止 fp32 浮点漂移）
    c_kv = X @ W_dkv
    K = c_kv @ W_uk
    V = c_kv @ W_uv
    Q = X @ W_q
    B, S, D_total = K.shape
    Dh = D_total // num_heads
    Qh = Q.view(B, S, num_heads, Dh).transpose(1, 2)
    Kh = K.view(B, S, num_heads, Dh).transpose(1, 2)
    Vh = V.view(B, S, num_heads, Dh).transpose(1, 2)
    scale = Dh ** -0.5
    attn = torch.softmax(Qh @ Kh.transpose(-2, -1) * scale, dim=-1)
    return (attn @ Vh).transpose(1, 2).reshape(B, S, num_heads * Dh)
