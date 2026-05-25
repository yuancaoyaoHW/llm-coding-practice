import torch
import math

def diff_attention(Q, K, V, lambda_val):
    # 把 D 切两半，一半算第一个 attention，一半算第二个
    B, S, D = Q.shape
    half = D // 2
    Q1, Q2 = Q[..., :half], Q[..., half:]
    K1, K2 = K[..., :half], K[..., half:]
    scale = 1.0 / math.sqrt(half)
    A1 = torch.softmax(Q1 @ K1.transpose(-2, -1) * scale, dim=-1)
    A2 = torch.softmax(Q2 @ K2.transpose(-2, -1) * scale, dim=-1)
    return (A1 - lambda_val * A2) @ V
