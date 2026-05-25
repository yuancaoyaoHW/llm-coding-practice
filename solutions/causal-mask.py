import torch

def make_causal_mask(seq_len, device=None):
    # 返回 bool 矩阵：True 表示需要被屏蔽（上三角，不含对角）
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
