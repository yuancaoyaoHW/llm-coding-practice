import torch
import torch.nn as nn
import math

class KVCacheAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.h = num_heads
        self.d = d_model
        self.dh = d_model // num_heads
        self.W_qkv = nn.Linear(d_model, 3 * d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        B, S, _ = x.shape
        q, k, v = self.W_qkv(x).chunk(3, dim=-1)
        q = q.view(B, S, self.h, self.dh).transpose(1, 2)
        k = k.view(B, S, self.h, self.dh).transpose(1, 2)
        v = v.view(B, S, self.h, self.dh).transpose(1, 2)
        prev_len = 0
        if cache is not None:
            k_prev, v_prev = cache
            prev_len = k_prev.size(2)
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        # causal mask：query 索引 i (绝对位置 = prev_len + i) 只能 attend 到 key 索引 ≤ prev_len + i
        total_k = k.size(2)
        q_idx = torch.arange(S, device=x.device) + prev_len  # 当前 query 的绝对位置
        k_idx = torch.arange(total_k, device=x.device)
        mask = k_idx.unsqueeze(0) > q_idx.unsqueeze(1)  # (S, total_k)
        scores = scores.masked_fill(mask, float('-inf'))
        out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, S, self.d)
        return self.W_o(out), (k, v)
