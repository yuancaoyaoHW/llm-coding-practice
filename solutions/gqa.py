import torch
import torch.nn as nn
import math

class GroupQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        self.h = num_heads
        self.kvh = num_kv_heads
        self.d = d_model
        self.dh = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.dh)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.dh)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, S, _ = x.shape
        q = self.W_q(x).view(B, S, self.h, self.dh).transpose(1, 2)
        k = self.W_k(x).view(B, S, self.kvh, self.dh).transpose(1, 2)
        v = self.W_v(x).view(B, S, self.kvh, self.dh).transpose(1, 2)
        repeat = self.h // self.kvh
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, S, self.d)
        return self.W_o(out)
