import torch
import torch.nn as nn
import math

class ViTBlock(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        # 显式 qkv + proj + fc1/fc2 暴露给测试做参考重算
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def _attn(self, x):
        B, S, D = x.shape
        H = self.num_heads
        Dh = D // H
        qkv = self.qkv(x).reshape(B, S, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = Dh ** -0.5
        attn_w = torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)
        return self.proj((attn_w @ v).transpose(1, 2).reshape(B, S, D))

    def forward(self, x):
        x = x + self._attn(self.norm1(x))
        h = self.fc1(self.norm2(x))
        # 用与 Case 6 reference 完全一致的精确 GELU（erf 版）
        gelu_h = h * 0.5 * (1.0 + torch.erf(h / math.sqrt(2.0)))
        return x + self.fc2(gelu_h)
