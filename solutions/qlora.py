import torch
import torch.nn as nn
import math

class QLoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank, alpha=1.0):
        super().__init__()
        self.scaling = alpha / rank
        self.register_buffer('quantized_weight', torch.zeros(out_features, in_features, dtype=torch.int8))
        # per-output-channel scale，shape (out, 1)：dequant 时按行广播，更精确
        self.register_buffer('scale', torch.ones(out_features, 1))
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def set_weight(self, W_fp32):
        row_max = W_fp32.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        scale = row_max / 127.0
        self.quantized_weight.copy_(torch.round(W_fp32 / scale).clamp(-127, 127).to(torch.int8))
        self.scale.copy_(scale)

    def forward(self, x):
        W = self.quantized_weight.float() * self.scale
        return x @ W.T + (x @ self.lora_A.T) @ self.lora_B.T * self.scaling
