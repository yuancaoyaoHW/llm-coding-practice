import torch
import torch.nn as nn

class Int8Linear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        scale = weight.abs().max() / 127.0
        q = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer('weight_int8', q)
        self.register_buffer('scale', scale.clone() if torch.is_tensor(scale) else torch.tensor(scale))
        self.bias = bias

    def forward(self, x):
        W = self.weight_int8.float() * self.scale
        out = x @ W.T
        if self.bias is not None:
            out = out + self.bias
        return out
