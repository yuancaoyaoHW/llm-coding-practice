import torch
import math

class SimpleLinear:
    def __init__(self, in_features: int, out_features: int):
        std = math.sqrt(1.0 / in_features)
        self.weight = torch.empty(out_features, in_features).uniform_(-std, std).requires_grad_(True)
        self.bias = torch.empty(out_features).uniform_(-std, std).requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias
