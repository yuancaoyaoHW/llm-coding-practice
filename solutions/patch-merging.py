import torch

def patch_merging(x, linear_weight):
    # x: (B, H, W, C); output: (B, H/2, W/2, 2C)
    x0 = x[:, 0::2, 0::2, :]
    x1 = x[:, 1::2, 0::2, :]
    x2 = x[:, 0::2, 1::2, :]
    x3 = x[:, 1::2, 1::2, :]
    x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, H/2, W/2, 4C)
    return x @ linear_weight
