import torch

def glu(x, dim=-1):
    a, b = x.chunk(2, dim=dim)
    return a * torch.sigmoid(b)
