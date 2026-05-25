import torch
import math

def my_gelu(x):
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
