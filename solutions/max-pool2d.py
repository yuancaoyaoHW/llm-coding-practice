import torch
import torch.nn.functional as F

def max_pool2d(x, kernel_size, stride=None):
    if stride is None:
        stride = kernel_size
    return F.max_pool2d(x, kernel_size=kernel_size, stride=stride)
