import torch
import torch.nn.functional as F

def my_conv2d(x, weight, bias=None, stride=1, padding=0):
    return F.conv2d(x, weight, bias=bias, stride=stride, padding=padding)
