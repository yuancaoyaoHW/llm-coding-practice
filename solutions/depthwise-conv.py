import torch
import torch.nn.functional as F

def depthwise_separable_conv(x, dw_weight, pw_weight):
    C_in = x.size(1)
    x = F.conv2d(x, dw_weight, groups=C_in)
    x = F.conv2d(x, pw_weight)
    return x
