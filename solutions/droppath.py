import torch

def drop_path(x, drop_prob=0.0, training=True):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.dim() - 1)
    mask = torch.rand(shape, dtype=x.dtype, device=x.device) < keep_prob
    return x * mask / keep_prob
