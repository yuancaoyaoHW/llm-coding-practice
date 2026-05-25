import torch

def group_norm(x, num_groups, gamma, beta, eps=1e-5):
    # 兼容任意 (N, C, *) 形状：保留前两维，把 C 拆成 G 组，把每组与剩余 spatial 维一起做均值方差
    N, C = x.shape[0], x.shape[1]
    rest = x.shape[2:]
    G = num_groups
    x = x.view(N, G, C // G, *rest)
    reduce_dims = tuple(range(2, x.dim()))
    mean = x.mean(dim=reduce_dims, keepdim=True)
    var = x.var(dim=reduce_dims, unbiased=False, keepdim=True)
    x = (x - mean) / torch.sqrt(var + eps)
    x = x.view(N, C, *rest)
    # gamma/beta 形状 (C,) → 广播到 (1, C, 1, 1, ...)
    shape = (1, C) + (1,) * len(rest)
    return x * gamma.view(*shape) + beta.view(*shape)
