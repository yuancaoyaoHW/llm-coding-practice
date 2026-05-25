import torch

def adaln_zero(x, cond, W_ada, b_ada, eps=1e-6):
    # x: (B, N, D); cond: (B, D); W_ada: (D, 6*D); b_ada: (6*D,)
    # 6 chunks in order: gamma1, beta1, alpha1, gamma2, beta2, alpha2
    # Output = alpha1 * (LN(x) * gamma1 + beta1)（attention 子块部分）
    mod = cond @ W_ada + b_ada  # (B, 6*D)
    gamma1, beta1, alpha1, _gamma2, _beta2, _alpha2 = mod.chunk(6, dim=-1)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    return alpha1.unsqueeze(1) * (x_norm * gamma1.unsqueeze(1) + beta1.unsqueeze(1))
