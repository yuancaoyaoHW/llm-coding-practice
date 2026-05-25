import torch

def my_batch_norm(x, gamma, beta, running_mean, running_var, training, momentum=0.1, eps=1e-5):
    # x: (N, C) or (N, C, ...) — normalize over N and all spatial dims (per channel)
    if x.dim() == 2:
        reduce_dims = (0,)
        view = lambda t: t
    else:
        reduce_dims = (0,) + tuple(range(2, x.dim()))
        view = lambda t: t.view(1, -1, *([1] * (x.dim() - 2)))
    if training:
        mean = x.mean(dim=reduce_dims)
        var = x.var(dim=reduce_dims, unbiased=False)
        with torch.no_grad():
            running_mean.mul_(1 - momentum).add_(mean * momentum)
            running_var.mul_(1 - momentum).add_(var * momentum)
    else:
        mean = running_mean
        var = running_var
    return (x - view(mean)) / torch.sqrt(view(var) + eps) * view(gamma) + view(beta)
