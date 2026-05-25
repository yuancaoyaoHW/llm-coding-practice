import torch

def adamw_step(params, grads, m, v, lr, beta1, beta2, eps, weight_decay, step):
    new_params, new_m, new_v = [], [], []
    for p, g, mi, vi in zip(params, grads, m, v):
        mi = beta1 * mi + (1 - beta1) * g
        vi = beta2 * vi + (1 - beta2) * g * g
        m_hat = mi / (1 - beta1 ** step)
        v_hat = vi / (1 - beta2 ** step)
        p_new = p * (1 - lr * weight_decay) - lr * m_hat / (torch.sqrt(v_hat) + eps)
        new_params.append(p_new)
        new_m.append(mi)
        new_v.append(vi)
    return new_params, new_m, new_v
