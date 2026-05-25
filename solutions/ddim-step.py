import torch

def ddim_step(x_t, noise_pred, alpha_bar_t, alpha_bar_prev):
    sqrt_at = alpha_bar_t ** 0.5
    sqrt_1mat = (1 - alpha_bar_t) ** 0.5
    sqrt_ap = alpha_bar_prev ** 0.5
    sqrt_1map = (1 - alpha_bar_prev) ** 0.5
    x0_pred = (x_t - sqrt_1mat * noise_pred) / sqrt_at
    return sqrt_ap * x0_pred + sqrt_1map * noise_pred
