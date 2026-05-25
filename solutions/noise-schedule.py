import torch
import math

def noise_schedule(num_timesteps, schedule_type='cosine'):
    if schedule_type == 'linear':
        betas = torch.linspace(1e-4, 0.02, num_timesteps)
        alphas = 1.0 - betas
        return torch.cumprod(alphas, dim=0)
    elif schedule_type == 'cosine':
        s = 0.008
        t = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
        f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        return alpha_bar[1:].clamp(min=1e-8, max=1.0)
    elif schedule_type == 'sigmoid':
        t = torch.linspace(-6, 6, num_timesteps)
        return torch.sigmoid(-t).clamp(min=1e-8, max=1.0)
    else:
        raise ValueError(f'Unknown schedule: {schedule_type}')
