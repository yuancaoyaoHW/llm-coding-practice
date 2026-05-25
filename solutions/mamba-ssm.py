import torch

def mamba_ssm_step(x, h, A, B, C, delta):
    # x: (B, D); h: (B, D, N); A: (D, N); B,C: (B, D, N); delta: (B, D)
    A_bar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0))  # (B, D, N)
    B_bar = delta.unsqueeze(-1) * B  # (B, D, N)
    h_new = A_bar * h + B_bar * x.unsqueeze(-1)  # (B, D, N)
    y = (C * h_new).sum(dim=-1)  # (B, D)
    return y, h_new
