import torch

def apply_rope(q, k, base=10000.0):
    B, S, D = q.shape
    freqs = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float32, device=q.device) / D))
    pos = torch.arange(S, dtype=torch.float32, device=q.device).unsqueeze(1)
    angles = pos * freqs.unsqueeze(0)  # (S, D/2)
    cos = angles.cos()
    sin = angles.sin()
    q_even, q_odd = q[..., 0::2], q[..., 1::2]
    k_even, k_odd = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack([q_even * cos - q_odd * sin, q_even * sin + q_odd * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k_even * cos - k_odd * sin, k_even * sin + k_odd * cos], dim=-1).flatten(-2)
    return q_rot, k_rot
