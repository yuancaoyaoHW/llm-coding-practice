import torch

def ntk_rope(q, k, scale, base=10000.0):
    B, S, D = q.shape
    new_base = base * (scale ** (D / (D - 2)))
    freqs = 1.0 / (new_base ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    pos = torch.arange(S, dtype=torch.float32).unsqueeze(1)  # (S, 1)
    angles = pos * freqs.unsqueeze(0)  # (S, D/2)
    cos = angles.cos()
    sin = angles.sin()
    # split q into even/odd halves
    q_even, q_odd = q[..., 0::2], q[..., 1::2]
    k_even, k_odd = k[..., 0::2], k[..., 1::2]
    q_rot_even = q_even * cos - q_odd * sin
    q_rot_odd = q_even * sin + q_odd * cos
    k_rot_even = k_even * cos - k_odd * sin
    k_rot_odd = k_even * sin + k_odd * cos
    q_rot = torch.stack([q_rot_even, q_rot_odd], dim=-1).flatten(-2)
    k_rot = torch.stack([k_rot_even, k_rot_odd], dim=-1).flatten(-2)
    return q_rot, k_rot
