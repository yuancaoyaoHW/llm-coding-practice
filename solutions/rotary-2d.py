import torch
import math

def apply_rope_2d(q, k, h, w, base=10000.0):
    B, S, D = q.shape
    assert S == h * w
    D_quarter = D // 4
    # 横坐标 / 纵坐标
    xs = torch.arange(w, device=q.device).repeat(h).float()  # (S,)
    ys = torch.arange(h, device=q.device).repeat_interleave(w).float()  # (S,)
    freqs = 1.0 / (base ** (torch.arange(0, D_quarter, dtype=torch.float32, device=q.device) / D_quarter))
    ax = xs.unsqueeze(1) * freqs.unsqueeze(0)  # (S, D/4)
    ay = ys.unsqueeze(1) * freqs.unsqueeze(0)

    def rotate(t, angles):
        c, s = angles.cos(), angles.sin()
        t_even, t_odd = t[..., 0::2], t[..., 1::2]
        return torch.stack([t_even * c - t_odd * s, t_even * s + t_odd * c], dim=-1).flatten(-2)

    q_x = rotate(q[..., :D_quarter * 2], ax)
    q_y = rotate(q[..., D_quarter * 2:D_quarter * 4], ay)
    q_rest = q[..., D_quarter * 4:]
    q_out = torch.cat([q_x, q_y, q_rest], dim=-1)
    k_x = rotate(k[..., :D_quarter * 2], ax)
    k_y = rotate(k[..., D_quarter * 2:D_quarter * 4], ay)
    k_rest = k[..., D_quarter * 4:]
    k_out = torch.cat([k_x, k_y, k_rest], dim=-1)
    return q_out, k_out
