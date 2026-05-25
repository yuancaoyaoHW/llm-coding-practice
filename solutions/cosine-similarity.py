import torch

def cosine_sim(a, b, eps=1e-8):
    dot = (a * b).sum(dim=-1)
    norm_a = a.norm(dim=-1).clamp(min=eps)
    norm_b = b.norm(dim=-1).clamp(min=eps)
    return dot / (norm_a * norm_b)
