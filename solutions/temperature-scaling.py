import torch

def temperature_scale(logits, temperature):
    return torch.softmax(logits / temperature, dim=-1)
