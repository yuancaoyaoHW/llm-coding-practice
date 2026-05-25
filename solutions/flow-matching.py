import torch
import torch.nn.functional as F

def flow_matching_loss(model_output, x0, x1, t):
    target_velocity = x1 - x0
    return F.mse_loss(model_output, target_velocity)
