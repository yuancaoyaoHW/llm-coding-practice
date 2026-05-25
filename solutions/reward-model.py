import torch
import torch.nn.functional as F

def reward_model_loss(chosen_hidden, rejected_hidden, reward_head):
    r_chosen = (chosen_hidden @ reward_head).squeeze(-1)
    r_rejected = (rejected_hidden @ reward_head).squeeze(-1)
    return -F.logsigmoid(r_chosen - r_rejected).mean()
