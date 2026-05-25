import torch
from torch import Tensor

def grpo_loss(logps: Tensor, rewards: Tensor, group_ids: Tensor, eps: float = 1e-5) -> Tensor:
    logps_flat = logps.view(-1)
    rewards_flat = rewards.detach().view(-1)  # 阻断梯度从 advantages 反传
    group_ids = group_ids.view(-1)
    advantages = torch.empty_like(rewards_flat)
    for gid in group_ids.unique():
        mask = group_ids == gid
        r = rewards_flat[mask]
        adv = (r - r.mean()) / (r.std(unbiased=False) + eps)
        advantages[mask] = adv
    return -(advantages * logps_flat).mean()
