import torch

def ppo_loss(new_logps, old_logps, advantages, clip_ratio=0.2):
    # old_logps 和 advantages 在 PPO 里是 frozen baselines，必须 detach 以阻止梯度反传
    old_logps = old_logps.detach()
    advantages = advantages.detach()
    ratio = torch.exp(new_logps - old_logps)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantages
    return -torch.min(unclipped, clipped).mean()
