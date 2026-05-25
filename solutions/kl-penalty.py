import torch

def kl_penalized_reward(rewards, logprobs, ref_logprobs, kl_coef=0.1):
    kl = logprobs - ref_logprobs
    return rewards - kl_coef * kl
