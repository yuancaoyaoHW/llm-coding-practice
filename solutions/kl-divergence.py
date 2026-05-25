import torch

def kl_divergence(p_logits, q_logits):
    # 返回 KL(p || q)，逐 batch 求 sum 后取均值
    log_p = torch.log_softmax(p_logits, dim=-1)
    log_q = torch.log_softmax(q_logits, dim=-1)
    p = torch.softmax(p_logits, dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).mean()
