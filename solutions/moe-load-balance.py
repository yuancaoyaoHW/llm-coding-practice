import torch
import torch.nn.functional as F

def moe_load_balance_loss(router_logits, num_experts):
    # router_logits: (N_tokens, num_experts)
    probs = F.softmax(router_logits, dim=-1)
    P = probs.mean(dim=0)  # 平均路由概率 (num_experts,)
    top_idx = probs.argmax(dim=-1)
    f = F.one_hot(top_idx, num_classes=num_experts).float().mean(dim=0)
    return num_experts * (f * P).sum()
