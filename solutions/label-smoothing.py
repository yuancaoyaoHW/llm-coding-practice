import torch
import torch.nn.functional as F

def label_smoothing(logits, targets, smoothing=0.1):
    # 约定：target 类概率 = 1 - smoothing；其它类均分 = smoothing / (C - 1)
    B, C = logits.shape
    log_probs = F.log_softmax(logits, dim=-1)
    smooth_labels = torch.full_like(log_probs, smoothing / (C - 1))
    smooth_labels.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
    return -(smooth_labels * log_probs).sum(dim=-1).mean()
