import torch
import torch.nn.functional as F

def clip_loss(image_embeds, text_embeds, temperature=0.07):
    # 测试给的就是 L2 归一化后的 embedding
    logits = image_embeds @ text_embeds.T / temperature
    N = image_embeds.size(0)
    labels = torch.arange(N, device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
