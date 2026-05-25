import torch
import torch.nn.functional as F

def itm_score(image_embeds, text_embeds):
    sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1)
    return torch.sigmoid(sim)
