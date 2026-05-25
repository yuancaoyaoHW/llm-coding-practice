import torch

def sample_top_k_top_p(logits, top_k=0, top_p=1.0, temperature=1.0):
    logits = logits / temperature
    if top_k > 0:
        v, _ = torch.topk(logits, top_k, dim=-1)
        thresh = v[..., -1:]
        logits = torch.where(logits < thresh, torch.full_like(logits, float('-inf')), logits)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        sorted_mask = cum - probs > top_p
        sorted_mask[..., 0] = False
        mask = torch.zeros_like(sorted_mask).scatter_(-1, sorted_idx, sorted_mask)
        logits = torch.where(mask, torch.full_like(logits, float('-inf')), logits)
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())
