import torch
import torch.nn.functional as F

def retrieval_topk(query, docs, k=5):
    # query: (D,) 或 (B, D); docs: (N, D)
    q = F.normalize(query, dim=-1)
    d = F.normalize(docs, dim=-1)
    if q.dim() == 1:
        scores = d @ q  # (N,)
        return scores.topk(min(k, scores.size(0)))
    # 批量：scores = (B, N)
    scores = q @ d.T
    return scores.topk(min(k, scores.size(-1)), dim=-1)
