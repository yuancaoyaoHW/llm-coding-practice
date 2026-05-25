import torch
import math

def paged_attention(Q, k_pages, v_pages, block_table, context_len, block_size):
    # Q: (B, 1, D); k_pages/v_pages: (num_pages, block_size, D); block_table: (B, max_blocks)
    B, _, D = Q.shape
    outs = []
    scale = 1.0 / math.sqrt(D)
    for b in range(B):
        n_blocks = (context_len + block_size - 1) // block_size
        ks = []
        vs = []
        for i in range(n_blocks):
            pg = block_table[b, i].item()
            ks.append(k_pages[pg])
            vs.append(v_pages[pg])
        K = torch.cat(ks, dim=0)[:context_len]
        V = torch.cat(vs, dim=0)[:context_len]
        scores = (Q[b] @ K.T) * scale
        out = torch.softmax(scores, dim=-1) @ V
        outs.append(out)
    return torch.stack(outs, dim=0)
