import torch
import math

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    attn = torch.softmax(scores, dim=-1)
    return attn @ V
