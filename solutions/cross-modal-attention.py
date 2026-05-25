import torch
import torch.nn as nn
import math

def cross_modal_attention(query, kv_features, d_model, num_heads):
    B, Sq, D = query.shape
    Skv = kv_features.size(1)
    H = num_heads
    Dh = D // H
    q = query.view(B, Sq, H, Dh).transpose(1, 2)
    k = kv_features.view(B, Skv, H, Dh).transpose(1, 2)
    v = kv_features.view(B, Skv, H, Dh).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
    out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, Sq, D)
    return out
