import torch
import math

def encoder_decoder_attention(decoder_hidden, encoder_output, d_model, num_heads):
    B, T, D = decoder_hidden.shape
    S = encoder_output.size(1)
    H = num_heads
    Dh = D // H
    q = decoder_hidden.view(B, T, H, Dh).transpose(1, 2)
    k = encoder_output.view(B, S, H, Dh).transpose(1, 2)
    v = encoder_output.view(B, S, H, Dh).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
    out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
    return out
