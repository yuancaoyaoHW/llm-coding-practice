import torch
import torch.nn as nn
import math

class MultiHeadAttention:
    def __init__(self, d_model: int, num_heads: int):
        self.h = num_heads
        self.d = d_model
        self.dh = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V):
        B, Sq, _ = Q.shape
        Skv = K.size(1)
        q = self.W_q(Q).view(B, Sq, self.h, self.dh).transpose(1, 2)
        k = self.W_k(K).view(B, Skv, self.h, self.dh).transpose(1, 2)
        v = self.W_v(V).view(B, Skv, self.h, self.dh).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, Sq, self.d)
        return self.W_o(out)
