import torch
import torch.nn as nn

class TensorParallelMLP(nn.Module):
    def __init__(self, d_model, d_ff, world_size):
        super().__init__()
        self.ws = world_size
        shard = d_ff // world_size
        # 列切：W1 每个 shard (d_model, d_ff/ws)；行切：W2 每个 shard (d_ff/ws, d_model)
        self.w1_shards = nn.ParameterList([
            nn.Parameter(torch.randn(d_model, shard) * (d_model ** -0.5)) for _ in range(world_size)
        ])
        self.w2_shards = nn.ParameterList([
            nn.Parameter(torch.randn(shard, d_model) * (shard ** -0.5)) for _ in range(world_size)
        ])

    def forward(self, x):
        # 等价于：gelu(x @ cat(W1, dim=1)) @ cat(W2, dim=0)
        # 单机模拟，逐 shard 累加（all-reduce 之和）
        out = 0
        for w1, w2 in zip(self.w1_shards, self.w2_shards):
            out = out + torch.nn.functional.gelu(x @ w1) @ w2
        return out
