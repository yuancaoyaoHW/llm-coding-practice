import torch

def fsdp_step(param_shards, grad_fn, world_size, lr=0.01):
    # 1. all-gather: 各 rank 的 shard 合并成完整参数
    full = torch.cat(param_shards)
    # 2. 算梯度（用户提供）
    g_full = grad_fn(full)
    # 3. SGD step on full param
    full_new = full - lr * g_full
    # 4. reduce-scatter: 切回各 rank 的 shard
    return list(full_new.chunk(world_size))
