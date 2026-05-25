import torch
import math

def mcts_step(values, visit_counts, parent_visits, c_puct=1.414):
    # PUCT 选择
    q = values
    u = c_puct * math.sqrt(max(parent_visits, 1)) / (1 + visit_counts)
    ucb = q + u
    idx = int(ucb.argmax().item())

    # rollout: 模拟一次得到 [0, 1] 随机 reward
    reward = float(torch.rand(1).item())

    # 更新 visit count + running mean value
    new_visits = visit_counts.clone()
    new_visits[idx] = visit_counts[idx] + 1
    new_values = values.clone()
    n = float(visit_counts[idx].item())
    new_values[idx] = (n * values[idx] + reward) / (n + 1)
    return idx, new_values, new_visits
