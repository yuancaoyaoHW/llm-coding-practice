import torch

def mixed_precision_step(model, optimizer, loss_fn, x, y, loss_scale=1024.0):
    optimizer.zero_grad()
    # 1. 保存 fp32 master 权重
    fp32_master = [p.data.clone() for p in model.parameters()]
    # 2. 模型 + 输入 cast 到 fp16 做 forward
    model.half()
    out = model(x.half())
    loss_fp16 = loss_fn(out, y.half())
    # 3. loss × scale 提到 fp32 做反传，防止 fp16 梯度下溢
    scaled = loss_fp16.float() * loss_scale
    scaled.backward()
    # 4. 收集 fp16 grads → fp32 unscaled grads
    grads_unscaled = []
    for p in model.parameters():
        if p.grad is not None:
            grads_unscaled.append(p.grad.detach().float() / loss_scale)
        else:
            grads_unscaled.append(None)
    # 5. 模型恢复 fp32，权重还原到 master
    model.float()
    for p, w in zip(model.parameters(), fp32_master):
        p.data.copy_(w)
        p.grad = None
    # 6. 把 fp32 grads 挂回去，optimizer 在 fp32 上 step
    for p, g in zip(model.parameters(), grads_unscaled):
        if g is not None:
            p.grad = g.clone()
    optimizer.step()
    return float(loss_fp16.float().item())
