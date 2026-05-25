import torch

def accumulated_step(model, optimizer, loss_fn, micro_batches):
    optimizer.zero_grad()
    N = len(micro_batches)
    total_loss = 0.0
    for x, y in micro_batches:
        out = model(x)
        loss = loss_fn(out, y) / N
        loss.backward()
        total_loss += loss.item() * N
    optimizer.step()
    return total_loss / N
