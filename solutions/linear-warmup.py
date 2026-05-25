def linear_warmup(step, warmup_steps, base_lr):
    if step >= warmup_steps:
        return base_lr
    return base_lr * step / warmup_steps
