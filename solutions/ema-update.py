import torch

def ema_update(ema_params, model_params, decay=0.999):
    new_ema = []
    for e, m in zip(ema_params, model_params):
        new_ema.append(decay * e + (1 - decay) * m)
    return new_ema
