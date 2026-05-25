import torch
import torch.nn.functional as F

def swiglu(x, W1, W2, Wgate):
    # 三投影 SwiGLU FFN：(SiLU(x @ Wgate) * (x @ W1)) @ W2
    return (F.silu(x @ Wgate) * (x @ W1)) @ W2
