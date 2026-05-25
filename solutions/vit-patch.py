import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # 用 Linear 实现：把 patch 展平后线性投影，方便外部用 proj.weight @ patch 验证
        self.proj = nn.Linear(in_channels * patch_size * patch_size, embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        P = self.patch_size
        # 切 patch: (B, C, H/P, P, W/P, P) → (B, H/P, W/P, C, P, P) → (B, num_patches, C*P*P)
        x = x.unfold(2, P, P).unfold(3, P, P)  # (B, C, H/P, W/P, P, P)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()  # (B, H/P, W/P, C, P, P)
        x = x.view(B, self.num_patches, C * P * P)
        return self.proj(x)
