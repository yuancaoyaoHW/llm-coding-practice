# LLMForge 手撕代码题目详情

来源：https://llmforge.cn/problems
数量：95


## 1. Kaiming Initialization

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/weight-init

### 题目描述

实现 Kaiming（He）权重初始化。

Kaiming 初始化根据 fan-in 设置权重方差，以在 ReLU 网络中保持信号幅度，防止激活值消失或爆炸。

**签名:** `kaiming_init(weight) -> Tensor`

**参数:**
- `weight` — 需要原地初始化的张量 (out_features, in_features)

**返回:** 同一张量（原地操作）

**约束:**
- `std = sqrt(2 / fan_in)`，其中 `fan_in = weight.shape[1]`
- 用 `normal(0, std)` 填充
- 更小的 fan_in 应产生更大的 std

**示例:**

```python
import torch
w = torch.empty(256, 512)
kaiming_init(w)
```

**测试样例格式：**

```input-schema
weight | torch.Tensor | 待初始化的权重张量（in-place 修改）
```

```output-schema
weight | torch.Tensor | 原地初始化后的同一张量（in-place 修改）
@expected | str | "mean: X" / "std: Y"，分别验证初始化分布的样本均值（应 ≈ 0）和标准差（应 ≈ √(2/fan_in)）
```

### 知识解析

## Kaiming Initialization：Kaiming 初始化

### 1. 提出背景

深层网络的训练在权重初始化不当时会出现激活值方差随层数指数衰减或爆炸的现象。考虑单层线性变换 $y = Wx$，若 $x$ 的元素相互独立、均值为 0、方差为 $\sigma_x^2$，$W$ 的元素均值为 0、方差为 $\sigma_w^2$，则：

$$\text{Var}(y_i) = \sum_{j=1}^{d_\text{in}} \text{Var}(W_{ij}) \text{Var}(x_j) = d_\text{in} \sigma_w^2 \sigma_x^2$$

令 $\sigma_w^2 = 1/d_\text{in}$ 可使前向方差近似不变，这就是 [Understanding the difficulty of training deep feedforward neural networks](https://arxiv.org/abs/1001.3014) 提出的 Xavier 初始化。然而 Xavier 推导基于 tanh 等对称激活，对 ReLU 不成立。

### 2. 核心思想

该修正由 [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852) 提出。对 ReLU 激活 $a = \max(0, y)$：若 $y$ 关于 0 对称，$a$ 仅保留一半质量：

$$\text{Var}(a) = \frac{1}{2} \text{Var}(y)$$

要在激活后仍保持方差稳定，需要把 $\sigma_w^2$ 翻倍：

$$\sigma_w^2 = \frac{2}{d_\text{in}}$$

即 Kaiming 初始化的方差公式。

### 3. 数学定义

正态变体：

$$W \sim \mathcal{N}\!\left(0, \frac{2}{d_\text{in}}\right),\qquad \sigma = \sqrt{2/d_\text{in}}$$

均匀变体：

$$W \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{d_\text{in}}}, \sqrt{\frac{6}{d_\text{in}}}\right)$$

两者方差均为 $2/d_\text{in}$。`weight.shape = (d_out, d_in)`，因此 `fan_in = weight.shape[1]`。

### 4. fan-in 与 fan-out 的选择

Kaiming 初始化的「mode」参数对应两种方差约束：

- `fan_in`：保持**前向传播**激活方差稳定，$\sigma^2 = 2/d_\text{in}$；
- `fan_out`：保持**反向传播**梯度方差稳定，$\sigma^2 = 2/d_\text{out}$。

反向方差推导：$\partial \mathcal{L} / \partial x = W^\top \partial \mathcal{L} / \partial y$，对每个 $x$ 元素求和共 $d_\text{out}$ 项，因此分母为 $d_\text{out}$。Kaiming 论文采用 fan-in，PyTorch 默认 fan-in；ResNet 部分实现采用 fan-out 以更稳定的早期梯度。

### 5. 不同激活函数的方差修正

通用形式：

$$\sigma^2 = \frac{\text{gain}^2}{d_\text{in}}$$

其中 gain 由激活函数决定：

| 激活函数 | gain | 由来 |
|---|---|---|
| linear / identity | 1 | 无修正 |
| sigmoid | 1 | 近似线性区 |
| tanh | $5/3 \approx 1.67$ | 经验值 |
| ReLU | $\sqrt{2} \approx 1.41$ | 激活后方差减半 |
| LeakyReLU($\alpha$) | $\sqrt{2/(1+\alpha^2)}$ | 同上加负斜率 |
| SELU | $\sqrt{2}$ | 自归一化网络 |

### 6. 实现细节

PyTorch 的 `kaiming_normal_(weight)` 默认 `mode='fan_in', nonlinearity='leaky_relu', a=0`，对应 gain $= \sqrt{2}$，与 ReLU 公式一致。手写实现：

```
fan_in = weight.size(1)
std = math.sqrt(2.0 / fan_in)
with torch.no_grad():
    weight.normal_(0, std)
```

`torch.no_grad()` 包住原地初始化，避免在已构建的计算图上注册不必要的梯度依赖；`normal_` 末尾下划线表示原地操作。

### 7. 与其他初始化方法的对比

| 方法 | 适用激活 | 方差 | 形式 |
|---|---|---|---|
| Zero | — | 0 | 全 0 |
| Glorot/Xavier | tanh, sigmoid | $2/(d_\text{in}+d_\text{out})$ | 正态/均匀 |
| Kaiming/He | ReLU 系 | $2/d_\text{in}$ | 正态/均匀 |
| LSUV | 通用 | 数据驱动 | 数据归一化 |
| Orthogonal | RNN | $W W^\top = I$ | 正交矩阵 |

### 8. 实现要点

(1) 偏置一般初始化为 0；若为分类头且类别先验已知，可设为 $\log p_c$。

(2) 对 Embedding 层不适用 Kaiming，常用 $\mathcal{N}(0, 1)$ 或 $\mathcal{N}(0, 1/\sqrt{d})$。

(3) 残差网络的最后一层卷积权重应初始化为 0，使每个残差块在训练初期等价于恒等映射，参见 [Fixup Initialization: Residual Learning Without Normalization](https://arxiv.org/abs/1901.09321)。

(4) Transformer 中典型初始化为 $\mathcal{N}(0, 0.02)$（GPT-2/3），与 Kaiming 不完全一致，是经验调优的结果。

(5) 初始化必须在 `requires_grad_` 之前完成或包裹在 `torch.no_grad()` 内，避免破坏计算图。

### 9. 主要扩展方向

- [Fixup Initialization: Residual Learning Without Normalization](https://arxiv.org/abs/1901.09321)：通过初始化使残差网络可在不使用 BN/LN 的情况下训练。
- [All You Need is a Good Init](https://arxiv.org/abs/1511.06422)：LSUV 数据驱动正交初始化。
- [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html)：联合分析初始化与动量对深层网络收敛的影响。
- [T-Fixup: Improving Transformer Optimization Through Better Initialization](https://proceedings.mlr.press/v119/huang20f.html)：针对 Transformer 的去归一化初始化方案。

---

## 2. ViT Patch Embedding

- 难度：MEDIUM
- 分类：模型架构
- 链接：https://llmforge.cn/problems/vit-patch

### 题目描述

实现 ViT 图像块嵌入（nn.Module）。

图像块嵌入将图像分割为固定大小的块，并将每个块投影为嵌入向量，形成 Vision Transformer 的输入序列。

**签名:** `PatchEmbedding(img_size, patch_size, in_channels, embed_dim)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 图像张量 (B, C, H, W)

**返回:** 图像块嵌入 (B, num_patches, embed_dim)

**约束:**
- `num_patches = (img_size / patch_size)^2`
- 将 `self.num_patches` 存储为属性
- 使用 `nn.Linear(C * P * P, embed_dim)` 投影

**示例:**

```python
import torch, torch.nn as nn
pe = PatchEmbedding(img_size=32, patch_size=8, in_channels=3, embed_dim=64)
```

**测试样例格式：**

```input-schema
img_size | int | 图像尺寸（像素）
patch_size | int | patch 大小
in_channels | int | 输入通道数
embed_dim | int | embedding 维度
x | torch.Tensor | 输入图像，形状 (B, in_channels, img_size, img_size)
```

```output-schema
out | torch.Tensor | patch embedding，形状 (B, num_patches, embed_dim)
```

### 知识解析

## ViT Patch Embedding：把图像切成 token 序列

### 1. 提出背景

Transformer 处理的是 token 序列，每个 token 是 $d$ 维向量。图像是 $C \times H \times W$ 的稠密张量，$H = W = 224$ 时一共 $224 \times 224 = 50\,176$ 个像素，若把每个像素作为 token，注意力复杂度 $O(S^2) = 2.52 \times 10^9$，单层即不可行。

[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) 提出 patch embedding：把图像切成 $P \times P$ 的小块，每块展平后线性投影为一个 $d$ 维 token。$P = 16$ 时序列长度降至 $S = (224/16)^2 = 196$，复杂度 $O(S^2) = 3.84 \times 10^4$，完全可行。

### 2. 核心思想

Patch embedding 用线性投影把每个 $P \times P \times C$ 的局部 patch 映射到嵌入空间。形式化地，记输入图像 $X \in \mathbb{R}^{C \times H \times W}$，每个 patch $X_p \in \mathbb{R}^{C \times P \times P}$，展平后 $\text{vec}(X_p) \in \mathbb{R}^{C P^2}$，通过线性映射：

$$z_p = W_E\, \text{vec}(X_p) + b_E,\quad W_E \in \mathbb{R}^{d \times CP^2}$$

这与卷积核大小 $P \times P$、stride $= P$ 的卷积等价：每个 patch 不重叠，每个输出通道对应 $W_E$ 的一行。该步骤是 ViT 中唯一具有空间局部归纳偏置的算子。

### 3. 数学定义

输入 $X \in \mathbb{R}^{B \times C \times H \times W}$，要求 $H, W$ 均被 $P$ 整除。patch 数：

$$N = \frac{H}{P} \cdot \frac{W}{P}$$

切分后张量 $X' \in \mathbb{R}^{B \times N \times CP^2}$，每个 patch 是连续内存中的 $C \cdot P \cdot P$ 个值。投影后：

$$Z = X' W_E^\top + b_E,\quad Z \in \mathbb{R}^{B \times N \times d}$$

常见配置：ViT-B/16 取 $C = 3, P = 16, d = 768$，则 $W_E \in \mathbb{R}^{768 \times 768}$，恰好是 $d \times d$ 的方阵（因 $CP^2 = 3 \cdot 256 = 768$）。后续在 $Z$ 上前置 CLS token 并加位置编码：

$$Z_0 = [\text{CLS}; Z] + E_\text{pos},\quad Z_0 \in \mathbb{R}^{B \times (N+1) \times d}$$

### 4. 关键设计

**(1) 不重叠切分。** 选 stride $= P$ 而非 $P/2$，是为了避免序列长度倍增带来的注意力开销。重叠 patch 会引入冗余但能提升小数据集表现，T2T-ViT、Swin 等后续工作部分采用重叠或 hierarchical 切分。

**(2) 线性投影而非多层 CNN。** ViT 故意保持 stem 极简，仅一层线性，把所有表征学习压力交给后续的 Transformer 块。这一选择强调「图像识别可以几乎不依赖卷积归纳偏置」，但代价是需要更大数据集（JFT-300M）才能达到 CNN 的性能。

**(3) 用 nn.Conv2d 等价实现。** 工程上常直接用 `nn.Conv2d(C, d, kernel_size=P, stride=P)` 实现切分与投影一步完成。卷积核形状 $d \times C \times P \times P$ 与线性投影权重 $d \times CP^2$ 在内存布局上一一对应，输出张量再 reshape 即可。

**(4) CLS token 与位置编码。** CLS token 是一个可学习向量 $\in \mathbb{R}^d$，前置到 patch 序列之首，最终用于分类头读出。位置编码可学习或采用正弦/2D RoPE。CLS 的位置编码可视为「网格之外」，常设为独立的零位向量。

### 5. 参数与显存

参数量：$W_E$ 与 $b_E$ 合计 $d \cdot CP^2 + d$。代入 $C = 3, P = 16, d = 768$：

$$P_E = 768 \cdot 3 \cdot 256 + 768 = 5.90 \times 10^5$$

相比 ViT-B 总参数 $8.6 \times 10^7$，patch embedding 仅占 0.7%。位置编码 $E_\text{pos} \in \mathbb{R}^{(N+1) \times d}$ 参数 $197 \cdot 768 = 1.51 \times 10^5$。

输入张量经 patch embedding 后形状从 $B \cdot C \cdot H \cdot W \cdot 4\,\text{B} = B \cdot 3 \cdot 224 \cdot 224 \cdot 4\,\text{B}$（约 $602\,\text{KB}$ 每张图）转为 $B \cdot N \cdot d \cdot 4\,\text{B} = B \cdot 196 \cdot 768 \cdot 4\,\text{B}$（约 $589\,\text{KB}$），显存占用接近。

### 6. 与卷积 stem 对比

| 方案 | 参数 | 归纳偏置 | 适用数据规模 |
|---|---|---|---|
| 单层线性 patch（ViT） | $d \cdot CP^2$ | 弱 | 大数据集 |
| 浅层 CNN stem | $\sim 10^6$ | 强 | 中小数据集 |
| 重叠 patch（T2T） | $d \cdot CP^2$ | 中 | 中等 |
| 分级切分（Swin） | 多级 | 强 | 通用 |

### 7. 实现要点

(1) Patch 切分有两种等价写法：`unfold` + reshape + Linear，或直接 `Conv2d(stride=P)` + flatten。前者更直观，后者 GPU 利用率更高。两者权重需要按相同布局初始化才能复用 checkpoint。

(2) 切 patch 时维度顺序必须是 `(B, num_patches, C * P * P)`，注意 `permute` 后调用 `.contiguous()` 再 view，否则在某些 PyTorch 版本会触发 stride 错误。

(3) `num_patches` 应作为属性保存，便于后续构建位置编码、CLS token 等模块时统一引用。

(4) 推理阶段如改变图像尺寸 $H', W'$，位置编码需要二维插值；patch embedding 本身与尺寸无关，无需重训。

(5) 对非方形图像或不能整除 $P$ 的尺寸，应先在数据预处理阶段 resize 或 pad；模型内部假设 $H, W$ 严格整除。

### 8. 主要扩展方向

- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)：用分级 patch merging 替代单层切分，构建金字塔特征。
- [Tokens-to-Token ViT: Training Vision Transformers from Scratch on ImageNet](https://arxiv.org/abs/2101.11986)：用渐进 token 化（T2T）替换单步 patch 投影，提升小数据训练效果。
- [ConvNeXt: A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)：受 ViT 启发把 patchify stem 引入纯卷积网络。
- [Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution](https://arxiv.org/abs/2307.06304)：允许混合任意分辨率与长宽比的图像在同一 batch 中训练。


---

## 3. ViT Transformer Block

- 难度：HARD
- 分类：模型架构
- 链接：https://llmforge.cn/problems/vit-block

### 题目描述

将 Vision Transformer（ViT）块实现为 nn.Module。

ViT 块使用 pre-norm 架构，包含多头自注意力和 MLP，两者都有残差连接。

**签名:** `ViTBlock(d_model, num_heads)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (B, N, d_model)，其中 N = 图像块数 + 1（含 CLS token）

**返回:** 输出张量 (B, N, d_model)

**架构:**
```
x = x + MHA(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

**约束:**
- `nn.Linear` 和 `nn.LayerNorm` 可作为构建块使用
- MHA 必须手动实现（不得使用 `nn.MultiheadAttention`）
- MLP：`Linear(d, 4d) -> GELU -> Linear(4d, d)`
- GELU 必须手动实现：`x * 0.5 * (1 + erf(x / sqrt(2)))`
- 任何地方都不得调用 `F.*` 或 `nn.functional.*`

**示例:**

```python
import torch, torch.nn as nn
block = ViTBlock(d_model=64, num_heads=4)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
x | torch.Tensor | 输入张量 x
num_heads | int | head 数
```

```output-schema
out | torch.Tensor | ViT block 输出，形状 (B, S, d_model)；attn + mlp 残差连接
```

### 知识解析

## ViT Transformer Block：无因果 mask 的视觉 Transformer 块

### 1. 提出背景

Vision Transformer 把图像切成 patch 后送入标准 Transformer 处理。设输入序列长度 $N + 1$（$N$ 个 patch + 1 个 CLS token），$d = d_\text{model}$。ViT 块要解决的问题是：如何在 token 之间进行全局信息交换，并对每个 token 进行非线性变换，使最终的 CLS 表示能用于分类或检测。

[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) 直接复用 Transformer encoder 块，但去除了 GPT 中的因果 mask：视觉任务不存在「未来 token」的概念，每个 patch 之间应允许自由通信。除此之外，ViT 块的结构与 GPT-2 块几乎一致：Pre-LN、多头自注意力、FFN、两次残差。

### 2. 核心思想

ViT 块采用 Pre-LN 残差结构：

$$x' = x + \text{MHA}(\text{LN}_1(x))$$

$$y = x' + \text{MLP}(\text{LN}_2(x'))$$

Pre-LN 保证恒等残差路径，使训练动力学稳定，可堆叠到 12（Base）、24（Large）、32（Huge）甚至 40 层。MHA 是无 mask 的全连接注意力，每个 patch 可注意所有其它 patch（包括 CLS）。MLP 提供逐 token 的非线性变换，隐藏维度通常为 $4d$。

### 3. 数学定义

输入 $X \in \mathbb{R}^{B \times N' \times d}$（$N' = N + 1$）。LayerNorm：

$$\text{LN}(x)_i = \gamma \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

沿最后一维计算均值方差。MHA：将 LN 输出投影到 $Q, K, V$，记 $h$ 为头数、$d_h = d/h$：

$$Q = X' W_Q,\quad K = X' W_K,\quad V = X' W_V$$

分头后注意力：

$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}}\right) V$$

注意此处无因果 mask。多头拼接后由 $W_O$ 投回 $d$ 维。MLP：

$$\text{MLP}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2$$

其中 GELU 精确版为：

$$\text{GELU}(x) = x \cdot \frac{1}{2}\left(1 + \text{erf}(x / \sqrt{2})\right)$$

### 4. 关键设计

**(1) 无因果 mask。** 视觉任务中所有 patch 同时可见，softmax 计算在完整 $N' \times N'$ 矩阵上进行。这是 ViT 与 GPT 唯一的结构性差异，反映了任务模态的根本区别。

**(2) Pre-LN 而非 Post-LN。** Pre-LN 让残差路径成为恒等映射，使梯度可无衰减回传到嵌入层，支持深层堆叠。ViT-L（24 层）、ViT-H（32 层）均依赖 Pre-LN 才能稳定训练。

**(3) GELU 激活。** ViT 沿用 Transformer 的 GELU，其平滑性优于 ReLU，与 LayerNorm 配合时梯度更稳定。精确 GELU 用 erf 计算，近似 GELU 用 tanh 近似（速度更快但数值不完全等价）。Vision 任务中精确版与近似版差异通常 < 0.1% 准确率。

**(4) FFN 隐藏维度 4 倍扩张。** 与 GPT 一致，FFN 的中间维度为 $4d$，提供主要的非线性容量。Patch token 之间的通信由 MHA 完成，FFN 则在每个 token 内部独立做特征变换。

### 5. 参数与显存

ViT-Base：$d = 768, h = 12, L = 12$。单块参数：

- MHA：$4 d^2 = 2.36 \times 10^6$
- FFN：$8 d^2 = 4.72 \times 10^6$
- LN：$4d = 3072$

单块约 $7.09 \times 10^6$，12 层约 $8.5 \times 10^7$，加 patch embedding 与分类头后总参数约 $8.6 \times 10^7$，与公开 ViT-B/16 一致。

激活显存：$N' = 197, B = 64$ 时注意力矩阵 $B \cdot h \cdot N'^2 \cdot 4\,\text{B} = 64 \cdot 12 \cdot 197^2 \cdot 4 \approx 119\,\text{MB}$。FFN 中间激活 $B \cdot N' \cdot 4d \cdot 4\,\text{B} \approx 155\,\text{MB}$。

### 6. 与 GPT-2 Block 的对比

| 维度 | ViT Block | GPT-2 Block |
|---|---|---|
| 注意力 mask | 无 | 因果三角 |
| Pre-LN | 是 | 是 |
| FFN 激活 | GELU（精确） | GELU |
| 序列输入 | patch + CLS | text token |
| 任务 | 表征 / 分类 | 自回归生成 |
| 训练并行 | 全部 token | 全部 token + 移位预测 |

### 7. 实现要点

(1) QKV 投影合并为单个 $d \times 3d$ 矩阵：`qkv = nn.Linear(d, 3*d)`，前向时 reshape 为 $(B, N', 3, h, d_h)$ 再 unbind。比三次独立 matmul 高效约 2 倍。

(2) 多头分组的维度顺序：`(B, h, N', d_h)`，注意力计算时 $Q K^\top$ 形状为 $(B, h, N', N')$，最后转回 $(B, N', d)$ 时需 `transpose(1, 2)` 后 reshape。

(3) 手写 GELU 时若使用精确 erf 版本：`x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))`，注意 `math.sqrt(2)` 与张量类型的隐式转换。

(4) Pre-LN 的两次 LayerNorm 各自持有独立 $\gamma, \beta$，不要共享。最后一个块之后通常还有一次全局 LN，把表示送入分类头。

(5) 与 GPT 不同，ViT 中 CLS token 在初始化时是一个独立的可学习参数 $\in \mathbb{R}^d$，前置到 patch token 序列之首；它的梯度仅来自分类损失通过最后一层 LN 与分类头的回传。

### 8. 主要扩展方向

- [DeiT: Training data-efficient image transformers](https://arxiv.org/abs/2012.12877)：在 ViT 块结构不变的前提下引入蒸馏 token 与高强度数据增强，使 ViT 可在 ImageNet-1K 上从零训练。
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)：把全局注意力替换为窗口内注意力，构建分级结构。
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)：使用 ViT 块结构，通过自监督训练得到通用视觉表征。
- [Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442)：把 ViT 块推至 22 B 参数，引入 normalized QK、并行残差等改进。


---

## 4. Triplet Loss

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/triplet-loss

### 题目描述

实现 Triplet Loss（三元组损失）。

用于度量学习，使锚点与正样本距离小于与负样本距离。

**签名:** `triplet_loss(anchor, positive, negative, margin=1.0) -> Tensor`

**参数:**
- `anchor, positive, negative` — 嵌入向量 (B, D)
- `margin` — 间隔阈值

**返回:** 标量损失值

**约束:**
- `loss = mean(max(0, d(a,p) - d(a,n) + margin))`
- 距离使用 L2 范数

**示例:**

```python
import torch

anchor = torch.tensor([[1.0, 0.0]])
positive = torch.tensor([[1.0, 0.1]])
negative = torch.tensor([[0.0, 1.0]])

loss = triplet_loss(anchor, positive, negative, margin=1.0)
# loss ≈ 0.614
```

**测试样例格式：**

```input-schema
anchor | torch.Tensor | 参数 anchor
positive | torch.Tensor | 参数 positive
negative | torch.Tensor | 参数 negative
```

```output-schema
loss | torch.Tensor | 标量 triplet 损失；max(0, d(a,p) - d(a,n) + margin)
```

### 知识解析

## Triplet Loss

### 1. 提出背景

度量学习的目标是学习一个嵌入函数 $f: \mathcal{X} \to \mathbb{R}^D$，使得同类样本在嵌入空间中靠近、不同类样本远离。常见应用包括人脸识别（FaceNet）、行人重识别（ReID）、图像检索，这类任务的特点是类别数大、每类样本少、推理时需做 nearest-neighbor 检索。

直接用 softmax 分类训练存在两个问题：(1) 类别数（如 $10^6$ 人脸 ID）与最后一层参数线性相关，参数量 $D \times C$ 过大；(2) 推理时新身份无法添加，需要重训分类头。度量学习直接优化嵌入间距，绕开这两个问题。

### 2. 核心思想

Triplet Loss 由 [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832) 提出，思想是给定锚点 $a$、与 $a$ 同类的正样本 $p$、与 $a$ 不同类的负样本 $n$，要求：

$$\|f(a) - f(p)\|_2^2 + m \le \|f(a) - f(n)\|_2^2$$

即锚-正距离比锚-负距离至少小 $m$（margin）。该约束直接作用于嵌入间的相对距离，不涉及分类头。

相比 Contrastive Loss 只比较 pair（同类拉近、异类推开），Triplet Loss 同时考虑三元关系，提供更精细的相对约束。

### 3. 数学定义

给定一个三元组 $(a, p, n)$，三个嵌入向量均在 $\mathbb{R}^D$。定义欧氏距离：

$$d(x, y) = \|x - y\|_2$$

Triplet Loss 为：

$$\mathcal{L}(a, p, n) = \max\big(0,\, d(a, p) - d(a, n) + m\big)$$

其中 $m > 0$ 为间隔超参数（FaceNet 取 $m = 0.2$）。batch 形式取均值：

$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}\max\big(0,\, d(a_i, p_i) - d(a_i, n_i) + m\big)$$

损失非零的三元组（即 $d(a,p) + m > d(a,n)$）称为"违反约束的三元组"，是梯度来源；满足约束的三元组损失为 $0$，不产生梯度。

### 4. 关键设计

**(1) Margin $m$ 的作用。** 没有 margin 时损失为 $\max(0, d(a,p) - d(a,n))$，模型只要让 $d(a,p) < d(a,n)$ 即可，最优解可能是所有嵌入塌缩到无穷小邻域。margin 强制类间距离比类内距离至少大 $m$，避免塌缩并提供安全间隔。

**(2) 嵌入归一化。** FaceNet 在输出前做 L2 归一化 $f(x) / \|f(x)\|_2$，把嵌入约束到单位超球面。此时 $d(x, y) \in [0, 2]$，$m = 0.2$ 是相对球面尺度的合理选择，避免嵌入模长爆炸。

**(3) 三元组挖掘（mining）。** 全部 $O(N^3)$ 三元组中大多数已满足约束（损失为 $0$），训练效率低。常用挖掘策略：

- **Easy triplets**：$d(a,p) + m < d(a,n)$，损失为 $0$，无信息量。
- **Hard triplets**：$d(a,n) < d(a,p)$，负样本比正样本更近，最难学。
- **Semi-hard triplets**：$d(a,p) < d(a,n) < d(a,p) + m$，负样本在 margin 内，FaceNet 推荐使用。

纯 hard mining 易导致训练不稳定（梯度方向冲突），semi-hard 在 batch 内挑选既有信息量又不过度激进的三元组。

**(4) Batch-all 与 Batch-hard。** 在大小为 $B$ 的 batch 中，可形成 $O(B^2)$ 个 (a,p) 对、$O(B^3)$ 个三元组。Batch-all 对所有非零损失三元组取均值，batch-hard 对每个锚点只取最难的正样本与最难的负样本。后者由 [In Defense of the Triplet Loss for Person Re-Identification](https://arxiv.org/abs/1703.07737) 推广，效果优于 batch-all。

### 5. 复杂度与显存

以 $B = 64$、$D = 128$ 为例：嵌入张量 $B \times D = 8192$ 浮点数，fp32 占 $32\,\text{KB}$，可忽略。Batch-all 三元组数为 $O(B^3) = 2.6 \times 10^5$，距离矩阵 $B \times B$ 显存 $16\,\text{KB}$，对硬件几乎无压力。Triplet Loss 的瓶颈不在显存，而在挖掘策略与训练稳定性。

### 6. 实现要点

(1) 距离计算使用 `(a - n).norm(p=2, dim=-1)` 而非 `.pow(2).sum().sqrt()`，前者数值稳定且自动处理梯度；后者在距离接近 $0$ 时梯度发散。

(2) batch 内 mining 时先一次性算出 pairwise 距离矩阵 $D_{ij} = \|f_i - f_j\|_2$，再用 mask 标记同类/异类位置，避免显式三重循环。

(3) `torch.clamp(diff, min=0)` 与 `F.relu(diff)` 等价，且在 $\text{diff} = 0$ 处梯度为 $0$（避免无效更新）。

(4) 训练前期建议使用 semi-hard mining，进入后期可逐步过渡到 hard mining，让模型先学到粗糙边界再细化。

(5) 监控指标包括 valid triplet 比例（损失非零的三元组占比）：若该比例快速降为 $0$，说明 mining 策略过软或学习率过大。

### 7. 与相关方法对比

| 损失 | 元数 | margin | 典型应用 |
|---|---|---|---|
| Contrastive Loss | 2 | 有 | Siamese 网络 |
| Triplet Loss | 3 | 有 | 人脸识别 |
| N-pair Loss | $N+2$ | 无 | 度量学习 |
| Center Loss | 全类 | 无 | 人脸识别 |

### 8. 主要扩展方向

- [In Defense of the Triplet Loss for Person Re-Identification](https://arxiv.org/abs/1703.07737)：系统比较 Triplet 与 Softmax 在 ReID 上的表现，提出 batch-hard mining。
- [Sampling Matters in Deep Embedding Learning](https://arxiv.org/abs/1706.07567)：分析样本采样对 Triplet Loss 的影响，提出距离加权采样。
- [SphereFace: Deep Hypersphere Embedding for Face Recognition](https://arxiv.org/abs/1704.08063)：将 Triplet 思想引入 softmax 分类头，加入角度 margin。
- [ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698)：在角度空间施加 additive margin，结合分类与度量学习。


---

## 5. Top-k / Top-p Sampling

- 难度：MEDIUM
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/topk-sampling

### 题目描述

实现语言模型解码的 top-k / top-p（核）采样。

这些采样策略在采样前将词表过滤为高概率 token，在文本生成中平衡多样性和质量。

**签名:** `sample_top_k_top_p(logits, top_k=0, top_p=1.0, temperature=1.0) -> int`

**参数:**
- `logits` — 词表上的原始 logits (V,)
- `top_k` — 仅保留 top-k 个 token（0 = 禁用）
- `top_p` — 保留累积概率 <= p 的 token（1.0 = 禁用）
- `temperature` — 温度缩放

**返回:** 采样的 token 索引（整数）

**约束:**
- 先应用温度，再 top-k，再 top-p
- `top_k=1` 必须始终返回 argmax

**示例:**

```python
import torch
logits = torch.tensor([1.0, 5.0, 2.0, 0.5])
for _ in range(10):
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
top_k | int | 激活专家数
```

```output-schema
token | int | 采样得到的 token id；先做 top-k 截断，再做 top-p 截断，最后多项式采样
@expected | int / str | Case 1 显示采样到的 token id；Case 2 显示 100 次采样中 argmax 命中次数（验证截断后采样分布）
```

### 知识解析

## Top-k 与 Top-p 采样：核采样与截断采样

### 1. 提出背景

直接从 softmax 分布采样（即 ancestral sampling）在低温下退化为贪心解码，文本机械重复；在高温下又因长尾噪声 token 的存在产生不连贯输出。[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) 指出，预训练语言模型的输出分布常有「重尾」：单步中累计概率达 $0.99$ 的核 token 集合很小，而剩余 $0.01$ 的概率分布在数千个低概率 token 上，从中采样会显著降低生成质量。

解决方案是把采样集合限制在「可信」的高概率 token 上：top-k 取概率前 $k$ 大，top-p（核采样）取累计概率达 $p$ 的最小集合。

### 2. 核心思想

记词表 $V$，模型输出 logits $z \in \mathbb{R}^V$，温度 $T$ 后的概率：

$$P_T(y_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

top-k 把候选集合限制为：

$$\mathcal{S}_k = \arg\!\text{topk}_{i}\; P_T(y_i),\quad |\mathcal{S}_k| = k$$

top-p（nucleus）选择最小集合 $\mathcal{S}_p$ 使得：

$$\sum_{i \in \mathcal{S}_p} P_T(y_i) \ge p$$

在两者之外的 token 概率置零，归一化后采样。核心区别：top-k 固定候选数，top-p 自适应候选数。

### 3. 数学定义与流程

完整管线：温度 → top-k → top-p → softmax → 多项分布采样。

(1) 温度缩放：

$$\tilde z = z / T$$

(2) top-k 截断：按 $\tilde z$ 取前 $k$ 大，记阈值为 $\tau_k = \tilde z_{(k)}$（第 $k$ 大），把所有 $\tilde z_i < \tau_k$ 置为 $-\infty$。

(3) top-p 截断：按 $\tilde z$ 降序排序得到 $\tilde z_{(1)} \ge \cdots \ge \tilde z_{(V)}$，依次累加 softmax 概率直到累积达 $p$，把超出的部分置为 $-\infty$。

(4) 重新 softmax 得到合法分布，从 `multinomial` 采样。

复杂度：$O(V \log V)$（排序）或 $O(V \log k)$（partial sort）。在 $V = 10^5$ 的 LLM 词表上，单步约 $10^6$ 比较，毫秒级。

### 4. 关键设计

(1) **顺序：温度先于 top-k/p**。温度改变分布形状，从而改变核大小；若先做 top-p 再缩放温度，被裁掉的尾部 token 不再有机会重新进入候选。

(2) **top-k 与 top-p 可联合使用**。常见配置 $k = 50$、$p = 0.95$、$T = 0.8$：先以 $k$ 砍掉极长尾，再以 $p$ 自适应收紧。两者顺序无关紧要——top-k 单调地缩小候选集，后续 top-p 在更小的集合上仍能正常工作。

(3) **`sorted_mask[..., 0] = False`**。即使第一个 token 概率已超 $p$，也必须保留它，否则候选集合为空，无法采样。这是 Hugging Face transformers 中 `top_p` 实现的经典补丁。

(4) **温度 → 0 的极限**。$T \to 0$ 时 softmax 退化为 argmax，等同于贪心解码；$T \to \infty$ 时退化为均匀分布。`top_k = 1` 在任何温度下都强制返回 argmax，应作为单元测试用例。

### 5. 复杂度与吞吐

每步采样总开销：

$$T_\text{sample} = T_\text{softmax} + T_\text{sort} + T_\text{multinomial}$$

GPU 上 $V = 10^5$、batch=1 的整套采样约 $0.05\,\text{ms}$；相较于一次大模型 forward（$30\,\text{ms}$ 量级），开销可忽略。

### 6. 在解码中的使用

(1) **创意文本生成**（故事、对话）：$T = 0.7$–$1.0$，$p = 0.9$–$0.95$。

(2) **代码与数学**：$T = 0.2$–$0.5$，$p = 0.95$ 或纯贪心。

(3) **思维链推理**：[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) 用 $T = 0.7$ 多次采样、投票聚合。

(4) **多样化候选**：beam search 取确定性 Top-K，但同质化严重；top-p 采样 + 多次重启获得更高多样性。

### 7. 与其它采样策略的对比

| 策略 | 候选集合 | 多样性 | 重复率 |
|---|---|---|---|
| Greedy | 1 | 极低 | 高 |
| Beam Search | $k$（确定） | 低 | 中 |
| Pure Sampling | $V$ | 极高 | 低（但易乱） |
| Top-k | 固定 $k$ | 中 | 中 |
| Top-p（nucleus） | 自适应 | 中-高 | 低 |
| Typical Sampling | 信息量截断 | 中 | 低 |
| Min-p | 相对阈值 | 中-高 | 低 |

Typical Sampling 见 [Locally Typical Sampling](https://arxiv.org/abs/2202.00666)；Min-p 见 [Min P Sampling: Balancing Creativity and Coherence at High Temperature](https://arxiv.org/abs/2407.01082)。

### 8. 实现要点

(1) `torch.where(logits < thresh, -inf, logits)` 需要 `thresh` 形状能广播到 `logits`，取 `top_k` 第 $k$ 大时用 `v[..., -1:]` 保留维度。

(2) top-p 实现要先排序再 cumsum，cumsum 后用 `cum - probs > top_p` 计算掩码：这等价于「累积概率减去自身后仍超过 $p$」，恰好保留刚跨过阈值的那一个 token。

(3) `scatter_(-1, sorted_idx, sorted_mask)` 把排序坐标系的掩码还原到原始坐标系；忘记 scatter 会让掩码作用在错误位置。

(4) 采样应使用 `torch.multinomial(probs, 1)` 而非 `argmax(probs)`，否则 top-p 等同于贪心。

(5) `temperature = 0` 会触发除零；实现中应特判为 argmax。

(6) 批量解码时不同样本的有效候选集合大小不同，但 `multinomial` 接收的 `probs` 必须是合法概率分布；置 $-\infty$ 后 softmax 自动得到 0 概率，无需额外归一化。

### 9. 主要扩展方向

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) 系统化分析重复退化并提出 nucleus sampling。
- [Locally Typical Sampling](https://arxiv.org/abs/2202.00666) 基于条件熵选择候选，更贴近自然语言的「典型性」。
- [Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity](https://arxiv.org/abs/2007.14966) 在线动态调整温度以维持目标困惑度。
- [Contrastive Decoding: Open-ended Text Generation as Optimization](https://arxiv.org/abs/2210.15097) 用大小模型的 logits 差分抑制不自然 token。

top-k 与 top-p 是当代 LLM 推理服务的默认采样组合，理解其顺序与边界条件是控制生成质量与多样性的基础。

---

## 6. Token 准确率

- 难度：EASY
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/token-accuracy

### 题目描述

计算 Token 级别的准确率。

**签名:** `token_accuracy(logits, targets, ignore_index=-100) -> float`

**参数:**
- `logits` — 模型输出 (B, S, V)
- `targets` — 目标 token ID (B, S)
- `ignore_index` — 忽略的 token ID

**返回:** 准确率（0 到 1）

**约束:**
- 忽略 targets 中值为 ignore_index 的位置
- 使用 argmax 获取预测

**示例:**

```python
import torch

logits = torch.tensor([[[10., 1., 1.], [1., 10., 1.]]])
targets = torch.tensor([[0, 1]])

acc = token_accuracy(logits, targets)
# acc = 1.0（全部正确）
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
targets | torch.Tensor | 目标 id 张量
```

```output-schema
acc | torch.Tensor | 标量 token-level 准确率；correct / total（忽略 ignore_index）
```

### 知识解析

## Token 准确率

### 1. 提出背景

语言模型训练的损失是 token 级交叉熵，但损失值的绝对大小并不直观：交叉熵 $2.5$ 与 $3.0$ 的差距在不同词表大小下含义不同。Token Accuracy 提供一个直观的、与词表无关的训练监控指标，回答"在所有需要预测的位置上，argmax 与真实 token 一致的比例是多少"。

该指标在以下场景尤为重要：(1) 训练初期判断模型是否在学习（accuracy 从随机水平 $1/V$ 开始上升）；(2) SFT / 微调时监控数据拟合程度；(3) 不同实验间快速横向比较，避免被 loss 的尺度差异迷惑。

### 2. 核心思想

Token Accuracy 是序列建模任务下的离散预测精度，定义为：在所有"有效"位置（非 padding、非 ignore）中，模型 argmax 预测与目标 token 严格相等的比例。形式化：

$$\text{Acc} = \frac{\sum_{i, t} \mathbb{1}[\arg\max_v z_{i,t,v} = y_{i,t}] \cdot m_{i,t}}{\sum_{i, t} m_{i,t}}$$

其中 $m_{i,t} \in \{0, 1\}$ 是有效掩码，$(i, t)$ 遍历 batch 与序列位置。

与 cross-entropy 不同，Token Accuracy 是离散的、非凸的、不可微的，不能直接作为训练目标，只用作监控指标。

### 3. 数学定义

给定 logits $z \in \mathbb{R}^{B \times S \times V}$、目标 token 张量 $y \in \{0, \dots, V-1\}^{B \times S}$、忽略索引 $\iota$（典型值 $-100$）。

**步骤 1：取预测。**

$$\hat{y}_{i,t} = \arg\max_v z_{i,t,v}$$

**步骤 2：构造有效掩码。**

$$m_{i,t} = \mathbb{1}[y_{i,t} \ne \iota]$$

**步骤 3：计算正确数与总数。**

$$N_\text{correct} = \sum_{i,t} \mathbb{1}[\hat{y}_{i,t} = y_{i,t}] \cdot m_{i,t},\qquad N_\text{total} = \sum_{i,t} m_{i,t}$$

**步骤 4：取比值。**

$$\text{Acc} = \frac{N_\text{correct}}{\max(N_\text{total}, 1)}$$

复杂度 $O(BSV)$（主项为 argmax）；显存复用 logits，无额外大张量。

### 4. 关键设计

**(1) 忽略掩码的必要性。** SFT 数据中常用 padding token 把样本对齐到统一长度，并把 prompt 部分目标置为 $-100$（仅在 completion 上计算损失）。若不屏蔽，accuracy 会被 padding 上的"虚假正确"严重稀释。例如 batch 平均序列有效长度 $200$、padding $300$，未屏蔽时 padding 上的正确预测可能占比超 $60\%$，accuracy 失真。

**(2) argmax 与采样的对应。** 训练监控用 argmax，体现"贪婪解码"下模型在每个位置选择的 token 是否正确。这与推理时的 nucleus sampling、temperature sampling 不直接对应，但能反映底层概率分布的尖锐性与正确性。

**(3) 与 cross-entropy 的关系。** 二者在极限下一致：模型完美时 CE $\to 0$、Acc $\to 1$；模型随机时 CE $\to \log V$、Acc $\to 1/V$。但中间状态二者不严格对齐：例如模型对正确类输出 $0.6$、对错误类某一项输出 $0.3$，CE 较高但 Acc = 1；反之模型对正确类输出 $0.4$、对错误类输出 $0.5$，CE 较低但 Acc = 0。

**(4) Top-$k$ 扩展。** 严格匹配（Top-1）外，可放宽为 Top-$k$ accuracy：预测概率前 $k$ 中包含正确 token 即视为正确。这在大词表场景（$V = 50000$）下提供更细粒度的"接近正确"信号。

### 5. 在不同任务中的解读

**预训练语料：** Token Accuracy 通常在 $40\% \sim 60\%$ 区间（Llama-2 在 C4 上的趋近值约 $55\%$）。这一数值取决于语料的可预测性：代码 token 的 accuracy 通常高于自然语言，因为代码语法约束更强。

**SFT 训练：** 高质量指令数据下 accuracy 可达 $70\% \sim 85\%$，反映模型对训练数据的拟合。$> 95\%$ 通常意味着过拟合。

**RLHF：** policy model 的 token accuracy 通常下降（因 KL 约束允许偏离），不再是关键监控指标。

### 6. 实现要点

(1) `preds = logits.argmax(dim=-1)` 返回 $\{0, \dots, V-1\}^{B \times S}$，与 targets 形状一致后可直接 `==` 比较。

(2) 掩码使用 `mask = (targets != ignore_index)`，分子 `((preds == targets) & mask).sum()` 注意位运算优先级，必要时加括号。

(3) 分母用 `mask.sum().clamp(min=1)` 防止全 padding batch 导致除零。

(4) 多 GPU 训练时需要 all-reduce $N_\text{correct}$ 与 $N_\text{total}$ 后再做除法，而非各卡分别算 accuracy 再平均，否则有效长度差异会引入偏差。

(5) Causal LM 中 targets 与 logits 通常错位一个位置：`logits[:, :-1]` 对应 `targets[:, 1:]`，实现时需保持对齐。

### 7. 与相关指标对比

| 指标 | 输入 | 离散 / 连续 | 取值范围 |
|---|---|---|---|
| Token Accuracy | logits + targets | 离散 | $[0, 1]$ |
| Cross-Entropy | logits + targets | 连续 | $[0, \infty)$ |
| Perplexity | logits + targets | 连续 | $[1, \infty)$ |
| Top-$k$ Accuracy | logits + targets | 离散 | $[0, 1]$ |

### 8. 实践注意

监控 Token Accuracy 时建议同时输出 valid token 数：若有效 token 数量过少（如 $< 100$），accuracy 数值波动剧烈，单步监控意义不大；可在 $\ge 10^4$ 有效 token 上做滑动平均。配合 cross-entropy 一同使用：CE 反映概率分布质量，Accuracy 反映 argmax 决策质量，二者互补。


---

## 7. Tensor Parallel MLP

- 难度：HARD
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/tensor-parallel

### 题目描述

实现 Megatron 风格的张量并行 MLP。

张量并行将 MLP 权重矩阵分片到各设备。第一层（上投影）是列并行：每个分片计算隐藏维度的一个切片。第二层（下投影）是行并行：每个分片接收输入的一个切片并产生完整输出，然后求和（all-reduce）。

**签名:** `TensorParallelMLP(d_model, d_ff, world_size)`（nn.Module）

**参数:**
- `d_model` — 输入/输出维度
- `d_ff` — 隐藏维度（可被 world_size 整除）
- `world_size` — 虚拟分片数

**前向:** `forward(x) -> Tensor`，x 形状 `(B, d_model)`

**约束:** 将分片权重存为 `nn.ParameterList`。前向传播必须模拟列并行 + 行并行 + all-reduce。结果必须与带 GELU 激活的标准 `d_model -> d_ff -> d_model` MLP 一致。

**示例:**

```python
import torch
import torch.nn as nn
model = TensorParallelMLP(16, 32, world_size=2)
x = torch.randn(4, 16)
out = model(x)
# result shape: torch.Size([4, 16])
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
x | torch.Tensor | 输入张量 x
d_ff | int | 前馈维度
world_size | int | 参数 world_size
```

```output-schema
out | torch.Tensor | TP MLP 输出，形状同输入；按列拆分 → 按行合并
```

### 知识解析

## Tensor Parallel：张量并行 MLP

### 1. 提出背景

Transformer block 的 FFN（MLP）通常占总参数量的 $2/3$。以 $d_\text{model} = 12288$、$d_\text{ff} = 4 d_\text{model} = 49152$（GPT-3 175B 的隐藏维度）为例，单个 MLP 的两个权重矩阵共 $2 \times 12288 \times 49152 \approx 1.2 \times 10^9$ 参数，bf16 占 $2.4\,\text{GB}$。

参数本身放得下，但 forward / backward 中产生的中间激活 $h \in \mathbb{R}^{B \times S \times d_\text{ff}}$ 会随 batch 与序列长度膨胀，单卡难以承载。同时单卡 GEMM 的计算吞吐成为瓶颈，难以充分利用多卡算力。

Tensor Parallel 把 MLP 的两个权重矩阵切到多张卡上，让计算和激活同时分担。

### 2. 核心思想

该方法由 [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) 提出。核心思想：

> 利用矩阵乘的分块性质，把第一层做**列切分**、第二层做**行切分**，使得整个 MLP 只需要一次 AllReduce 通信。

更具体地，先把 $W_1$ 沿输出维（列）切成 $N$ 份，每张卡独立计算自己负责的隐藏维切片；再把 $W_2$ 沿输入维（行）切成 $N$ 份，每张卡用自己的隐藏切片乘以本地 $W_2$，得到一份「部分和」，最后 AllReduce 求总和。

### 3. 数学定义

标准 MLP：

$$h = \sigma(x W_1),\qquad y = h W_2$$

其中 $x \in \mathbb{R}^{B \times d_\text{model}}$、$W_1 \in \mathbb{R}^{d_\text{model} \times d_\text{ff}}$、$W_2 \in \mathbb{R}^{d_\text{ff} \times d_\text{model}}$，$\sigma$ 为 GELU。

**列切分** $W_1 = [W_1^{(1)}\,|\,W_1^{(2)}\,|\,\cdots\,|\,W_1^{(N)}]$，每个 $W_1^{(i)} \in \mathbb{R}^{d_\text{model} \times d_\text{ff} / N}$。第 $i$ 张卡计算：

$$h^{(i)} = \sigma(x W_1^{(i)}) \in \mathbb{R}^{B \times d_\text{ff} / N}$$

注意激活函数必须**逐元素**，否则切片后的 $\sigma$ 与整体 $\sigma$ 不等价。

**行切分** $W_2 = \begin{bmatrix} W_2^{(1)} \\ W_2^{(2)} \\ \vdots \\ W_2^{(N)} \end{bmatrix}$，每个 $W_2^{(i)} \in \mathbb{R}^{d_\text{ff} / N \times d_\text{model}}$。第 $i$ 张卡计算：

$$y^{(i)} = h^{(i)} W_2^{(i)} \in \mathbb{R}^{B \times d_\text{model}}$$

所有卡的 $y^{(i)}$ 求和即整体输出：

$$y = \sum_{i=1}^{N} y^{(i)} = \text{AllReduce}(y^{(i)})$$

### 4. 关键设计

**(1) 为何「列切 + 行切」组合。**

仅列切分的 MLP 在第二层会需要 AllGather 中间激活 $h$（巨大），通信代价高；仅行切分需要在第一层 AllReduce 输入 $x W_1$（同样巨大）。列+行的组合把通信推迟到末端的 $y$ 上，仅一份 $B \times d_\text{model}$ 大小，通信量与序列长度成正比但不与 $d_\text{ff}$ 成正比。

**(2) GELU 必须逐元素。**

若使用 GLU 类激活（如 SwiGLU），需要把两个分支（gate 与 value）一起列切，保持每个切片内部完成 gate 乘法，再进入下一层行切分。

**(3) AllReduce 的同步性。**

反向时同样需要一次 AllReduce 把 $\partial \mathcal{L} / \partial x$ 各分片求和。Megatron 在前向使用 `g` 函数（identity in forward, AllReduce in backward），后向使用 `f` 函数（AllReduce in forward, identity in backward），通过两个对称算子完成通信。

**(4) 单机模拟实现。**

本题在单进程中模拟：把 $N$ 个 shard 存在 `nn.ParameterList` 里，前向逐 shard 计算 $\sigma(x W_1^{(i)}) W_2^{(i)}$ 后累加。逻辑上等价于：

$$y = \sum_{i=1}^{N} \sigma(x W_1^{(i)}) W_2^{(i)} = \sigma(x [W_1^{(1)} | \cdots | W_1^{(N)}]) \begin{bmatrix} W_2^{(1)} \\ \vdots \\ W_2^{(N)} \end{bmatrix}$$

与未切分版本数值一致。

### 5. 通信与计算收益

以 $N$ 张卡为例：

- 参数：每卡 $W_1^{(i)}, W_2^{(i)}$ 共 $2 d_\text{model} d_\text{ff} / N$ 参数；
- 激活：每卡 $h^{(i)} \in \mathbb{R}^{B \times d_\text{ff} / N}$，激活内存为原 $1/N$；
- 通信：每次 MLP 一次 AllReduce $y$（大小 $B \cdot d_\text{model}$），反向再一次。

以 GPT-3 175B 为例，TP 度数 $N = 8$ 时单卡 MLP 参数约 $150\,\text{M}$，激活内存降至 $1/8$，吞吐近似线性。

### 6. 与其它并行的对比

| 并行类型 | 切分对象 | 通信粒度 | 适用规模 |
|---|---|---|---|
| Data Parallel | 数据 | 梯度 AllReduce | 中小模型 |
| Tensor Parallel | 张量（权重 + 激活） | 层内 AllReduce | 单 block 过大 |
| Pipeline Parallel | 层 | 层间激活 P2P | 深网络 |
| FSDP / ZeRO-3 | 参数 + 状态 | AllGather + ReduceScatter | 超大模型 |

现代大模型训练（GPT-4、PaLM、LLaMA-3）采用 3D 并行：TP + PP + DP/FSDP。

### 7. 实现要点

(1) Attention 的 TP 与 MLP 类似：$W_Q, W_K, W_V$ 按 head 维列切分，每卡负责若干 head；$W_O$ 行切分，输出 AllReduce。head 数必须能被 $N$ 整除。

(2) 初始化要按 fan-in 调整：$W_1^{(i)} \sim \mathcal{N}(0, 1/d_\text{model})$、$W_2^{(i)} \sim \mathcal{N}(0, 1/(d_\text{ff}/N) \cdot 1/N)$，让累加后的 $y$ 方差与全连接版本一致。

(3) `d_ff` 必须可被 `world_size` 整除，否则切片不均；实际框架会在导入权重时报错。

(4) Dropout 必须在 AllReduce **之后**做，否则各卡 dropout mask 不一致，求和后失去意义；同理 LayerNorm 的 affine 仅作用于全连接输出端。

(5) 与 FSDP 联用时，TP 在层内分担计算，FSDP 在层间分担参数存储；二者协同需要让 FSDP 看到的「参数」是 TP 切分后的本地分片。

### 8. 主要扩展方向

- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)：TP 原始论文，覆盖 MLP 与 Attention 的切分。
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)：在 TP 基础上引入 Sequence Parallel，进一步切分 LayerNorm 的激活。
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)：3D 并行系统化讨论。
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)：在 TPU Pod 上对 540B 模型的并行策略。

Tensor Parallel 是训练百亿参数以上模型的必备技术，与 Pipeline Parallel、FSDP 一起构成大模型训练的并行三件套。


---

## 8. Temperature Scaling

- 难度：EASY
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/temperature-scaling

### 题目描述

实现温度缩放。

通过调整 logits 的分布锐度来控制生成多样性。

**签名:** `temperature_scale(logits, temperature=1.0) -> Tensor`

**参数:**
- `logits` — 模型输出 logits (*, V)
- `temperature` — 温度参数（正数）

**返回:** 缩放后的概率分布

**约束:**
- 输出为有效概率分布
- temperature < 1 更尖锐，> 1 更平滑

**示例:**

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.1])

# 温度=1.0（标准 softmax）
probs = temperature_scale(logits, temperature=1.0)
# tensor([0.6590, 0.2424, 0.0986])

# 温度=0.1（更尖锐）
probs = temperature_scale(logits, temperature=0.1)
# 接近 one-hot: tensor([1.0, 0.0, 0.0])
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
temperature | float | 温度系数
```

```output-schema
probs | torch.Tensor | 温度缩放后的概率分布；softmax(logits / temperature)
```

### 知识解析

## 温度缩放：分布锐度的连续旋钮

### 1. 提出背景

LLM 输出层产生 logits $z \in \mathbb{R}^V$，经 softmax 得到概率分布。原始 softmax 的「锐度」由 logits 的方差决定：训练目标驱使模型把正确 token 的 logit 拉高，使分布趋向 one-hot。在生成阶段直接采样会导致输出过度自信、缺乏多样性。

温度参数 $T$ 提供一个统一旋钮：把所有 logits 等比例缩放后再 softmax，使整个分布的锐度连续可调，而不改变 token 之间的相对排序。形式化地：

$$P_T(y_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

[On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) 把温度缩放作为分类网络的事后校准方法，通过在验证集上求一个最优 $T^\star$，使模型置信度与真实准确率对齐。在生成场景下，温度则被用作可调超参数而非学习量。

### 2. 核心思想

记两个 token 的 logits 差为 $\Delta z = z_i - z_j$，softmax 比率为：

$$\frac{P_T(y_i)}{P_T(y_j)} = \exp(\Delta z / T)$$

$T$ 控制 logits 差被放大或压缩的倍率：$T < 1$ 放大差距、分布变锐；$T > 1$ 压缩差距、分布变平。极限上：

$$T \to 0:\quad P_T \to \text{argmax};\qquad T \to \infty:\quad P_T \to \text{Uniform}$$

温度缩放是 softmax 唯一的 monotone、order-preserving、scale-equivariant 变换族。

### 3. 数学定义

定义温度缩放函数 $\tau_T: \mathbb{R}^V \to \Delta^V$：

$$\tau_T(z)_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

性质：

(1) $\tau_1(z)$ 等于普通 softmax。

(2) $\arg\max \tau_T(z) = \arg\max z$，与 $T$ 无关。

(3) 熵 $H(\tau_T(z))$ 关于 $T$ 单调递增：低温熵小（分布尖锐），高温熵大（分布平滑）。

(4) KL 散度：$\text{KL}(\tau_{T_1} \| \tau_{T_2})$ 在 $T_1 \ne T_2$ 时严格大于 0；$T$ 是分布族中的可识别参数。

### 4. 关键设计

(1) **数值稳定性**。$T$ 过小会让 $z/T$ 越过 FP16 上界 ($\approx 65504$)。常见做法是先做 log-sum-exp 稳定化：

$$P_T(y_i) = \exp\!\left(\frac{z_i - z_\text{max}}{T}\right) \Big/ \sum_j \exp\!\left(\frac{z_j - z_\text{max}}{T}\right)$$

PyTorch 的 `torch.softmax` 内部已做此优化。

(2) **温度 vs Logit Scaling**。logits 直接乘 $1/T$ 与「温度参数化」数学等价；区别在语义：温度突出「采样多样性」语义，logit scale 用于校准时更自然。

(3) **温度与 top-p / top-k 的交互**。先做温度缩放再 top-p 截断，得到的核大小依赖 $T$：低温时核小（少量高概率 token），高温时核大。若顺序颠倒（先 top-p 再温度），核大小固定，温度仅影响核内分布。建议固定顺序：温度先于截断。

(4) **学习型温度（calibration）**。在分类任务中，$T^\star$ 通过最小化验证集 NLL 求解：

$$T^\star = \underset{T > 0}{\arg\min}\; -\frac{1}{N} \sum_n \log \tau_T(z_n)_{y_n}$$

实证上单参数即可显著降低期望校准误差（ECE）。

### 5. 与熵的关系

记 logits 间方差为 $\sigma^2$，对小幅扰动作 Taylor 近似：

$$H(\tau_T(z)) \approx \log V - \frac{\sigma^2}{2 T^2}$$

由此可见，提高 $T$ 直接降低 logits 方差对熵的抑制项，使分布更接近均匀。该公式解释了为什么 $T = 0.7$ 与 $T = 1.0$ 在生成多样性上的差异显著大于 $T = 1.0$ 与 $T = 1.3$。

### 6. 在生成中的使用

(1) **代码 / 数学**：$T = 0$–$0.3$，倾向确定性输出。

(2) **创意文本**：$T = 0.7$–$1.0$，多样性与连贯性平衡。

(3) **头脑风暴 / 探索**：$T = 1.0$–$1.5$，候选更广。

(4) **思维链多采样投票**（Self-Consistency）：$T = 0.7$，多次采样后取众数。

(5) **强化学习 rollout**：$T$ 作为 exploration 与 exploitation 的平衡参数。

### 7. 与相关概念的对比

| 概念 | 控制对象 | 是否改变排序 | 典型用途 |
|---|---|---|---|
| Temperature | softmax 锐度 | 否 | 生成多样性 |
| Top-k | 候选集合大小 | 否 | 截尾噪声 |
| Top-p | 累计概率阈值 | 否 | 自适应截尾 |
| Repetition Penalty | 已出现 token 概率 | 是 | 抑制重复 |
| Logit Bias | 指定 token 偏移 | 是 | 强制/抑制 |

### 8. 实现要点

(1) `temperature = 0` 不能直接代入除法；应特判为 `argmax`。

(2) 温度应作用于 logits 而非概率：`softmax(logits / T)` 与 `softmax(logits) ** (1/T)` 在归一化前数值一致，但前者效率更高且数值更稳。

(3) 与 top-k/top-p 联用时，固定执行顺序：温度 → top-k → top-p → softmax → multinomial。

(4) 在 mini-batch 中允许每条样本使用不同温度时，应将 `temperature` 设为形状可广播的张量，按 sample 维做 elementwise 除法。

(5) FP16 推理下 $z_i / T$ 若超出 65504 会溢出；可在缩放前做 logit clipping（如 $|z| \le 30$），或在 FP32 中完成 softmax 计算。

(6) 温度仅在采样路径生效；评估困惑度时应保持 $T = 1$，否则报告值会与教科书定义不一致。

### 9. 主要扩展方向

- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) 把温度缩放确立为模型校准的标准事后方法。
- [Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity](https://arxiv.org/abs/2007.14966) 在线动态调整温度，使解码困惑度落在用户指定目标。
- [Contextual Temperature for Language Modeling](https://arxiv.org/abs/2012.13575) 让温度成为依赖上下文的可学习函数。
- [Locally Typical Sampling](https://arxiv.org/abs/2202.00666) 用条件熵替代固定温度，控制每步的「信息量」。

温度缩放是生成模型采样配方中最基础也最常被误用的旋钮；理解它与 top-k、top-p 的顺序关系，是调出稳定生成行为的前提。

---

## 9. Tanh 激活函数

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/tanh-activation

### 题目描述

实现 Tanh 激活函数。

Tanh 将输入映射到 (-1, 1) 区间，是零中心化的激活函数。

**签名:** `my_tanh(x) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量

**返回:** 逐元素 Tanh 激活

**约束:**
- `tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))`
- 必须支持梯度流

**示例:**

```python
import torch

x = torch.tensor([-1.0, 0.0, 1.0])
result = my_tanh(x)
# result ≈ tensor([-0.7616, 0.0000, 0.7616])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | Tanh 输出，形状同输入；值域 (-1, 1)
```

### 知识解析

## Tanh 激活函数

### 1. 提出背景

早期神经网络隐藏层常用 Sigmoid，但其输出范围 $(0, 1)$ 非零中心，导致 SGD 更新方向偏置：所有偏导符号相同的样本会使权重沿固定方向漂移，收敛缓慢。Tanh 通过将输出范围调整为 $(-1, 1)$、关于原点对称，缓解了这一问题，在 1990 年代成为多层感知机与 RNN 的标准隐藏层激活。

形式化地：

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} = \frac{1 - e^{-2x}}{1 + e^{-2x}}$$

$\tanh(0) = 0$、$\tanh(+\infty) = 1$、$\tanh(-\infty) = -1$。这一性质让 Tanh 在 LSTM 候选状态、GAN 输出层、归一化值域等场景仍被广泛使用。

### 2. 核心性质

**(1) 零中心化输出。**

$\tanh$ 输出关于原点对称，$\mathbb{E}[\tanh(x)] \approx 0$ 当 $x \sim \mathcal{N}(0, \sigma^2)$ 时近似成立。零中心化使后续层的输入均值接近 0，减少 SGD 中"梯度方向偏置"问题，相对 Sigmoid 加速收敛。

**(2) 与 Sigmoid 的关系。**

$$\tanh(x) = 2\sigma(2x) - 1$$

形式上 Tanh 是 Sigmoid 的"放大+平移"，二者表达力等价；区别仅在输出值域与梯度幅值。

**(3) 导数。**

$$\frac{d}{dx}\tanh(x) = 1 - \tanh^2(x)$$

最大值 $1$ 在 $x = 0$ 处取得，是 Sigmoid 最大梯度 $0.25$ 的 $4$ 倍，在浅层网络中可加速训练；但 $|x|$ 较大时仍饱和至 $0$，深层仍存在梯度消失。

### 3. 数学定义

对输入张量 $X$：

$$Y_{ij} = \tanh(X_{ij}) = \frac{e^{X_{ij}} - e^{-X_{ij}}}{e^{X_{ij}} + e^{-X_{ij}}}$$

梯度：

$$\frac{\partial Y_{ij}}{\partial X_{ij}} = 1 - Y_{ij}^2$$

复杂度 $O(BSD)$ 的逐元素操作。计算上需要两次 $\exp$（或一次 $\exp$ + 代数变换），约 6 FLOPs/元素。

### 4. 关键设计

**(1) 数值稳定实现。**

直接套用 $(e^x - e^{-x})/(e^x + e^{-x})$ 在 $|x|$ 大时同时溢出 $e^x$ 与 $e^{-x}$。框架实现采用：

$$\tanh(x) = \text{sign}(x) \cdot \frac{1 - e^{-2|x|}}{1 + e^{-2|x|}}$$

只计算 $e^{-2|x|}$，恒在 $(0, 1]$ 范围内，无溢出风险。

**(2) 与 Sigmoid 协同使用。**

LSTM 单元结构中：

$$\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$$

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

$$h_t = o_t \odot \tanh(c_t)$$

Tanh 用于候选状态 $\tilde{c}_t$ 与隐藏输出 $h_t$，把状态值压在 $[-1, 1]$ 内防止累加发散；Sigmoid 用于三个门 $f_t, i_t, o_t$ 表示"通过率"。两种激活分工明确：Tanh 提供"内容"，Sigmoid 提供"开关"。

**(3) 输出层使用场景。**

GAN 的生成器输出层常用 Tanh，把像素映射到 $[-1, 1]$ 与训练数据归一化一致。回归到固定区间 $[-a, a]$ 的任务也可在最后一层用 $a \cdot \tanh$ 实现软约束。

### 5. 参数与复杂度

Tanh 不含可学习参数。每元素 FLOPs 约 6（两次 exp、一次减法、一次加法、一次除法），是 ReLU 的 $\sim 6 \times$。在 GPU 上 exp 由专用单元加速，实际 wall-clock 约慢 $1.5 \sim 2 \times$。对一个 $B = 32, S = 2048, d = 4096$ 的张量：

$$\text{FLOPs}_\text{tanh} \approx 6 BSd = 1.6 \times 10^9$$

相对前置矩阵乘法 $\sim 10^{12}$ 仍可忽略。

### 6. 梯度消失与替代

深层堆叠 Tanh 时梯度乘积衰减为 $\le 1^L = 1$（理论上界），但实际由于 $|x|$ 大时导数趋零，仍出现梯度消失。这一现象与 Sigmoid 同因不同形：导数在饱和区为 0。现代深度网络在隐藏层已基本用 ReLU/GELU 取代 Tanh，但在 RNN、强化学习中的策略网络、归一化输出仍保留使用。

### 7. 与其他激活的对比

| 激活 | 输出范围 | 零中心 | 最大导数 | 主要应用 |
|---|---|---|---|---|
| Sigmoid | $(0, 1)$ | 否 | $0.25$ | 门控、二分类输出 |
| Tanh | $(-1, 1)$ | 是 | $1$ | RNN 隐藏、GAN 输出 |
| ReLU | $[0, +\infty)$ | 否 | $1$（正区间常值） | CNN/Transformer 隐藏 |
| Softsign | $(-1, 1)$ | 是 | $1$（在 0 处） | 替代 Tanh |
| GELU | $\approx (-0.17, +\infty)$ | 接近 | $\to 1$ | Transformer 隐藏 |

### 8. 实现要点

(1) 使用 `torch.tanh(x)` 或 `F.tanh(x)`（后者已弃用，推荐前者）；自定义实现应采用数值稳定形式 $\text{sign}(x)\cdot(1 - e^{-2|x|})/(1 + e^{-2|x|})$。

(2) 反向传播时只需保存输出 $y = \tanh(x)$，梯度 $1 - y^2$ 可由输出本身计算，相比 ReLU（需要保存 $x$ 的符号）节省一份激活显存。

(3) 在 GAN 生成器中，最后一层用 Tanh 输出 $[-1, 1]$ 时，训练数据需做相应归一化 $(x - 0.5) / 0.5$，否则像素均值不匹配。

(4) 在策略梯度算法（PPO、SAC）中，连续动作空间常用 Tanh 把网络输出压缩到 $[-1, 1]$ 后再仿射到环境的动作范围；需要做 Jacobian 修正以保持概率密度正确。

(5) fp16 训练中 $|x| > 10$ 时 $\tanh(x)$ 与边界 $\pm 1$ 的差距小于 fp16 精度，无需进一步计算，可作为推理优化点。

### 9. 主要扩展方向

- [Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf)：Tanh 与 Sigmoid 在 LSTM 中的分工范式。
- [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555)：GRU 简化 LSTM 结构，Tanh 仍用于候选状态。
- [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434)：DCGAN 生成器输出层 Tanh 的标准实践。
- [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971)：DDPG 中 Tanh 用于动作压缩。
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)：通过架构搜索比较 Tanh 与 Swish 等新激活，量化二者差距。


---

## 10. SwiGLU Activation

- 难度：MEDIUM
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/swiglu

### 题目描述

实现 SwiGLU 门控激活函数。

SwiGLU 被 LLaMA、PaLM 等现代大语言模型用作 MLP 激活函数，用一个线性投影的 Swish 激活版本对另一个进行门控。

**签名:** `swiglu(x, W1, W2, Wgate) -> Tensor`

**参数:**
- `x` — 输入张量 `(B, d_model)`
- `W1` — 权重矩阵 `(d_model, d_ff)`
- `W2` — 输出投影 `(d_ff, d_model)`
- `Wgate` — 门控权重 `(d_model, d_ff)`

**返回:** 输出张量 `(B, d_model)`

**公式:** 隐藏状态 = `(x @ W1) * swish(x @ Wgate)`，输出 = `隐藏状态 @ W2`

**Swish:** `swish(z) = z * sigmoid(z)`

**示例:**

```python
import torch
B, d, d_ff = 2, 16, 32
x = torch.randn(B, d)
W1 = torch.randn(d, d_ff)
W2 = torch.randn(d_ff, d)
Wg = torch.randn(d, d_ff)
out = swiglu(x, W1, W2, Wg)
# result shape: torch.Size([2, 16])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
W1 | torch.Tensor | 参数 W1
W2 | torch.Tensor | 参数 W2
Wgate | torch.Tensor | 参数 Wgate
```

```output-schema
out | torch.Tensor | SwiGLU 输出，形状 (..., d_out)；SiLU(x·Wgate) · (x·W1) · W2
```

### 知识解析

## SwiGLU 门控前馈

### 1. 提出背景

Transformer 前馈层（FFN）的经典形式为：

$$\text{FFN}(x) = W_2\, \phi(W_1 x)$$

其中 $\phi$ 取 ReLU 或 GELU。这一结构对所有通道施加相同的非线性，缺乏对"是否激活"的显式建模。该问题最早在 [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083) 中由 GLU 解决，随后 [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 系统比较了 GeGLU、SwiGLU、ReGLU 等变体，发现 SwiGLU 在 T5 困惑度上稳定占优。LLaMA、PaLM、Mistral 等主流大模型已将 SwiGLU 作为默认 FFN 激活。

设 $d_\text{model} = 4096$、$d_\text{ff} = 11008$，标准 FFN 参数量为 $2 d_\text{model} d_\text{ff} \approx 9.0 \times 10^7$；SwiGLU 引入额外门控投影 $W_g$，参数量增至 $3 d_\text{model} d_\text{ff}$，但通过缩小 $d_\text{ff}$ 至 $\frac{2}{3}$ 原值即可保持总预算不变。

### 2. 核心思想

将 GLU 的 Sigmoid 门换成 Swish（SiLU）：

$$\text{Swish}(z) = z \cdot \sigma(z)$$

SwiGLU 由三个线性投影组成：

$$\text{SwiGLU}(x) = W_2\, \big(\text{Swish}(x W_g) \odot (x W_1)\big)$$

直觉上 $x W_1$ 提供线性"值"，$x W_g$ 经 Swish 后作为门控（取值范围 $\approx (-0.28, +\infty)$）。相比 Sigmoid 门只能在 $(0, 1)$ 内"软开关"，Swish 门允许负值与无界正值，门控信号本身保留了输入的方向与幅度信息，使梯度更易跨层传播。

### 3. 数学定义

对输入 $x \in \mathbb{R}^{B \times S \times d_\text{model}}$，三个权重矩阵：

$$W_1 \in \mathbb{R}^{d_\text{model} \times d_\text{ff}},\quad W_g \in \mathbb{R}^{d_\text{model} \times d_\text{ff}},\quad W_2 \in \mathbb{R}^{d_\text{ff} \times d_\text{model}}$$

前向：

$$u = x W_1,\quad v = x W_g,\quad h = \text{SiLU}(v) \odot u,\quad y = h W_2$$

其中 $\text{SiLU}(v) = v \cdot \sigma(v)$ 即 Swish。复杂度 $O(B S d_\text{model} d_\text{ff})$，主要由三次矩阵乘法主导。

### 4. 关键设计

**(1) Swish 优于 Sigmoid 与 GELU。**

Swish 在 $z$ 增大时趋近 $z$（保持原幅值），在 $z \to -\infty$ 时趋近 $0$（关闭通道），且最小值约 $-0.28$，允许少量负值穿透。原论文经验性发现 SwiGLU 在大多数下游任务上比 GeGLU、ReGLU 略胜一筹，差距虽小但稳定。

**(2) 三投影代替两投影。**

GLU 家族都引入额外的门控投影 $W_g$，参数量从 $2 d_\text{model} d_\text{ff}$ 增至 $3 d_\text{model} d_\text{ff}$。为保持总预算不变，工程实现把 $d_\text{ff}$ 调整为 $\frac{2}{3} \cdot 4 d_\text{model} \approx \frac{8}{3} d_\text{model}$。LLaMA-7B 取 $d_\text{ff} = 11008 \approx \frac{8}{3} \cdot 4096 \cdot \frac{1}{\text{round}}$，并将 $d_\text{ff}$ 对齐到 256 的倍数以友好硬件。

**(3) 偏置项的取舍。**

原始 [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 在投影中带偏置；LLaMA 系列出于参数预算与训练稳定性考虑去除所有 FFN 偏置，仅保留 $W_1, W_g, W_2$。这一去偏置实践已成为现代 LLM 的事实标准。

### 5. 参数与显存

对 LLaMA-7B 配置（$d_\text{model}=4096$、$d_\text{ff}=11008$）：

$$P_\text{SwiGLU FFN} = 3 \cdot 4096 \cdot 11008 \approx 1.35 \times 10^8 \text{ 参数/层}$$

$32$ 层总计 $\sim 4.3 \times 10^9$ 个 FFN 参数，约占整个 7B 模型 $60\%$ 以上。SwiGLU 的中间激活张量 $u, v, h$ 形状均为 $(B, S, d_\text{ff})$，相比标准 FFN 多一份激活；fp16 下 $B = 4, S = 2048, d_\text{ff} = 11008$ 单层多耗显存：

$$\Delta M = 4 \cdot 2048 \cdot 11008 \cdot 2\,\text{B} = 180\,\text{MB}$$

实际部署中通常用 activation checkpointing 重算 $v$ 节省显存。

### 6. 推理优化

推理时 $W_1$ 与 $W_g$ 可以合并为一个 $d_\text{model} \times 2 d_\text{ff}$ 的大矩阵，一次 matmul 算出 $[u, v]$，再切分。这一融合在 NVIDIA TensorRT-LLM、vLLM 等推理引擎中默认开启，减少一次 kernel launch 与一次内存读写：

$$[u, v] = x\, [W_1\ |\ W_g],\quad h = \text{SiLU}(v) \odot u$$

显存读写量从 $3$ 次降至 $2$ 次，端到端吞吐提升约 $5\% \sim 10\%$。

### 7. 与其他 FFN 变体的对比

| 变体 | 公式 | 投影数 | 代表模型 |
|---|---|---|---|
| ReLU FFN | $W_2\,\text{ReLU}(W_1 x)$ | 2 | 原始 Transformer |
| GELU FFN | $W_2\,\text{GELU}(W_1 x)$ | 2 | BERT、GPT-2 |
| GLU | $W_2\,(\sigma(W_g x) \odot W_1 x)$ | 3 | 卷积语言模型 |
| GeGLU | $W_2\,(\text{GELU}(W_g x) \odot W_1 x)$ | 3 | T5 v1.1 |
| SwiGLU | $W_2\,(\text{SiLU}(W_g x) \odot W_1 x)$ | 3 | LLaMA、PaLM、Mistral |

### 8. 实现要点

(1) 调用 `F.silu` 而非手写 `x * torch.sigmoid(x)`：前者在 fp16 下数值稳定且支持 in-place 优化。

(2) 张量并行场景下，$W_1, W_g$ 按列切分、$W_2$ 按行切分，与标准 FFN 相同；融合 $W_1$ 与 $W_g$ 后切分逻辑需保持成对，否则 SiLU 与 elementwise 乘法会跨卡通信。

(3) LoRA 适配 SwiGLU 时通常同时在 $W_1, W_g, W_2$ 上挂载低秩分支；仅适配其中一项会导致门控与值通道更新不平衡。

(4) FP8 训练中 SiLU 的负半轴梯度衰减易导致激活下溢；常在 SiLU 前做 RMSNorm 控制输入范围。

### 9. 主要扩展方向

- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)：将 SwiGLU + RMSNorm + RoPE 组合作为开源 LLM 范式。
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)：540B 规模上的 SwiGLU 实践，验证大规模下的稳定性。
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)：在 MoE 专家中保留 SwiGLU 结构，门控扩展到 token 级专家选择。
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)：用 SiLU 门控的 SSM 块部分替代 Transformer FFN，门控思路一脉相承。


---

## 11. Speculative Decoding

- 难度：HARD
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/speculative-decoding

### 题目描述

实现推测解码以加速 LLM 推理。

推测解码使用快速草稿模型提议 token，然后根据概率比率与目标模型验证，接受或重新采样。

**签名:** `speculative_decode(target_probs, draft_probs, draft_tokens) -> list[int]`

**参数:**
- `target_probs` — 目标模型概率 (K, V)
- `draft_probs` — 草稿模型概率 (K, V)
- `draft_tokens` — 提议的 token ID (K,)

**返回:** 接受的 token ID 列表（长度 1 到 K）

**约束:**
- 以概率 `min(1, p_target/p_draft)` 接受
- 拒绝时从归一化的 `max(0, p_target - p_draft)` 重新采样
- 在首次拒绝时停止（返回已接受的 + 重采样 token）

**示例:**

```python
import torch
probs = torch.softmax(torch.randn(4, 10), dim=-1)
tokens = torch.tensor([2, 5, 1, 8])
accepted = speculative_decode(probs, probs, tokens)
```

**测试样例格式：**

```input-schema
target_probs | torch.Tensor | 大模型概率分布，形状 (K, V)
draft_probs | torch.Tensor | 小模型概率分布，形状 (K, V)
tokens | torch.Tensor | 小模型 draft 出的 token，形状 (K,)
```

```output-schema
accepted | list[int] | 接受的 draft token 序列；按 target/draft 概率比拒绝采样
```

### 知识解析

## Speculative Decoding：基于草稿模型的并行解码

### 1. 提出背景

LLM 自回归解码的本质瓶颈是「每步只能生成 1 个 token」：第 $t$ 步必须等待第 $t-1$ 步的输出。即使 GPU 算力远未饱和，串行依赖使吞吐受限于 step latency。对一个 70B 模型，单 step 在 A100 上耗时约 $30\,\text{ms}$，每秒仅产 $\approx 33$ token，远低于硬件可达带宽。

[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) 提出：用一个小而快的草稿模型 $q$ 预测连续 $K$ 个 token，由大模型 $p$ 一次前向并行验证。只要平均接受率 $\alpha$ 足够高，每次大模型前向就能产出多个 token，等效延迟下降。

### 2. 核心思想

构造一对模型 $(p, q)$：$p$ 是目标模型，决定输出分布；$q$ 是草稿模型，足够小以快速运行。给定上下文 $c$，草稿模型自回归采样 $\tilde y_1,\ldots,\tilde y_K \sim q$，目标模型在同一上下文下一次性计算 $p(y_t | c, \tilde y_{<t})$。逐位置作 rejection sampling：

$$\text{accept } \tilde y_t \text{ with prob } \min\!\left(1, \frac{p(\tilde y_t \mid c, \tilde y_{<t})}{q(\tilde y_t \mid c, \tilde y_{<t})}\right)$$

若拒绝，则从修正分布

$$p'(y) = \frac{\max(0,\; p(y) - q(y))}{\sum_y \max(0,\; p(y) - q(y))}$$

中重新采样一个 token，并丢弃后续草稿。该过程严格满足：最终输出序列的边缘分布等同于直接从 $p$ 采样。

### 3. 数学定义

记目标分布 $p_t \in \Delta^V$、草稿分布 $q_t \in \Delta^V$、草稿采样得到的 token $\tilde y_t$。接受率：

$$r_t = \min\!\left(1, \frac{p_t(\tilde y_t)}{q_t(\tilde y_t)}\right)$$

若 $u \sim \text{Uniform}(0,1)$ 且 $u \le r_t$，接受；否则从 $p'_t$ 重采样并截断。期望生成步长为：

$$\mathbb{E}[\text{accepted}] = \sum_{k=0}^{K-1} \alpha^k = \frac{1 - \alpha^K}{1 - \alpha} + (\text{resample bonus})$$

其中 $\alpha = \mathbb{E}_t[r_t]$ 为期望接受率。理论吞吐比为：

$$\text{speedup} = \frac{\mathbb{E}[\text{accepted}] + 1}{1 + K \cdot c}$$

$c$ 为草稿单步耗时占大模型单步耗时的比例。

### 4. 关键设计

(1) **草稿模型的选择**。$q$ 必须与 $p$ 词表相同，且分布相近。常见做法是同家族小模型（LLaMA-7B 配 LLaMA-70B），或同模型的浅层裁剪、量化版本。$q$ 越接近 $p$，$\alpha$ 越高。

(2) **rejection sampling 的正确性**。论文证明，只要 $p$ 与 $q$ 共享词表，且按 $r_t = \min(1, p/q)$ 做接受、按 $p'$ 重采样，则最终边缘分布严格等于 $p$；这保证了 speculative decoding 是无损加速。

(3) **草稿长度 $K$**。$K$ 过小则收益不足；$K$ 过大则首个拒绝点之后所有草稿全部作废。最优 $K^\star$ 取决于 $\alpha$ 与 $c$：

$$\frac{\partial}{\partial K} \frac{1 - \alpha^K}{1 - \alpha + Kc(1-\alpha)} = 0$$

经验值通常 $K \in [4, 8]$。

(4) **并行验证**。目标模型一次前向同时处理 $K$ 个候选位置，复用同一份 KV cache prefix，使大模型计算量与单步相当；这是加速的来源。

### 5. 算法流程

(1) 拿到当前上下文 $c$，草稿模型自回归生成 $\tilde y_1,\ldots,\tilde y_K$，记录 $q$ 概率。

(2) 目标模型对 $c \oplus \tilde y_{<K}$ 一次前向，输出每个位置的 $p$ 概率。

(3) 依次对 $t = 1,\ldots,K$ 做 rejection sampling：

- 若 $p_t(\tilde y_t) \ge q_t(\tilde y_t)$，直接接受。
- 否则以概率 $p_t/q_t$ 接受。
- 接受失败：从 $p'_t \propto \max(0, p_t - q_t)$ 重采样一个 token 加入输出，截断后续草稿。

(4) 若全部 $K$ 个 token 都被接受，再从 $p_K$ 采样一个额外 token，实现 $K+1$ token/step。

### 6. 复杂度与收益

设草稿模型大小为目标模型的 $\eta$ 倍（$\eta \ll 1$）。生成一个 token 的等效延迟为：

$$T_\text{spec} = \frac{K \cdot \eta T_p + T_p}{\mathbb{E}[\text{accepted}] + 1}$$

代入 $K = 5$、$\eta = 0.1$、$\alpha = 0.7$：

$$\mathbb{E}[\text{accepted}] \approx \frac{1 - 0.7^5}{0.3} \approx 2.78$$

$$\text{speedup} \approx \frac{1 + 2.78}{1 + 0.5} \approx 2.5\times$$

实际部署中 LLaMA-70B + LLaMA-7B 草稿可获得 $2 \sim 3\times$ 端到端加速。

### 7. 与其它推理加速的对比

| 技术 | 加速来源 | 是否需要额外模型 | 是否无损 |
|---|---|---|---|
| KV cache | 复用历史 K、V | 否 | 是 |
| Flash Attention | 注意力中间显存 | 否 | 是 |
| Speculative Decoding | 串行 step 数 | 是（草稿） | 是 |
| Medusa | 多头并行预测 | 否（修改架构） | 近似 |
| Lookahead Decoding | n-gram 草稿 | 否 | 是 |
| Quantization | 显存带宽 | 否 | 近似 |

Medusa 与 Lookahead 思路在文献 [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) 与 [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057)。

### 8. 实现要点

(1) 接受判定中 `p/q` 在 $q$ 极小时数值不稳定，需在分母加 $10^{-9}$；或者把比较改为 $u \cdot q \le p$ 形式避免除法。

(2) 重采样的修正分布 $\max(0, p - q)$ 必须归一化；若 $p$、$q$ 几乎重合，残差和接近 0，应回退到直接从 $p$ 采样。

(3) 首次拒绝后必须立即截断后续草稿。继续验证会破坏分布等价性（错误地把已被新分布扰动后的位置当作仍然来自 $p$）。

(4) 草稿模型的 KV cache 应独立维护；接受 $m$ 个 token 后，目标模型的 KV cache 增长 $m+1$（含重采样位置），草稿模型应同步增长，避免下一轮草稿位置漂移。

(5) 验证完成后，目标模型最后一个位置可顺手采样一个额外 token，否则少了一次「白送」的机会。

### 9. 主要扩展方向

- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) 同期独立提出 speculative sampling，DeepMind 版本。
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) 用多个并行 decoding head 替代独立草稿模型。
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) 在 feature 空间做草稿预测，进一步提升接受率。
- [SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative Inference](https://arxiv.org/abs/2305.09781) 把草稿组织为树结构，并行验证多个分支。

Speculative Decoding 已成为 vLLM、TensorRT-LLM 等推理框架的标配组件，是无损加速自回归生成的主流方案。

---

## 12. Implement Softmax

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/softmax

### 题目描述

实现 softmax 函数。

Softmax 通过指数化和归一化将原始 logits 转换为概率分布，用于分类和注意力机制。

**签名:** `my_softmax(x, dim=-1) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量
- `dim` — 计算 softmax 的维度

**返回:** 概率张量（沿 dim 求和为 1），形状与输入相同

**约束:**
- 在 exp 之前减去最大值以保证数值稳定
- 必须处理大值而不产生 NaN/Inf

**示例:**

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0])
out = my_softmax(x, dim=-1)
expected = torch.softmax(x, dim=-1)
# result shape: torch.Size([3]), values: tensor([0.0900, 0.2447, 0.6652])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | softmax 输出，形状同输入；在指定维度归一化为概率分布
```

### 知识解析

## Softmax：归一化指数函数

### 1. 提出背景

Softmax 把任意实值向量映射到一个离散概率分布。给定 logits $x \in \mathbb{R}^K$，输出 $p \in \Delta^{K-1}$（$K-1$ 维概率单纯形）：

$$p_i = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}},\quad \sum_{i=1}^{K} p_i = 1,\quad p_i \geq 0$$

在分类、注意力机制、策略网络、强化学习的动作分布等场景下，Softmax 是连接「连续打分」与「离散选择」的桥梁。

### 2. 数学性质

**(1) 平移不变性。** 对任意常数 $c$：

$$\text{softmax}(x + c \mathbf{1}) = \frac{e^{x + c}}{\sum_j e^{x_j + c}} = \frac{e^c e^{x}}{e^c \sum_j e^{x_j}} = \text{softmax}(x)$$

该性质是数值稳定实现的理论基础。

**(2) 雅可比矩阵。** $\partial p_i / \partial x_j = p_i (\delta_{ij} - p_j)$，是一个对称半正定矩阵，秩为 $K-1$。

**(3) 与 logsumexp 的关系。** $\log \sum_j e^{x_j} = \text{LSE}(x)$，则 $\log p_i = x_i - \text{LSE}(x)$。这一形式被广泛用于交叉熵损失的稳定实现。

### 3. 数值稳定的实现

直接计算 $e^{x_i}$ 在 $x_i > 88$ 时（fp32 单精度上限 $\log(\text{FLT\_MAX}) \approx 88.7$）会产生 Inf；fp16 阈值更严，$x_i > 11$ 即溢出。利用平移不变性，先减去最大值：

$$m = \max_j x_j,\qquad p_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$$

减去 $m$ 后所有指数项 $\leq 1$，分母 $\in [1, K]$，分子 $\in [0, 1]$，避免上溢；下溢风险（$x_i \ll m$ 时 $e^{x_i - m} \to 0$）只会损失该位的精度，不影响整体归一化。

PyTorch 风格的两行实现：

```
x_max = x.max(dim=dim, keepdim=True).values
e = torch.exp(x - x_max)
return e / e.sum(dim=dim, keepdim=True)
```

### 4. 温度缩放与采样策略

引入温度 $T > 0$：

$$p_i = \frac{e^{x_i / T}}{\sum_j e^{x_j / T}}$$

- $T \to 0^+$：分布退化为 one-hot，对应贪婪解码；
- $T = 1$：原始 Softmax；
- $T \to \infty$：趋于均匀分布。

大语言模型生成阶段常用 $T \in [0.7, 1.0]$ 控制采样多样性。Top-$k$、Top-$p$（核采样）等策略在 Softmax 之后做截断再归一化。

### 5. 在注意力机制中的角色

Scaled Dot-Product Attention 的得分矩阵 $Q K^\top / \sqrt{d_k}$ 进入 Softmax 沿键的维度归一化：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

该方法在 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 中提出。Softmax 的非线性是注意力区别于线性映射的关键，但同时也带来 $O(S^2)$ 显存与计算开销，是 FlashAttention、Linear Attention 等后续工作优化的核心对象。

### 6. 与相关函数的对比

| 函数 | 输出范围 | 归一化约束 | 典型用途 |
|---|---|---|---|
| sigmoid | $(0, 1)$ | 单点独立 | 二分类、多标签 |
| softmax | $(0, 1)$，和为 1 | 全局归一化 | 多分类、注意力 |
| logsoftmax | $(-\infty, 0]$ | 全局归一化 | 交叉熵损失 |
| sparsemax | $[0, 1]$，和为 1 | 全局 + 稀疏 | 可解释注意力 |
| gumbel-softmax | $(0, 1)$ | 全局归一化 + 可微采样 | 离散变量梯度 |

### 7. 实现要点

(1) `max(dim=dim, keepdim=True)` 返回 `namedtuple`，需用 `.values` 取出实际张量。

(2) 减去最大值与除以分母均使用 `keepdim=True`，保证广播形状与原张量一致，避免维度错位。

(3) 对 fp16 训练，先把 logits 转为 fp32 再做 Softmax，可避免长序列累加误差；FlashAttention 通过分块在线归一化绕过该问题。

(4) 反向传播在 PyTorch 中由 autograd 自动给出，但若要手写 backward，需注意 $\partial \mathcal{L} / \partial x = p \odot (g - \langle p, g \rangle)$，其中 $g = \partial \mathcal{L} / \partial p$。

(5) 与 cross-entropy 联合使用时优先采用 `F.cross_entropy(logits, targets)` 而非 `log(softmax(logits))`，前者使用 LogSumExp 一体化实现，避免显式计算 $\log$。

### 8. 主要扩展方向

- [Online Softmax](https://arxiv.org/abs/1805.02867)：在分块计算中维护运行最大值与归一化常数，避免一次性加载整个 logits 向量。
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：基于 Online Softmax 把注意力计算从 $O(S^2)$ 显存压到 $O(S)$。
- [Sparsemax: A Sparse Model of Attention and Multi-Label Classification](https://arxiv.org/abs/1602.02068)：用欧氏投影替代 Softmax，输出严格稀疏分布。
- [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144)：通过 Gumbel 噪声把离散采样变得可微。

---

## 13. Sliding Window Attention

- 难度：MEDIUM
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/sliding-window

### 题目描述

实现滑动窗口注意力。

滑动窗口注意力限制每个位置只关注固定窗口内的位置，在保持局部上下文的同时降低长序列的复杂度。

**签名:** `sliding_window_attention(Q, K, V, window_size) -> Tensor`

**参数:**
- `Q`, `K`, `V` — 输入张量 (B, S, D)
- `window_size` — 每个位置关注 |i-j| <= window_size 范围内的位置

**返回:** 注意力输出 (B, S, D)

**约束:**
- 用 `-inf` 掩盖 `|i - j| > window_size` 的位置
- `window_size=0` 表示每个位置只能看到自身
- 大窗口等同于全注意力

**示例:**

```python
import torch
out = sliding_window_attention(torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16), window_size=2)
# result shape: torch.Size([2, 8, 16])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
window_size | int | 滑窗大小
```

```output-schema
out | torch.Tensor | 滑窗注意力输出，形状 (B, S, D)；窗外的 K/V 不参与计算
```

### 知识解析

## Sliding Window Attention：滑动窗口注意力

### 1. 提出背景

标准注意力对序列长度 $S$ 的时间与显存复杂度都是 $O(S^2)$。当 $S$ 从 4k 扩展到 32k、128k 时，注意力矩阵 $A \in \mathbb{R}^{S \times S}$ 单独就需要 $32768^2 \times 2\,\text{B} \approx 2.15\,\text{GB}$（bf16），而 $128\text{k}^2 \times 2\,\text{B} \approx 34.4\,\text{GB}$，单卡显存不足以承载。

但语言的依存结构高度局部化：大多数语法关系发生在几十个 token 内，超过几百 token 的依存只占总量的小比例。滑动窗口注意力（sliding window attention, SWA）正是利用这一统计观察：每个位置只与最近 $w$ 个邻居交换信息，把复杂度从 $O(S^2)$ 降到 $O(S w)$。

该机制由 [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) 系统提出，[Mistral 7B](https://arxiv.org/abs/2310.06825) 将其作为默认注意力之一推向工业级 LLM。

### 2. 数学定义

记窗口半宽 $w$，注意力分数仅在 $|i - j| \le w$ 的位置保留，其余被屏蔽：

$$A_{ij} = \begin{cases} \dfrac{e^{S_{ij}/\sqrt{d_k}}}{\sum_{|i-k|\le w} e^{S_{ik}/\sqrt{d_k}}} & |i - j| \le w \\ 0 & |i - j| > w \end{cases}$$

在实现层面，构造布尔掩码 $M_{ij} = \mathbb{1}[|i - j| > w]$，把 logits 中 $M_{ij} = 1$ 的位置置 $-\infty$，再走标准 softmax 流水线。

$w = 0$ 时每个位置只能看到自身，整层退化为逐位置非线性变换；$w \ge S$ 时退化为全注意力。

### 3. 关键设计

**(1) 局部带状结构 + 多层堆叠 = 大感受野。**

单层 SWA 的感受野为 $2w + 1$，但堆叠 $L$ 层后，最深层的感受野扩展到 $L \cdot w$ 级别——这与 CNN 通过堆叠扩张感受野的逻辑一致。Mistral 7B 取 $w = 4096, L = 32$，理论上层间累加可覆盖 $\approx 1.3 \times 10^5$ 的等效上下文。

**(2) 与因果掩码组合。**

decoder-only 模型同时需要因果与窗口约束，最终掩码取并集：

$$M_{ij} = \mathbb{1}[j > i \text{ or } i - j > w]$$

即位置 $i$ 只能看到 $\max(0, i - w)$ 到 $i$ 这个左侧窗口。

**(3) 边界处理。**

序列两端的位置可见 token 不足 $w$ 个，这是物理事实而非 bug，softmax 自动在剩余位置上归一化，无需特殊处理。

**(4) 全局 token 的可选叠加。**

纯滑动窗口无法处理需要全局聚合的位置（如 `[CLS]`、问题 token）。Longformer 在 SWA 之外允许少量 token 关注全局/被全局关注，构造稀疏 + 全局的混合模式。

### 4. 复杂度与显存

时间：

$$O(S \cdot (2w + 1) \cdot d) = O(S w d)$$

显存（注意力矩阵）：

$$O(S \cdot (2w + 1)) = O(S w)$$

取 $S = 32768, w = 4096, d = 128, h = 32, B = 1$：

$$\text{FLOPs} \approx 32 \times 32768 \times 8193 \times 128 \approx 1.1 \times 10^{12}$$

与全注意力的 $1.4 \times 10^{12}$ 相近——SWA 在该尺度下省的是显存而非 FLOPs。当 $S$ 继续放大到 128k、256k，SWA 的线性增长优势才会显著拉开。

### 5. 实现要点

(1) **稠密 mask 的局限**：

```python
idx = torch.arange(S, device=Q.device)
mask = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > window_size
scores = scores.masked_fill(mask, float('-inf'))
```

这种实现虽简洁，但仍然分配了完整的 $S \times S$ mask 与 scores 张量，未能实现真正的稀疏计算。教学与单元测试场景可用；工业部署需走 Flash Attention 的稀疏 kernel（如 `xformers.ops.memory_efficient_attention` 配合 `LocalAttentionFromBottomRightMask`）才能拿到内存收益。

(2) **窗口与 head 维独立**：每个 head 可使用相同 $w$；也存在按 head 分层窗口的设计（高频 head 用小窗、低频 head 用大窗）。

(3) **与 RoPE / ALiBi 等位置编码兼容**：SWA 只改 mask，不影响 query/key 的位置编码方式。

(4) **训练-推理一致性**：训练阶段用稠密 mask，推理阶段用 KV cache 时需要把超出窗口的旧 token 主动从 cache 中淘汰，否则缓存会无限增长。Mistral 推理实现使用环形缓冲区（rolling buffer cache）保持 cache 大小固定为 $w$。

(5) **数值稳定**：bfloat16 下用 $-10^4$ 替代 $-\infty$ 避免某些 kernel 中的 NaN。

### 6. 与相关稀疏注意力对比

| 方法 | 模式 | 复杂度 | 远程依赖 |
|---|---|---|---|
| 全注意力 | 完全连接 | $O(S^2)$ | 一层即得 |
| 滑动窗口 | 带状 | $O(Sw)$ | 靠层数叠加 |
| 膨胀窗口 | 带状 + 跳跃 | $O(Sw)$ | 跳跃步长扩感受野 |
| Longformer | 带状 + 全局 token | $O(Sw + Sg)$ | 全局 token 即得 |
| BigBird | 带状 + 随机 + 全局 | $O(S(w+r+g))$ | 随机连接补长程 |
| Mistral SWA | 因果带状 | $O(Sw)$ | 32 层 $\times$ 4k 窗 |

### 7. 主要扩展方向

- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)：SWA + 全局 token 的原始提出。
- [Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062)：带状 + 随机 + 全局三种稀疏模式的组合，可证明 Turing-complete。
- [Mistral 7B](https://arxiv.org/abs/2310.06825)：把 SWA 用作 LLM 的主注意力，配合 rolling buffer cache 在 8k 训练长度上推理到 16k+。
- [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)：发现去掉若干 attention sink 后 SWA 性能崩塌，需保留首 token。

滑动窗口注意力是把"二次方"瓶颈降到"近线性"最简单有效的范式之一，但单层局部性需要靠层数与全局 token 补救，工业部署还需稀疏 kernel 才能拿到显存收益。


---

## 14. Sinusoidal Position Encoding

- 难度：EASY
- 分类：模型架构
- 链接：https://llmforge.cn/problems/sinusoidal-pe

### 题目描述

实现《Attention Is All You Need》中的正弦位置编码。

位置编码加到词嵌入上，让模型感知 token 的位置信息。原始 Transformer 使用固定的正弦函数。

**签名:** `sinusoidal_pe(seq_len, d_model) -> Tensor`

**参数:**
- `seq_len` — 位置数量
- `d_model` — 嵌入维度（必须为偶数）

**返回:** 形状为 `(seq_len, d_model)` 的位置编码张量

**公式:**
- `PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))`
- `PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))`

**示例:**

```python
import torch
pe = sinusoidal_pe(10, 16)
```

**测试样例格式：**

```input-schema
seq_len | int | 序列长度
d_model | int | 模型维度
```

```output-schema
pe | torch.Tensor | 位置编码，形状 (seq_len, d_model)；偶数维 sin、奇数维 cos
```

### 知识解析

## Sinusoidal Position Encoding：固定正弦余弦位置编码

### 1. 提出背景

Transformer 抛弃了 RNN 的顺序递推与 CNN 的局部卷积，注意力本身对 token 的排列是置换不变的：交换 $x_i$ 与 $x_j$ 的输入位置，输出 token 也随之交换，但模型对「谁先谁后」毫无感知。语言、音频、视频中 token 的相对顺序携带关键信息，必须通过位置编码（PE）显式注入。

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 选择正弦余弦函数作为固定位置编码，关键考量是：

- 不引入额外可学习参数，避免与序列长度耦合
- 任意位置 $m + k$ 的编码可由 $m$ 的编码经一个仅依赖 $k$ 的线性变换得到，潜在地有助于模型学习相对位置关系
- 频率随维度指数衰减，覆盖从词级（高频）到段级（低频）的多尺度位置感知

### 2. 核心思想

正弦位置编码用 $d_\text{model}$ 个不同频率的正余弦波刻画位置。每个位置 $\text{pos}$ 对应一个 $d_\text{model}$ 维向量，向量的偶数维与奇数维分别是相同频率上的 $\sin$ 与 $\cos$：

$$\text{PE}(\text{pos}, 2i) = \sin\!\left(\frac{\text{pos}}{10000^{2i/d_\text{model}}}\right)$$

$$\text{PE}(\text{pos}, 2i+1) = \cos\!\left(\frac{\text{pos}}{10000^{2i/d_\text{model}}}\right)$$

该编码在推理时直接生成，无需学习；同时由于 $\sin, \cos$ 的有界性，PE 元素始终在 $[-1, 1]$ 内，与嵌入向量量级相近，可直接相加。

### 3. 数学定义

记 $d = d_\text{model}$（要求偶数），位置 $\text{pos} \in \{0, 1, \ldots, S-1\}$，维度索引 $i \in \{0, 1, \ldots, d/2 - 1\}$。定义频率：

$$\omega_i = 10000^{-2i/d}$$

频率从 $\omega_0 = 1$（最高频，周期 $2\pi$）单调衰减到 $\omega_{d/2-1} = 10000^{-(d-2)/d}$（最低频，周期 $\approx 2\pi \cdot 10^4$）。完整位置编码矩阵 $\text{PE} \in \mathbb{R}^{S \times d}$：

$$\text{PE}[\text{pos}, 2i] = \sin(\text{pos} \cdot \omega_i),\quad \text{PE}[\text{pos}, 2i+1] = \cos(\text{pos} \cdot \omega_i)$$

输入嵌入 $X \in \mathbb{R}^{B \times S \times d}$ 与 PE 相加：

$$Z = X + \text{PE}$$

$\text{PE}$ 沿 batch 维广播。

### 4. 关键性质

**(1) 相对位置的线性表示。** 设 $\text{PE}_\text{pos}^{(i)} = (\sin(\text{pos}\,\omega_i), \cos(\text{pos}\,\omega_i))^\top$，由三角和角公式：

$$\text{PE}_{\text{pos}+k}^{(i)} = R(k\omega_i)\, \text{PE}_\text{pos}^{(i)},\quad R(\phi) = \begin{pmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{pmatrix}$$

相对位移 $k$ 对应一个固定旋转矩阵，与起始位置 $\text{pos}$ 无关。这意味着任何位置的 PE 可由「相对位移 + 起点 PE」线性合成，理论上利于模型学习相对位置。

**(2) 频率谱跨越六个数量级。** $d = 512$ 时 $\omega_0 = 1, \omega_{255} \approx 10^{-4}$，最高与最低频比 $10^4$。模型可在不同维度上同时感知短距（1–10 token）与长距（$10^3$ token 级）位置。

**(3) 实现上用对数空间避免数值问题。** 直接计算 $10000^{2i/d}$ 在 $i$ 较大时数值很大，常改写为 $\exp(-\log(10000) \cdot 2i / d)$ 在对数域累加，再 exp。

**(4) 用法是相加而非拼接。** 把 PE 加到嵌入而非拼接的好处是不增加序列维度，且模型可学习在不同子空间中混合内容与位置信息。代价是位置和内容共享同一表示空间，可能存在干扰；后续工作（RoPE）通过把位置作用在 $Q, K$ 而非嵌入上规避了这一点。

### 5. 显存与复杂度

PE 矩阵大小 $S \times d \cdot 4\,\text{B}$。$S = 2048, d = 1024$ 时约 $8\,\text{MB}$，可在模型初始化时预计算并复用。每次前向只需 1 次广播加法，FLOPs 为 $O(B S d)$，相对注意力主体可忽略。

与可学习位置编码（参数量 $S \cdot d$，需训练）相比，正弦 PE 不增加参数，且理论上支持任意长度外推；但实践中超过训练长度后模型表现仍会下降，原因是注意力层学到的位置依赖模式在外推区无法泛化。

### 6. 与其他位置编码对比

| 方案 | 可学习 | 相对位置 | 任意长度 |
|---|---|---|---|
| Sinusoidal PE | 否 | 隐式 | 是 |
| Learned Absolute | 是 | 否 | 否（受训练长度限制） |
| Relative Position Bias | 是 | 显式 | 否 |
| RoPE | 否 | 显式（旋转） | 部分（搭配 NTK） |
| ALiBi | 否 | 显式（衰减偏置） | 是 |

### 7. 实现要点

(1) `d_model` 必须为偶数，否则偶数维与奇数维个数不等。生产代码常断言 `d_model % 2 == 0`。

(2) 频率索引 $i$ 取 $\{0, 1, \ldots, d/2 - 1\}$ 而非 $\{0, 2, 4, \ldots\}$；公式中的 $2i$ 已经把偶数维与频率索引对应起来。

(3) `register_buffer` 而非 `nn.Parameter`：PE 是固定常量，应作为 buffer 注册到模块，避免被优化器更新。

(4) PE 通常加到嵌入之后、第一层注意力之前；某些实现还会乘以 $\sqrt{d_\text{model}}$ 缩放嵌入再加 PE，以平衡两者量级。

(5) 与可学习 PE 相比，正弦 PE 在长序列泛化上理论更优，但实践中差异不大，因此现代 LLM 几乎全部转向 RoPE。

### 8. 主要扩展方向

- [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155)：把绝对位置编码改为在注意力中显式加入相对位置偏置。
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)：把位置作用从嵌入端转移到 $Q, K$ 上，引入旋转矩阵。
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)：提出 ALiBi，用线性衰减偏置替代显式位置编码，外推性能优于 sinusoidal PE。
- [Learning to Encode Position for Transformer with Continuous Dynamical Model](https://arxiv.org/abs/2003.09229)：把位置编码视为连续动力系统的解，泛化 sinusoidal PE。


---

## 15. Sigmoid 激活函数

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/sigmoid

### 题目描述

实现 Sigmoid 激活函数。

Sigmoid 函数将任意实数映射到 (0, 1) 区间，常用于二分类输出层和门控机制。

**签名:** `sigmoid(x) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量

**返回:** 逐元素 Sigmoid 激活

**约束:**
- `sigmoid(x) = 1 / (1 + exp(-x))`
- 需要数值稳定
- 必须支持梯度流

**示例:**

```python
import torch

x = torch.tensor([-1.0, 0.0, 1.0])
result = sigmoid(x)
# result ≈ tensor([0.2689, 0.5000, 0.7311])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | Sigmoid 输出，形状同输入；1 / (1 + exp(-x))，值域 (0, 1)
```

### 知识解析

## Sigmoid 激活函数

### 1. 提出背景

Sigmoid 函数最初源自统计学中的 logistic 回归，将线性预测 $w^\top x + b$ 映射到 $(0, 1)$ 区间作为伯努利分布的成功概率。早期神经网络借用这一形式，把它作为隐藏层与输出层的激活：输出层用 Sigmoid 输出二分类概率，隐藏层用 Sigmoid 引入非线性。在深度学习兴起前，Sigmoid 与 Tanh 共同构成神经网络的标准激活集。

形式化地，Sigmoid 定义为：

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

$\sigma(0) = 0.5$、$\sigma(+\infty) = 1$、$\sigma(-\infty) = 0$，是单调递增、连续、处处可微的有界函数。

### 2. 核心性质

**(1) 输出范围 $(0, 1)$。**

适合表示概率：$\sigma(x) \in (0, 1)$ 可直接解释为伯努利分布的参数。二分类任务的输出层通常为单个 Sigmoid 神经元，多标签任务为多个独立 Sigmoid。

**(2) 与 Tanh 的关系。**

$$\tanh(x) = 2\sigma(2x) - 1$$

Tanh 是 Sigmoid 的"零中心化+缩放"版本，二者表达力等价。

**(3) 导数有界。**

$$\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \frac{1}{4}$$

最大值 $0.25$ 在 $x = 0$ 处取得。深层堆叠时梯度乘积衰减为 $0.25^L$，是经典的梯度消失来源。

### 3. 数学定义

逐元素地对输入张量 $X$：

$$Y_{ij} = \frac{1}{1 + e^{-X_{ij}}}$$

梯度（链式法则中 $\frac{\partial \mathcal{L}}{\partial X}$ 的部分）：

$$\frac{\partial Y_{ij}}{\partial X_{ij}} = Y_{ij}(1 - Y_{ij})$$

复杂度 $O(BSD)$ 的逐元素操作。计算上需要一次 $\exp$ 与一次加法，相对 ReLU 慢约 $4 \times$。

### 4. 关键设计与数值稳定性

**(1) 分段实现避免溢出。**

当 $x$ 很大时 $e^{-x} \to 0$，公式数值稳定；当 $x$ 很小（如 $x < -50$）时 $e^{-x}$ 可能溢出。框架实现采用分段公式：

$$\sigma(x) = \begin{cases} \dfrac{1}{1 + e^{-x}} & x \ge 0 \\[6pt] \dfrac{e^x}{1 + e^x} & x < 0 \end{cases}$$

两段在 $x = 0$ 处连续，整体仅使用 $e^{-|x|}$，避免大数指数运算。手写 Sigmoid 若不分段，在 fp16 训练中常出现 NaN。

**(2) 与 BCE 损失的联合。**

二分类损失常写作 `binary_cross_entropy_with_logits`：

$$\mathcal{L} = -[y \log \sigma(x) + (1-y) \log(1 - \sigma(x))]$$

数学上等价于先 Sigmoid 再 BCE，但联合实现可消去 $e^x$ 与 $\log$ 的中间溢出，称为 log-sum-exp trick。PyTorch 强烈推荐使用 `BCEWithLogitsLoss` 而非"Sigmoid + BCE"两步。

**(3) 梯度消失。**

$\sigma'(x) \le 0.25$ 导致深层网络中梯度按链式连乘衰减为 $0.25^L \to 0$。在 $L = 10$ 层后梯度幅值已不足 $10^{-6}$。这一性质是 Sigmoid 退出隐藏层激活舞台的根本原因，但其在输出层、门控机制中仍不可替代。

### 5. 应用场景

**(1) 二分类输出层。**

单个 Sigmoid 输出表示正类概率。损失函数取 BCE。

**(2) LSTM/GRU 的门控。**

LSTM 包含遗忘门 $f_t$、输入门 $i_t$、输出门 $o_t$：

$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$

Sigmoid 输出在 $(0, 1)$，作为"通过率"乘到状态上，实现选择性记忆。

**(3) GLU 的门控分支。**

经典 GLU $a \odot \sigma(b)$ 中，$\sigma(b)$ 是门控信号。

**(4) 注意力机制的替代（少数场景）。**

某些线性注意力变体用 Sigmoid 代替 softmax 进行归一化，配合 element-wise 乘法可降低复杂度。

### 6. 参数与复杂度

Sigmoid 不含可学习参数。每元素 FLOPs：1 次取负、1 次 exp、1 次加法、1 次除法，约 4 FLOPs。GPU 上 exp 由专用单元实现，吞吐与基本运算同阶。

在大规模训练中 Sigmoid 已罕见用于隐藏层（被 ReLU/GELU 取代），但门控用途的 Sigmoid 在 LSTM、GLU、SE block（[Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)）中仍是基础元件。

### 7. 与其他激活的对比

| 激活 | 输出范围 | 零中心 | 饱和区导数 | 应用 |
|---|---|---|---|---|
| Sigmoid | $(0, 1)$ | 否 | $\to 0$ | 输出层、门控 |
| Tanh | $(-1, 1)$ | 是 | $\to 0$ | RNN 隐藏 |
| ReLU | $[0, +\infty)$ | 否 | $1$ 或 $0$ | 通用隐藏 |
| Softmax | $(0, 1)^K$，和为 1 | — | $\to 0$ | 多分类输出 |
| Hardsigmoid | $[0, 1]$ | 否 | $1/6$ 或 $0$ | 量化部署 |

### 8. 实现要点

(1) 使用 `torch.sigmoid(x)` 或 `F.sigmoid(x)`；自定义实现 `1 / (1 + torch.exp(-x))` 在 $x < -88$（fp32）或 $x < -16$（fp16）时溢出，应改用 `torch.special.expit(x)` 或分段实现。

(2) 二分类训练用 `BCEWithLogitsLoss`，避免 Sigmoid + log 的数值问题；输出概率时再单独调用 Sigmoid。

(3) Sigmoid 输出非零中心，梯度方向偏向同号；这一性质会使 SGD 收敛缓慢，是 Tanh 在 RNN 隐藏层取代 Sigmoid 的原因之一。

(4) 量化部署中常用 Hardsigmoid 近似（[MobileNetV3](https://arxiv.org/abs/1905.02244)）：$\text{hsig}(x) = \text{clip}((x+3)/6, 0, 1)$，避免 exp 运算。

(5) 在 fp16 推理中，$|x| > 10$ 时 $\sigma(x)$ 与边界值 $\{0, 1\}$ 的差距小于 fp16 精度，可早停以加速。

### 9. 主要扩展方向

- [Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf)：LSTM 的门控全部基于 Sigmoid，开启序列建模时代。
- [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)：用 Sigmoid 作通道注意力门控，在 CNN 中复活了门控思想。
- [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083)：GLU 的 Sigmoid 门控启发后续 SwiGLU 等变体。
- [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)：Hardsigmoid 与 Hardswish 用于移动端高效推理。
- [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)：SigLIP 用 Sigmoid 替代 softmax 做对比学习，简化大批量训练。


---

## 16. 2D 旋转位置编码

- 难度：HARD
- 分类：模型架构
- 链接：https://llmforge.cn/problems/rotary-2d

### 题目描述

实现 2D 旋转位置编码（RoPE 2D）。

在视觉 Transformer 中，2D RoPE 将图像的行列位置信息编码到查询和键中。

**签名:** `apply_rope_2d(q, k, h, w) -> (Tensor, Tensor)`

**参数:**
- `q` — 查询 (B, S, D)，S = h * w
- `k` — 键 (B, S, D)
- `h, w` — 图像的 patch 网格高度和宽度

**返回:** 应用了 2D RoPE 的 (q, k)

**约束:**
- 将 D 分为两半：前半用行位置，后半用列位置
- 使用与标准 RoPE 相同的旋转公式
- `theta_i = 10000^(-2i/d)` 作为频率基

**示例:**

```python
import torch

B, h, w, D = 1, 4, 4, 32
S = h * w  # 16
q = torch.randn(B, S, D)
k = torch.randn(B, S, D)
q_rot, k_rot = apply_rope_2d(q, k, h, w)
# q_rot.shape = k_rot.shape = (1, 16, 32)
```

**测试样例格式：**

```input-schema
q | torch.Tensor | 查询张量 Q，形状 (B, h*w, D)
k | torch.Tensor | 键张量 K，形状 (B, h*w, D)
h | int | 2D 网格的高度
w | int | 2D 网格的宽度
```

```output-schema
q_rot | torch.Tensor | 2D 旋转后的 Q，形状同输入
k_rot | torch.Tensor | 2D 旋转后的 K，形状同输入
```

### 知识解析

## 2D 旋转位置编码：从序列 RoPE 到图像 patch 网格

### 1. 提出背景

标准 RoPE 由 [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) 提出，用于一维序列上的相对位置编码。对图像而言，输入是 $h \times w$ 的 patch 网格，每个 patch 拥有 $(i, j)$ 二维坐标。若直接展开为 $S = h \cdot w$ 的一维序列并套用 1D RoPE，相对位置仅由 $|m - n|$ 决定，无法区分「同行 $\Delta j = 1$」与「跨行 $\Delta i = 1, \Delta j = 0$」这两种几何上完全不同的关系。

在 $h = w = 14$ 的 ViT 中，1D 序号为 0 与 14 的 patch 实际相邻（同一列、上下两行），但 1D RoPE 给出的相对距离为 14，会强烈衰减它们之间的注意力。2D RoPE 的目标正是在保持 RoPE 「相对位置仅依赖差值」性质的同时，把行、列维度独立编码。

### 2. 核心思想

2D RoPE 把每个头的特征维度 $d$ 拆为两个独立子空间：前 $d/2$ 维用于编码行坐标 $y$，后 $d/2$ 维用于编码列坐标 $x$。两个子空间各自施加 1D RoPE 旋转。设特征向量 $q \in \mathbb{R}^d$ 拆为 $q = [q^{(y)}; q^{(x)}]$，则：

$$\tilde q = [R_{\Theta, y}\, q^{(y)};\; R_{\Theta, x}\, q^{(x)}]$$

其中 $R_{\Theta, y}, R_{\Theta, x}$ 分别是按行、列位置构造的块对角旋转矩阵。点积 $\langle \tilde q_a, \tilde k_b \rangle$ 自然分解为行差值项与列差值项之和，二者独立衰减。

### 3. 数学定义

记每个子空间的维度为 $d' = d / 2$，频率：

$$\theta_i = \text{base}^{-2i / d'},\quad i = 0, 1, \ldots, d'/2 - 1$$

对位置 $y$（行索引），构造旋转角 $\phi_i^{(y)} = y \cdot \theta_i$。对成对相邻维度 $(2i, 2i+1)$：

$$\begin{pmatrix} \tilde q^{(y)}_{2i} \\ \tilde q^{(y)}_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos \phi_i^{(y)} & -\sin \phi_i^{(y)} \\ \sin \phi_i^{(y)} & \cos \phi_i^{(y)} \end{pmatrix} \begin{pmatrix} q^{(y)}_{2i} \\ q^{(y)}_{2i+1} \end{pmatrix}$$

列子空间同理，用 $\phi_i^{(x)} = x \cdot \theta_i$。整体可写为分块对角矩阵：

$$R(y, x) = \begin{pmatrix} R_y & 0 \\ 0 & R_x \end{pmatrix}$$

点积满足：

$$\langle R(y_a, x_a) q,\; R(y_b, x_b) k \rangle = \langle R(y_a - y_b, 0) q^{(y)}, k^{(y)} \rangle + \langle R(0, x_a - x_b) q^{(x)}, k^{(x)} \rangle$$

相对位置 $(y_a - y_b, x_a - x_b)$ 完整保留。

### 4. 关键设计

**(1) 维度对半切分而非 1/4。** 一种朴素方案是把 $d$ 切成 4 份分别对应 $\pm y, \pm x$，但旋转矩阵已经天然包含正负相位，无需额外维度区分方向。对半切分把全部容量留给 $y$ 与 $x$ 各自的频谱，最大化每个轴的可表达频率范围。

**(2) 行、列共享频率谱。** 行与列子空间使用相同的 $\theta_i$ 序列，确保模型对水平与竖直方向具有同等的几何先验。这对自然图像合理：大多数视觉任务在 $x, y$ 方向上是统计同性的。

**(3) 不引入显式 2D 偏置。** 与 Swin Transformer 中的可学习 2D 相对位置偏置不同，2D RoPE 不增加任何可训练参数，避免在小数据集上过拟合，同时支持任意尺寸的输入（推理时改变 $h, w$ 不需要插值偏置表）。

**(4) 与 CLS token 的处理。** CLS token 没有几何位置，常见做法是为其分配 $(y, x) = (0, 0)$ 或在 patch token 上施加 2D RoPE、对 CLS 单独留出无旋转的固定向量。前者实现简单，后者更符合 CLS 全局聚合的语义。

### 5. 复杂度与参数收益

2D RoPE 不增加任何可训练参数。预计算所有位置的 $\cos, \sin$ 表后，单次旋转仅需 $O(S \cdot d)$ 乘加。对 $h = w = 14$、$d = 768$ 的 ViT-Base：

- 位置表大小：$2 \cdot S \cdot d' \cdot 4\,\text{B} = 2 \cdot 196 \cdot 192 \cdot 4\,\text{B} \approx 300\,\text{KB}$
- 每次前向额外 FLOPs：$2 \cdot S \cdot d = 3.01 \times 10^5$，与注意力 $S^2 d = 1.18 \times 10^8$ 相比可忽略。

相比可学习的 2D 相对位置偏置（参数 $\sim (2h-1)(2w-1) \cdot h_\text{head}$），2D RoPE 是零参数、零状态的几何编码。

### 6. 与相关方法对比

| 方案 | 参数 | 支持任意分辨率 | 相对位置 |
|---|---|---|---|
| 可学习绝对位置 | $S \cdot d$ | 需插值 | 仅绝对 |
| Swin 2D 相对偏置 | $(2h-1)(2w-1) \cdot h_\text{head}$ | 需插值 | 是 |
| 1D RoPE（拉平） | 0 | 是 | 仅 1D 差 |
| 2D RoPE | 0 | 是 | 行、列独立 |

### 7. 实现要点

(1) 构造行、列坐标时，行 $y$ 应按 patch 重复 $w$ 次再展开，列 $x$ 应在每行内循环 $w$ 次：`y = arange(h).repeat_interleave(w)`、`x = arange(w).repeat(h)`，顺序错则相邻关系全错。

(2) 若总维度 $d$ 无法被 4 整除，2D RoPE 通常要求 $d \bmod 4 = 0$，否则最后几维需保留为非旋转的恒等通道。

(3) 旋转必须分别施加到 $Q$ 和 $K$，不可作用于 $V$；$V$ 不携带位置信息，否则会破坏 RoPE 的相对位置等价性。

(4) 多头注意力中 $d$ 应理解为单头维度 $d_h$，每个头独立旋转。

(5) 推理阶段如果切换分辨率（如训练 $14 \times 14$，推理 $24 \times 24$），频率基底是否需要调整取决于是否搭配 NTK 类外推；纯 2D RoPE 直接套用即可，无需重训。

### 8. 主要扩展方向

- [EVA-02: A Visual Representation for Neon Genesis](https://arxiv.org/abs/2303.11331)：在视觉 backbone 中标配 2D RoPE，验证其在大规模视觉预训练上的稳定性。
- [DiT: Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)：将 2D RoPE 应用于图像生成扩散模型，支持任意分辨率的去噪。
- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)：在 2D 位置编码框架下分析特殊 token（CLS、register）的位置赋值策略。
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)：引入 M-RoPE 同时编码时间、行、列三轴位置，将 2D RoPE 推广到视频。


---

## 17. Rotary Position Embedding (RoPE)

- 难度：MEDIUM
- 分类：模型架构
- 链接：https://llmforge.cn/problems/rope

### 题目描述

实现旋转位置编码（RoPE）。

RoPE 通过成对旋转查询和键向量来编码位置信息，利用点积性质实现相对位置感知。

**签名:** `apply_rope(q, k) -> (Tensor, Tensor)`

**参数:**
- `q` — 查询张量 (B, S, D)
- `k` — 键张量 (B, S, D)

**返回:** 旋转后的 (q, k) 元组，形状不变

**约束:**
- 按奇偶对分割，使用 `angles = pos * 1/(10000^(2i/D))` 旋转
- 必须保持向量范数不变
- 点积应仅依赖于相对位置

**示例:**

```python
import torch
q = torch.randn(2, 8, 64)
k = torch.randn(2, 8, 64)
q_rot, k_rot = apply_rope(q, k)
```

**测试样例格式：**

```input-schema
q | torch.Tensor | 查询张量 Q
k | torch.Tensor | 键张量 K
```

```output-schema
q_rot | torch.Tensor | 旋转后的 Q，形状同输入
k_rot | torch.Tensor | 旋转后的 K，形状同输入
```

### 知识解析

## Rotary Position Embedding（RoPE）：把位置编码为旋转

### 1. 提出背景

绝对位置编码（正弦或可学习）把位置信息加到嵌入上，模型必须从「内容 + 位置」的混合信号中分离两者。相对位置编码（如 T5 的 bias、Shaw 等的 relative attention）需要在注意力分数中额外引入可学习偏置矩阵，增加参数与计算。两者都未能在「不增加参数 + 显式相对位置 + 外推友好」三个目标上同时满足。

[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) 提出 RoPE：把位置作用从嵌入端移到 $Q, K$ 上，以正交旋转矩阵的形式注入。LLaMA、Mistral、Qwen、GPT-NeoX 等绝大多数现代 LLM 已将 RoPE 设为默认位置编码。

### 2. 核心思想

RoPE 的核心要求是设计一个函数 $f(q, m)$，使得旋转后的 $Q, K$ 内积仅依赖相对位置 $m - n$：

$$\langle f(q, m),\, f(k, n) \rangle = g(q, k, m - n)$$

二维情形下，把 $q \in \mathbb{R}^2$ 视为复数 $q = q_0 + i q_1$，定义 $f(q, m) = q \cdot e^{i m \theta}$（即旋转）。内积变为：

$$\langle q\, e^{im\theta}, k\, e^{in\theta} \rangle = \text{Re}(q\bar k\, e^{i(m-n)\theta})$$

确实只依赖 $m - n$。高维情形下，把 $\mathbb{R}^d$ 分解为 $d/2$ 个二维子空间，每个子空间用不同频率 $\theta_i$ 旋转，即得到 RoPE。

### 3. 数学定义

频率：

$$\theta_i = \text{base}^{-2i/d},\quad i = 0, 1, \ldots, d/2 - 1$$

通常 $\text{base} = 10^4$。对位置 $m$ 处的 $Q$ 向量，按相邻维度对成 $d/2$ 个 2D 块，第 $i$ 块旋转 $m\theta_i$ 弧度：

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

等价的矩阵形式：$\tilde q = R_m q$，其中 $R_m \in \mathbb{R}^{d \times d}$ 为块对角矩阵。注意力分数：

$$\tilde q_m^\top \tilde k_n = q^\top R_m^\top R_n k = q^\top R_{n-m} k$$

利用旋转矩阵 $R_m^\top R_n = R_{n-m}$ 的群性质，分数严格只依赖相对位置 $n - m$。

### 4. 关键设计

**(1) 作用在 $Q, K$ 而非 $V$。** RoPE 的相对位置性质来自旋转矩阵的群结构 $R_m^\top R_n = R_{n-m}$，仅在 $Q^\top K$ 中成立。若同样旋转 $V$，输出会显式依赖绝对位置 $m$，破坏相对位置不变性。

**(2) 正交性保证范数不变。** $R_m$ 是正交矩阵，$\|R_m q\| = \|q\|$。这意味着 RoPE 不改变 $Q, K$ 的范数，不影响 softmax 的尺度，可直接替换原有位置编码而无需调节温度。

**(3) 频率谱选择。** $\theta_i = 10^{4 \cdot (-2i/d)}$ 在 $i = 0$ 处为 1（最高频，周期 $2\pi$），在 $i = d/2 - 1$ 处接近 $10^{-4}$（最低频）。该谱覆盖了从 token 级到长程的位置依赖；改变 base 可在外推时调整频率分布（见 NTK-aware RoPE）。

**(4) 没有可学习参数。** RoPE 是纯几何变换，所有「参数」都来自固定的 $\theta_i$。这一性质使 RoPE 极易部署：模型在新长度上推理无需再训练任何位置参数。

### 5. 复杂度与显存

预计算 $\cos m\theta_i$ 与 $\sin m\theta_i$ 表，大小 $S \cdot d/2 \cdot 4\,\text{B} \cdot 2$。$S = 4096, d = 128$ 时约 $2.1\,\text{MB}$。每次前向旋转 $Q$ 与 $K$，FLOPs 为 $O(B S d)$，相对 $O(B S^2 d)$ 的注意力主体可忽略。

相比可学习绝对位置编码（参数 $S \cdot d_\text{model}$，限制最大长度），RoPE 不引入参数，理论上支持任意长度（外推质量需配合 NTK-aware 或 YaRN 调整）。

### 6. 与其他位置编码对比

| 方案 | 参数 | 相对位置 | 范数保持 | 外推 |
|---|---|---|---|---|
| Sinusoidal PE | 0 | 隐式 | 加法噪声 | 一般 |
| Learned Absolute | $S \cdot d$ | 否 | 加法噪声 | 受训长度限 |
| T5 Relative Bias | 桶数 $\cdot h$ | 显式 | 否 | 一般 |
| ALiBi | 0 | 显式（线性衰减） | 否 | 优 |
| RoPE | 0 | 显式（旋转） | 是 | 好（搭配 NTK） |

### 7. 实现要点

(1) 旋转作用在多头维度内的每个 $d_h$ 维向量上，不是 $d_\text{model}$；$\theta$ 索引按 head dim 计算。

(2) 实现时通常采用 even-odd split：`q_even = q[..., 0::2]`、`q_odd = q[..., 1::2]`，然后用 `q_rot_even = q_even * cos - q_odd * sin`。也有 half-rotation 实现（前一半与后一半交叉），数学等价但权重转换不通用，开源模型需注意保持一致。

(3) `cos, sin` 表应作为 buffer 注册，避免每步重算；同时支持按当前序列长度切片，与 KV cache 配合。

(4) 自回归生成中每生成一个 token，只需对当前位置的 $Q, K$ 应用 RoPE；historical $K$ 已在 cache 中按其位置旋转完毕。

(5) 多头中所有头共享同一 $\theta_i$ 序列。某些变体（如 GPT-NeoX）只对 head dim 的前 $\rho \cdot d_h$ 维施加 RoPE，后半保持不变，称为 partial RoPE，旨在保留部分维度做非位置敏感计算。

### 8. 主要扩展方向

- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)：通过线性内插 $m \to m/s$ 扩展上下文，简单且有效。
- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)：结合 NTK-aware 与 ramp 函数，把外推因子推至 64 倍。
- [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)：用进化搜索为每个 RoPE 维度学习独立缩放，扩展至 2 M 上下文。
- [Round and Round We Go! What makes Rotary Positional Encodings useful?](https://arxiv.org/abs/2410.06205)：理论分析 RoPE 各频率维度在 LLaMA 等模型中的实际作用。


---

## 18. Implement RMSNorm

- 难度：MEDIUM
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/rmsnorm

### 题目描述

实现 RMSNorm（均方根层归一化）。

RMSNorm 是 LayerNorm 的简化替代，跳过均值减法，仅通过激活值的均方根进行归一化。

**签名:** `rms_norm(x, weight, eps=1e-6) -> Tensor`

**参数:**
- `x` — 输入张量 (..., D)
- `weight` — 可学习的缩放参数 (D,)
- `eps` — 数值稳定性的 epsilon

**返回:** 归一化后的张量，形状与 x 相同

**约束:**
- `RMS(x) = sqrt(mean(x^2) + eps)` 沿最后一维
- 输出：`x / RMS(x) * weight`

**示例:**

```python
import torch
x = torch.randn(2, 8)
weight = torch.ones(8)
out = rms_norm(x, weight)
# result shape: torch.Size([2, 8])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
weight | torch.Tensor | 参数 weight
```

```output-schema
out | torch.Tensor | RMSNorm 输出，形状同输入；x / RMS(x) * weight
```

### 知识解析

## RMSNorm 均方根层归一化

### 1. 提出背景

LayerNorm 同时减去均值、除以标准差，再做仿射：

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$$

[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) 经实证分析发现：均值减法对训练稳定性的贡献远小于方差归一化；去掉均值减法后训练效果几乎不变，但每层节省约 $7\% \sim 10\%$ 的计算时间，且实现更简单。RMSNorm 因此成为 LLaMA、Mistral、Gemma 等现代 LLM 的默认归一化方式。

设 $d = 4096$，一次 LayerNorm 需要两次约简（均值、方差）；RMSNorm 仅需一次（平方和），在带宽受限的归一化算子上节省可观。

### 2. 核心思想

仅用激活的均方根（root mean square）做归一化：

$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$$

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\text{RMS}(x)^2 + \varepsilon}} = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \varepsilon}}$$

相比 LayerNorm，去除两处：均值减法、偏置 $\beta$。仅保留缩放参数 $\gamma$。这一简化保留了"控制激活尺度"的核心功能，舍弃了"对齐分布中心"的次要功能。

### 3. 数学定义

对 $x \in \mathbb{R}^{\dots \times d}$，沿最后一维：

$$r = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}$$

$$y_i = \gamma_i\, \frac{x_i}{r}$$

参数量 $d$（仅 $\gamma$），LayerNorm 为 $2d$（$\gamma, \beta$）。复杂度 $O(BSd)$，约简次数从 LayerNorm 的两次（均值 + 方差）降至一次（平方和），实际加速约 $10\% \sim 15\%$。

### 4. 关键设计

**(1) 移除均值减法。**

原论文的核心实证：在 Transformer 各种规模下，去除均值减法后模型最终损失与 LayerNorm 相差在标准差范围内。直观解释：现代 Transformer 在 self-attention 与 FFN 的线性投影中已经允许学习偏置等价物，均值对齐由网络其余部分自然吸收。

**(2) 移除偏置 $\beta$。**

$\beta$ 仅平移激活，可被下游线性层的偏置吸收。LLaMA 进一步去除所有线性层偏置，使整个网络的"平移"由数据驱动而非显式参数；这一去偏置实践与 RMSNorm 配合，整个网络的归一化—线性管线高度简洁。

**(3) $\varepsilon$ 放在开方内。**

形式为 $\sqrt{\text{RMS}^2 + \varepsilon}$ 而非 $\text{RMS} + \varepsilon$。前者在 $x \to 0$ 时给出有限正数，梯度对 $\sum x_i^2$ 仍可定义；后者在 $\text{RMS} \to 0$ 时仍除以零附近的小数，数值不稳。$\varepsilon$ 通常取 $10^{-6}$，比 LayerNorm 的 $10^{-5}$ 更小，因为不存在"$\sigma^2 \to 0$ 但 $\mu \ne 0$"导致的中心化失效场景。

**(4) 与 Pre-LN 配合。**

RMSNorm 仅在 Pre-LN 结构中使用：

$$y = x + \text{SubLayer}(\text{RMSNorm}(x))$$

Post-LN 加 RMSNorm 在深层易发散，因为缺乏均值对齐使得残差流的 mean 漂移无人纠正。Pre-LN 通过残差恒等通道隔离了这一影响。

### 5. 参数与计算

以 LLaMA-7B 配置（$d = 4096$、$L = 32$ 层）为例。每层包含两个 RMSNorm（attention 前、FFN 前），共 $64$ 个 RMSNorm：

$$P_\text{rmsnorm} = 64 \cdot 4096 = 2.62 \times 10^5$$

相对模型总参数 $\sim 7 \times 10^9$ 可忽略。FLOPs 节省：单次 LayerNorm 约 $8 BSd$，单次 RMSNorm 约 $5 BSd$，相对节省 $\sim 37\%$。在端到端训练中归一化层占总 FLOPs 约 $1\%$，故端到端加速约 $0.4\%$；但归一化层是 memory-bound，实际 wall-clock 加速可达 $1\% \sim 2\%$。

### 6. 推理与混合精度

RMSNorm 不维护 running stats，训练与推理一致；这一性质继承自 LayerNorm。混合精度训练中，平方和与开方应在 fp32 下计算（避免 fp16 累加溢出），仿射可保持 fp16：

```
r = sqrt(mean(x.float() ** 2, dim=-1, keepdim=True) + eps).to(x.dtype)
return (x / r) * gamma
```

NVIDIA Apex、PyTorch 2.x 均提供 `fused_rmsnorm` kernel，将平方求和、开方、缩放融合成单次内存读写。

### 7. 与其他归一化的对比

| 方法 | 减均值 | 除方差/RMS | 偏置 $\beta$ | 可学习参数 | 约简次数 |
|---|---|---|---|---|---|
| BatchNorm | 是 | 是 | 是 | $2C$ | 2 |
| LayerNorm | 是 | 是 | 是 | $2d$ | 2 |
| RMSNorm | 否 | 是（RMS） | 否 | $d$ | 1 |
| ScaleNorm | 否 | 是（全局 L2） | 否 | $1$ | 1 |

### 8. 实现要点

(1) 使用 `x.pow(2).mean(dim=-1, keepdim=True)` 而非 `(x**2).sum()/d`，前者在不同 $d$ 下接口一致。

(2) `weight` 参数（即 $\gamma$）形状为 $(d,)$，与 $(B, S, d)$ 张量自动广播；初始化为全 $1$，使训练初期 RMSNorm 退化为纯归一化。

(3) 混合精度训练中，统计量计算必须 upcast 到 fp32：`x.float().pow(2).mean(...)`。fp16 直接累加 $d = 4096$ 个平方值会溢出（上限约 $6.5 \times 10^4$）。

(4) 在 GGUF/GGML 格式（llama.cpp）中，$\gamma$ 通常单独以 fp32 保存，即使权重整体量化为 INT4；归一化对精度敏感。

(5) 与 RoPE、SwiGLU 配合时无特殊约束，三者可独立切换。

### 9. 主要扩展方向

- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)：将 RMSNorm 作为开源 LLM 的默认归一化。
- [Mistral 7B](https://arxiv.org/abs/2310.06825)：在 RMSNorm 基础上加入 sliding window attention 与 grouped-query attention。
- [Gemma: Open Models Based on Gemini Research and Technology](https://arxiv.org/abs/2403.08295)：RMSNorm 与 GeGLU 的组合实践。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：理论分析 Pre-LN 稳定性，为 RMSNorm 取代 LayerNorm 提供基础。
- [DeepNorm: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)：归一化系数的进一步调度，可与 RMSNorm 结合扩展至千层。


---

## 19. Ring Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/ring-attention

### 题目描述

实现环形注意力（单机模拟）。

环形注意力通过将 Q/K/V 分布在环形拓扑的设备上实现序列并行。每个设备持有一个 Q 分块，K/V 分块在环上轮转，用 online softmax 累加注意力输出。

**签名:** `ring_attention(Q, K, V, num_devices) -> Tensor`

**参数:**
- `Q, K, V` — 形状 `(B, S, D)` 的张量，S 可被 num_devices 整除
- `num_devices` — 虚拟环参与者数量

**返回:** 输出张量 `(B, S, D)`，数值上等价于标准注意力

**算法:**
1. 沿 S 维将 Q, K, V 分成 `num_devices` 个分块
2. 对每个 Q 分块（设备 i），遍历所有 K/V 分块（环形顺序）
3. 用 online softmax 累加（跟踪运行最大值和归一化因子）
4. 重新拼接输出分块

**示例:**

```python
import torch
B, S, D = 2, 8, 16
Q = torch.randn(B, S, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
out = ring_attention(Q, K, V, num_devices=2)
# result shape: torch.Size([2, 8, 16])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | 环形注意力输出，形状 (B, S, D)；分块累积 + softmax 在线归一
```

### 知识解析

## Ring Attention：环形分布式注意力

### 1. 提出背景

Flash Attention 已经把单卡注意力显存从 $O(S^2)$ 降到 $O(S)$，但当上下文长度推到百万级（$S = 10^6$）时，仅 Q/K/V 张量本身就有：

$$M_{Q,K,V} = 3 \cdot B \cdot S \cdot d \cdot \text{dtype}$$

$B = 1, d = 4096, \text{dtype} = 2\,\text{B}$ 时已达 $\approx 24.6\,\text{GB}$，单卡承载不下，必须沿序列维做分布式切分。但每个设备只持有局部 K/V，怎么完成"每个 query 看到全序列"的注意力？

[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) 给出的方案：把 $N$ 个设备组成环形拓扑，每设备持有 $1/N$ 的 Q/K/V 分块。$N$ 轮迭代中每个设备的 Q 块保持不动，K/V 块在环上顺时针轮转；每轮本地完成 Q 与当前 K/V 的部分注意力，用 Flash Attention 的在线 softmax 累加。通信与计算重叠：算第 $r$ 轮时同步发起第 $r+1$ 轮的 K/V 传输。

### 2. 算法描述

记 $N$ 为环上设备数，$N \mid S$，块大小 $B_\text{blk} = S / N$。设备 $i$ 初始持有 $Q^{(i)}, K^{(i)}, V^{(i)}$。每轮 $r$ 设备本地完成 $Q^{(i)}$ 与当前 K/V（来自原始位置 $(i+r) \bmod N$）的注意力，用在线 softmax 累加 $m^{(i)}, \ell^{(i)}, O^{(i)}$；轮末通过 `ring_send_recv` 把 K/V 传给下家、从上家取新块。$N$ 轮后每个设备的 $O^{(i)}$ 即 $Q^{(i)}$ 关于全序列 K/V 的注意力结果。整条流水线与 Flash Attention 的 K/V 分块在线 softmax 完全同构，只把"SRAM ↔ HBM"换成了"设备 i ↔ i+1"的网络通信。

### 3. 关键设计

**(1) 通信–计算重叠。**

每轮的传输与本地 attention 计算并行。当计算时间 $\ge$ 通信时间，整体延迟与单卡分块注意力相同。块大小 $B_\text{blk}$ 必须足够大（论文实测 $\ge 1024$ 在 InfiniBand 200 Gb/s 上可达 $> 90\%$ 计算占比）。

**(2) 数学等价性来自在线 softmax。**

每个设备看到的"局部 max"未必是全局 max，但在线 softmax 的重缩放机制保证最终归一化结果与一次性算完整个 $QK^\top$ 完全一致。

**(3) 内存复杂度按设备线性下降。**

$$M_\text{per device} = O(S / N + B_\text{blk}^2)$$

$S = 10^6, N = 64$ 时单设备只需承载 $\approx 15625$ 长度的 K/V，可在 80GB GPU 上完成。

**(4) 与 Flash Attention 的关系。**

Ring Attention 把 Flash 的"K/V 分块"从单卡 SRAM 扩到跨卡 ring；两者可叠加：设备内部用 Flash 做 SRAM 级 tiling，设备之间用 Ring 做 NVLink/IB 级 tiling。

### 4. 通信复杂度

每轮发送 $B_\text{blk} d \cdot 2$ 元素，$N$ 轮总通信：

$$\text{Comm} = 2 S d \cdot \text{dtype}$$

与 $N$ 无关——环形拓扑相对全对全通信的关键优势：总流量恒定，每轮只发给单一邻居，充分利用环带宽。

### 5. 教学实现（单机模拟）

```python
def ring_attention(Q, K, V, num_devices):
    B, S, D = Q.shape; block = S // num_devices
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(Q)
    m = torch.full((B, S, 1), float('-inf'))
    l = torch.zeros(B, S, 1)
    for i in range(num_devices):
        Kj, Vj = K[:, i*block:(i+1)*block], V[:, i*block:(i+1)*block]
        Sij = (Q @ Kj.transpose(-2, -1)) * scale
        m_new = torch.maximum(m, Sij.max(-1, keepdim=True).values)
        Pij = torch.exp(Sij - m_new); alpha = torch.exp(m - m_new)
        l = alpha * l + Pij.sum(-1, keepdim=True)
        out = alpha * out + Pij @ Vj
        m = m_new
    return out / l
```

单机模拟版 Q 持有完整 $S$ 长度，便于直接验证与标准注意力的数值一致；真实分布式版 Q 也按设备切分。`num_devices` 必须整除 $S$。算子与 Flash Attention 完全同构。

### 6. 实现要点（分布式版）

(1) 物理上常用 NCCL 的 `send/recv`，相邻设备建立双向 NVLink 或 IB 通道。

(2) 通信与计算用流异步，最后再统一同步。

(3) 因果场景下设备 $i$ 与远端 K/V 块 $j > i$ 的部分被全屏蔽，可直接跳过，节省一半通信。

(4) 反向按环形顺序进行，每个设备保留正向的 $m, \ell$ 用于反算。

(5) 与张量并行正交，可同时使用：$N_\text{tp} \times N_\text{ring}$ 卡组成 2D 网格。

### 7. 与相关并行方法对比

| 方法 | 切分维 | 通信模式 | 适用场景 |
|---|---|---|---|
| Tensor Parallel | hidden / head | All-reduce | 单层放不下 |
| Pipeline Parallel | layer | P2P | 模型层数多 |
| Sequence Parallel | seq（LN 等） | All-gather | 激活显存 |
| Ring Attention | seq（attention） | ring send/recv | 长上下文 |
| Context Parallel | seq | All-to-all + ring | 与 TP/SP 组合 |

### 8. 主要扩展方向

- [Striped Attention: Faster Ring Attention for Causal Transformers](https://arxiv.org/abs/2311.09431)：因果场景下把块按 stripe 重排。
- [LongNet: Scaling Transformers to 1,000,000,000 Tokens](https://arxiv.org/abs/2307.02486)：dilated attention 与 Ring 结合。
- [Blockwise Parallel Transformer for Long Context Large Models](https://arxiv.org/abs/2305.19370)：Ring 的前作。
- [Context Parallelism for Scalable Million-Token Inference](https://arxiv.org/abs/2411.01783)：工业级 Ring 推理实现。

Ring Attention 把百万级上下文从理论可能变成工程现实，是当前长上下文训练的核心并行原语。


---

## 20. Bradley-Terry Reward Model Loss

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/reward-model

### 题目描述

实现基于 Bradley-Terry 偏好模型的标准 RLHF 奖励模型训练损失。

给定选中和拒绝响应的隐藏状态，将其投影为标量奖励并计算偏好损失。

**签名:** `reward_model_loss(chosen_hidden, rejected_hidden, reward_head) -> Tensor`

**参数:**
- `chosen_hidden` — 选中响应的最后一个 token 隐藏状态 (B, D)
- `rejected_hidden` — 拒绝响应的最后一个 token 隐藏状态 (B, D)
- `reward_head` — 投影到标量奖励的线性层权重 (D, 1)

**返回:** 标量损失张量

**公式:**
1. `r_chosen = chosen_hidden @ reward_head` — 形状 (B, 1)
2. `r_rejected = rejected_hidden @ reward_head` — 形状 (B, 1)
3. `loss = -mean(log(sigmoid(r_chosen - r_rejected)))`

**约束:** 手动实现 sigmoid — `σ(x) = 1 / (1 + exp(-x))` — 不得使用库函数。

**示例:**

```python
import torch
B, D = 4, 16
chosen = torch.randn(B, D)
rejected = torch.randn(B, D)
head = torch.randn(D, 1)
loss = reward_model_loss(chosen, rejected, head)
```

**测试样例格式：**

```input-schema
chosen_hidden | torch.Tensor | 参数 chosen_hidden
rejected_hidden | torch.Tensor | 参数 rejected_hidden
reward_head | torch.Tensor | 参数 reward_head
```

```output-schema
loss | torch.Tensor | 标量 reward bradley-terry 损失；-logσ(r_chosen - r_rejected)
```

### 知识解析

## Bradley-Terry 奖励模型损失

### 1. 提出背景

RLHF 的第二阶段需要训练一个奖励模型 $r_\phi: (x, y) \to \mathbb{R}$，将一段「prompt + response」映射为标量分数。该奖励将用于 PPO 阶段的策略优化。直接让人类标注奖励数值不可行：标注者对绝对分数的尺度不一致，且分数难以稳定校准。但人类对「在两个回答中选哪个更好」的判断噪声较低，因此 [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) 选择以**偏好对**而非绝对分数训练奖励模型。

数据格式：$(x, y_w, y_l)$，其中 $y_w$（chosen）被标注者偏好于 $y_l$（rejected）。问题转化为：如何用一个标量函数 $r_\phi$ 拟合这些偏好。

### 2. 核心思想：Bradley-Terry 模型

Bradley-Terry 是经典的成对比较概率模型，假设个体 $i$ 战胜 $j$ 的概率为

$$P(i \succ j) = \frac{\exp(s_i)}{\exp(s_i) + \exp(s_j)} = \sigma(s_i - s_j)$$

将「个体」替换为「response」，「分数」替换为奖励 $r_\phi(x, y)$，便得到

$$P(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)$$

对偏好数据集 $\mathcal{D}$ 取负对数似然，即为奖励模型损失：

$$\mathcal{L}_\text{RM}(\phi) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\log\sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$

### 3. 数学定义与实现

记隐藏状态维度为 $D$，batch 大小为 $B$。$r_\phi$ 通常实现为「预训练 LLM + 一个标量头」：

$$r_\phi(x, y) = w^\top h_\text{last}(x, y) + b$$

其中 $h_\text{last}(x, y) \in \mathbb{R}^D$ 是最后一个非 padding token 的隐藏状态，$w \in \mathbb{R}^{D}$、$b \in \mathbb{R}$ 是新增的回归头参数。参考实现接口接受已经计算好的 chosen / rejected 隐藏状态：

$$r_w = h_w\, W,\quad r_l = h_l\, W,\quad W \in \mathbb{R}^{D \times 1}$$

损失：

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \sigma(r_w^{(i)} - r_l^{(i)})$$

手动实现 $\sigma(x) = 1/(1 + e^{-x})$ 时建议使用数值稳定形式：

$$\log\sigma(x) = -\log(1 + e^{-x}) = -\text{softplus}(-x)$$

直接调用 `log(sigmoid(x))` 在 $x \ll 0$ 时容易得到 $\log 0 = -\infty$。

### 4. 关键设计

**(1) 同一 batch 共享 backbone，不复制权重。** 训练时把 chosen 和 rejected 拼成 $2B$ 的 batch 单次前向，再 split 为 $r_w, r_l$。这避免了对模型参数做两份梯度累加，显存占用与一次正常前向相当。

**(2) 标量头初始化。** $w$ 通常以小标准差正态初始化（$\sigma \sim 1/\sqrt{D}$），并将 $b$ 置零；如果初始化方差过大，会导致 $r_w - r_l$ 数值过大、$\sigma$ 饱和，从而梯度消失。

**(3) Backbone 来源。** $r_\phi$ 的 backbone 一般取 SFT 之后的模型而非纯预训练模型，因为 SFT 后模型对指令格式有了基本响应，奖励分布更稳定。回归头从零训练，backbone 部分以较小学习率联合微调（典型 $10^{-6}$）。

**(4) 中心化与方差控制。** 训练完成后的奖励分布若均值偏离 $0$，会影响 PPO 阶段 advantage 的尺度。多数实现会在最后一个 epoch 后做一次「在验证集上减去均值」的后处理，使 $\mathbb{E}[r] \approx 0$。

### 5. 与替代方案的对比

| 方法 | 标注成本 | 损失形式 | 输出 |
|---|---|---|---|
| 绝对评分回归 | 高，尺度不一致 | MSE | 标量 |
| Bradley-Terry（本方法） | 中，仅需排序 | $-\log\sigma$ | 标量 |
| Plackett-Luce（多项排名） | 高，需要全排序 | 多项 softmax | 标量 |
| Margin Ranking | 中 | $\max(0, r_l - r_w + m)$ | 标量 |

Bradley-Terry 与 Margin Ranking 的核心差异在于：前者损失对所有差值非零（梯度始终存在），后者只在 $r_w - r_l < m$ 时产生梯度，更类似 hinge loss。

### 6. 推理与部署考虑

奖励模型在 PPO 阶段以 `eval()` 模式运行，仅做前向。其计算量与策略模型同等，是 PPO 阶段总算力的主要来源之一。常见优化包括：（a）将 $r_\phi$ 量化为 8 bit / 4 bit；（b）使用更小的 backbone（如以 1.5B 奖励模型监督 7B 策略）；（c）训练「pairwise reward model」直接输出 $r_w - r_l$，跳过两次独立前向。

### 7. 损失的梯度直观

对单条样本求梯度：

$$\frac{\partial \mathcal{L}}{\partial r_w} = -\sigma(r_l - r_w),\qquad \frac{\partial \mathcal{L}}{\partial r_l} = \sigma(r_l - r_w)$$

当 $r_w \gg r_l$（模型已能正确区分）时梯度趋于 $0$；当 $r_w \approx r_l$（最不确定）时梯度模长达到 $1/2$。这一性质天然实现了对「困难偏好对」的聚焦。

### 8. 实现要点

(1) 选取「最后一个非 padding token」的位置需根据 attention mask 计算，简单地取 `hidden[:, -1, :]` 会因为 right-padding 而错误。

(2) chosen 与 rejected 通常长度不同。若拼接进同一 batch，需 padding 到统一长度并配合 attention mask；分别前向也可，但 batch normalization 类操作的统计量会不一致。

(3) 训练数据中若存在「极端 rejected」（如严重违规回答），其 $r_l$ 可能被推到很低，导致后续 PPO 中 advantage 出现 long tail；常用做法是裁剪 $r \in [-10, 10]$。

(4) 部分实现会在损失中加入「margin」项：$-\log\sigma((r_w - r_l) - m)$，让模型只关注差距未达到 $m$ 的样本，等价于 label smoothing 的偏好版本。

(5) 验证集准确率（pairwise accuracy）应稳定在 0.65 以上，否则 PPO 阶段几乎无法获得有效信号；超过 0.8 时则要警惕过拟合到标注者偏好。

### 9. 主要扩展方向

- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)：用 AI 生成偏好对训练奖励模型，降低人工标注成本。
- [Process Reward Model](https://arxiv.org/abs/2305.20050)：对回答的中间步骤分别打分，而非只对最终答案打整体分。
- [Pairwise Preference Reward Model](https://arxiv.org/abs/2403.10704)：直接输出 $r_w - r_l$，将差值视为一个分类问题，简化训练目标。
- [Reward Model Ensembles Help Mitigate Overoptimization](https://arxiv.org/abs/2310.02743)：用多个奖励模型的平均缓解 PPO 中的 reward hacking。
- [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020)：让策略模型自身充当奖励模型，省去独立 RM 训练阶段。

Bradley-Terry 奖励模型自 InstructGPT 起便是 RLHF pipeline 的标准组件，DPO、GRPO 等无需显式 RM 的方法也大量借鉴其偏好建模思路。


---

## 21. 向量检索打分（RAG）

- 难度：EASY
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/retrieval-scoring

### 题目描述

实现向量检索打分函数。

在 RAG（检索增强生成）中，需要计算查询向量与文档向量库之间的相似度并返回 Top-K 结果。

**签名:** `retrieval_topk(query, doc_embeds, k=5) -> (Tensor, Tensor)`

**参数:**
- `query` — 查询向量 (D,) 或 (B, D)
- `doc_embeds` — 文档向量库 (N, D)
- `k` — 返回的 Top-K 数量

**返回:** `(scores, indices)`
- `scores` — Top-K 相似度分数
- `indices` — Top-K 文档索引

**约束:**
- 使用余弦相似度
- 先 L2 归一化

**示例:**

```python
import torch

query = torch.randn(64)
docs = torch.randn(1000, 64)
scores, indices = retrieval_topk(query, docs, k=5)
# scores.shape = (5,), indices.shape = (5,)
```

**测试样例格式：**

```input-schema
query | torch.Tensor | 查询向量，形状 (D,)
doc_embeds | torch.Tensor | 文档 embedding，形状 (N, D)
k | int | 返回 top-k
```

```output-schema
scores | torch.Tensor | top-k 相似度分数，形状 (k,)
indices | torch.Tensor | top-k 文档索引，形状 (k,)
```

### 知识解析

## 向量检索打分：RAG 的相似度核心

### 1. 提出背景

LLM 上下文窗口虽已扩展到 $10^5$ 至 $10^6$ token 量级，但把整库文档塞进 prompt 仍不现实：第一，prefill 显存与延迟随 $S$ 线性增长；第二，模型对 prompt 中段内容的召回率显著低于头尾（lost-in-the-middle 现象）。检索增强生成（RAG）把知识库压缩为向量索引，每次仅取 Top-K 最相关文档作为上下文。

形式化地，给定查询 $q \in \mathbb{R}^D$ 与文档库 $\mathcal{D} = \{d_1,\ldots,d_N\}, d_i \in \mathbb{R}^D$，检索阶段的目标是：

$$\text{TopK}(q, \mathcal{D}) = \underset{i \in [N]}{\text{argTopK}}\; \text{sim}(q, d_i)$$

打分函数 $\text{sim}$ 的选取直接决定召回质量。

### 2. 核心思想

主流做法采用余弦相似度，因其同时满足三个性质：与向量模长无关（embedding 模型常按行归一化输出），有界于 $[-1, 1]$（便于做阈值过滤），以及与点积在归一化空间中等价（允许复用 GEMM 实现）。

$$\text{cos}(q, d) = \frac{q \cdot d}{\|q\|_2 \, \|d\|_2}$$

若先对 $q$、$d$ 做 L2 归一化得到 $\tilde q, \tilde d$，则：

$$\text{cos}(q,d) = \tilde q^\top \tilde d$$

在归一化空间中，余弦相似度退化为点积，可用高度优化的 BLAS GEMM 完成大规模相似度计算。

### 3. 数学定义

给定查询批 $Q \in \mathbb{R}^{B \times D}$、文档矩阵 $D \in \mathbb{R}^{N \times D}$：

$$\tilde Q = Q / \|Q\|_2,\qquad \tilde D = D / \|D\|_2$$

$$S = \tilde Q\, \tilde D^\top \in \mathbb{R}^{B \times N}$$

$$\text{scores}, \text{indices} = \text{TopK}(S, k, \text{dim}=-1)$$

复杂度为 $O(BND + BN\log k)$。在 $N = 10^6$、$D = 768$、$B = 1$ 时，单次 GEMM 约 $7.68 \times 10^8$ FLOPs，约几毫秒；当 $N$ 上升至 $10^9$ 量级，则必须借助近似最近邻索引（ANN）。

### 4. 关键设计

(1) **L2 归一化的位置**。归一化必须在打分前完成，否则不同模长的向量会主导排序。归一化也应在写入索引前完成而非每次查询时计算，可省去 $O(ND)$ 的运行时开销。

(2) **维度选择**。常见 $D \in \{384, 768, 1024, 1536\}$。维度越大、表示越精细但存储与算力成本上升。压缩维度的方法包括 PCA、Matryoshka representation（[Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)），后者训练时让前若干维已经自成一组有效表示，运行时按需截取。

(3) **打分函数选择**。点积适合 InnerProduct 索引（不归一化），可让模型用模长编码「重要度」；余弦更鲁棒但去除了模长信息。L2 距离 $\|q-d\|^2 = 2 - 2 q^\top d$（归一化后）与余弦单调一致，故三者排序结果在归一化前提下一致。

(4) **Top-K 的实现**。`torch.topk` 在最后一维上做 partial sort，复杂度 $O(N \log k)$，比完整排序 $O(N \log N)$ 快。对大批量查询，应一次性把 $Q D^\top$ 做完，再统一 TopK，避免逐查询循环。

### 5. 复杂度与显存

设 $N = 10^6$、$D = 768$、float32：

$$M_D = N \cdot D \cdot 4 = 3.07 \times 10^9\,\text{B} \approx 2.86\,\text{GB}$$

float16 减半为 $\approx 1.43\,\text{GB}$。GEMM 显存峰值为 $\max(BN, ND) \cdot 4$，$B = 1$ 时由 $ND$ 主导，可常驻显存。若 $N$ 达到 $10^9$，则线性扫描每次需要约 $3\,\text{TB}$ 数据搬运，必须用 ANN 把检索量降到 $O(\sqrt N)$ 或 $O(\log N)$。

### 6. 与生成阶段的衔接

检索阶段返回 Top-K 文档后，常见拼接策略：

(1) **直接拼接（vanilla RAG）**。把文档原文按相关性顺序拼到 prompt 顶端。

(2) **重排序（rerank）**。使用 cross-encoder 在小候选集上重新打分，召回精度显著提升。

(3) **多轮检索**。生成中再触发新查询（[Self-Ask](https://arxiv.org/abs/2210.03350)、ReAct 类范式），适合多跳问答。

(4) **过滤阈值**。若最高分仍低于阈值，返回「无信息可用」以防止幻觉。

### 7. 与其它检索范式的对比

| 方法 | 表示 | 索引复杂度 | 适用场景 |
|---|---|---|---|
| BM25 | 稀疏 BoW | 倒排表 $O(\log N)$ | 关键词匹配 |
| Dense Retrieval | 稠密向量 | 暴力 $O(N)$ 或 ANN | 语义匹配 |
| Hybrid | BM25 + dense | 双路融合 | 综合两者优势 |
| ColBERT | token-level 稠密 | MaxSim 后聚合 | 细粒度匹配 |
| Cross-Encoder | 联合 q,d 编码 | $O(N)$ 全打分 | 精排序 |

dense retrieval 的代表工作为 [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)，ColBERT 为 [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)。

### 8. 实现要点

(1) `F.normalize` 默认在 `dim=-1` 上归一化，且会自动避除以 0；若用 `q / q.norm()` 自实现，需要 `+ 1e-12` 防止 NaN。

(2) 查询向量与文档向量必须由同一模型（或对齐的双塔模型）生成；混用不同 embedding 模型会让相似度毫无意义。

(3) 批量打分时 `q @ d.T` 中 `d` 的形状是 $(N, D)$，转置后变为 $(D, N)$；若文档库以 $D \times N$ 的连续布局存储，可省去转置开销。

(4) Top-K 不能简单取 $k = \min(k, N)$，否则当 $N < k$ 时会越界；建议在调用 `topk` 前 `k = min(k, scores.size(-1))`。

(5) ANN 检索通常返回近似 Top-K，需要在生产中评估 recall@k 而非简单依赖 ANN 库的默认参数。

### 9. 主要扩展方向

- [REALM: Retrieval-Augmented Language Model Pre-Training](https://arxiv.org/abs/2002.08909) 把检索器与生成器联合训练。
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) 提出 RAG 框架并系统化评估。
- [Atlas: Few-shot Learning with Retrieval Augmented Language Models](https://arxiv.org/abs/2208.03299) 在少样本场景下结合检索与生成。
- [In-Context Retrieval-Augmented Language Models](https://arxiv.org/abs/2302.00083) 不改模型权重，仅在解码时动态注入检索结果。

向量检索打分是 RAG 工作流的入口；理解其复杂度与归一化行为，是构建可靠检索系统的前提。

---

## 22. Implement ReLU

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/relu

### 题目描述

实现 ReLU 激活函数。

ReLU（修正线性单元）在输入为正时直接输出，否则输出零，是深度学习中最广泛使用的激活函数。

**签名:** `relu(x) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量

**返回:** 逐元素 ReLU 激活，形状与输入相同

**约束:**
- `relu(x) = max(0, x)` 逐元素
- 必须支持梯度流
- 在大张量上必须高效

**示例:**

```python
import torch
x = torch.tensor([-2., -1., 0., 1., 2.])
out = relu(x)
expected = torch.tensor([0., 0., 0., 1., 2.])
# result shape: torch.Size([5]), values: tensor([0., 0., 0., 1., 2.])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | ReLU 输出，形状同输入；max(0, x)
```

### 知识解析

## ReLU 修正线性单元

### 1. 提出背景

早期神经网络普遍采用 Sigmoid 或 Tanh 作为隐藏层激活，二者在 $|x|$ 较大时进入饱和区，导数趋近于 0：

$$\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \frac{1}{4}$$

深层堆叠时梯度按链式法则连乘，使得靠近输入端的层接收到的梯度衰减为 $0.25^L \to 0$，称为梯度消失。该问题由 [Deep Sparse Rectifier Neural Networks](https://proceedings.mlr.press/v15/glorot11a.html) 系统讨论并提出 ReLU 作为解决方案，配合 [AlexNet](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) 在 ImageNet 上的成功使 ReLU 成为现代深度学习的默认激活。

设一个 $20$ 层网络，若每层激活导数期望为 $0.2$（Sigmoid 在合理输入范围下），底层梯度衰减约 $0.2^{20} \approx 10^{-14}$；改用 ReLU 后正区间导数恒为 $1$，链式乘积不再衰减。

### 2. 核心思想

ReLU 定义为：

$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & x > 0 \\ 0 & x \le 0 \end{cases}$$

正区间为恒等映射，梯度恒为 1，无饱和；负区间硬截断为 0，引入稀疏性（约 $50\%$ 神经元在初始化下处于零输出状态）。这一构造同时解决了梯度消失与计算效率两个问题：相比 Sigmoid 的指数运算，ReLU 只需一次比较，硬件友好。

### 3. 数学定义与梯度

逐元素地对输入张量 $X$：

$$Y_{ij} = \max(0, X_{ij})$$

梯度：

$$\frac{\partial Y_{ij}}{\partial X_{ij}} = \begin{cases} 1 & X_{ij} > 0 \\ 0 & X_{ij} < 0 \end{cases}$$

$X = 0$ 处导数未定义，实践中约定为 $0$（多数框架）或 $1$，对最终训练几乎无影响。复杂度 $O(BSD)$ 的逐元素操作。

### 4. 关键设计

**(1) 非饱和正半轴。**

正区间梯度恒为 1，使深层网络的链式梯度乘积不再衰减，配合残差连接（[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)）可训练上千层网络。这一性质是 ReLU 优于 Sigmoid/Tanh 的核心数学动机。

**(2) 稀疏激活。**

在零均值输入与对称权重下，约 $50\%$ 神经元输出为 0。稀疏激活带来三个收益：表示稀疏（接近大脑神经元的稀疏放电）、计算稀疏（许多乘累加被零屏蔽）、解纠缠（不同特征更易彼此独立）。

**(3) Dead ReLU 风险。**

若某神经元的前置权重导致其输入始终为负，ReLU 输出恒为 0，梯度也为 0，该神经元彻底"死亡"无法恢复。学习率过大、初始化偏差大、bias 漂移都可能触发这一现象。LeakyReLU、PReLU、GELU 等改进激活旨在缓解此问题。

**(4) He 初始化。**

ReLU 在正半轴有效方差减半（负半轴被截断），为保持前向激活方差稳定，权重初始化需满足：

$$\text{Var}(W) = \frac{2}{d_\text{in}}$$

由 [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) 推导。若误用 Xavier 初始化（$\text{Var}(W) = 1/d_\text{in}$），深层 ReLU 网络的激活会逐层衰减至 0。

### 5. 参数与复杂度

ReLU 不含可学习参数，参数量为 0。FLOPs 为每元素 1 次比较，是激活函数家族中最低的：

| 激活 | 每元素 FLOPs |
|---|---|
| ReLU | 1 |
| LeakyReLU | 2 |
| Sigmoid | $\approx 4$（含 exp） |
| Tanh | $\approx 6$ |
| GELU（精确） | $\approx 8$（含 erf） |
| Swish | $\approx 5$ |

对一个 $B = 32, S = 2048, d = 4096$ 的张量，ReLU FLOPs $\approx 2.7 \times 10^8$，相对其前置矩阵乘法（$\sim 10^{12}$）完全可忽略。

### 6. 推理与硬件

ReLU 是 in-place 安全的：输入张量可被输出原地覆写，节省一份激活显存。许多推理引擎（TensorRT、ONNX Runtime）将 ReLU 与紧邻的卷积或线性层融合为单 kernel：

$$y = \max(0, W x + b)$$

进一步减少内存读写。量化部署中，ReLU 的输出下界为 0，让 INT8 量化天然只需正半轴，简化范围估计。

### 7. 与其他激活的对比

| 激活 | 公式 | 正半轴梯度 | 负半轴梯度 | 死神经元 |
|---|---|---|---|---|
| Sigmoid | $1/(1+e^{-x})$ | $\le 1/4$ | $\le 1/4$ | 否（但饱和） |
| Tanh | $\tanh(x)$ | $\le 1$ | $\le 1$ | 否（但饱和） |
| ReLU | $\max(0,x)$ | $1$ | $0$ | 是 |
| LeakyReLU | $\max(\alpha x, x)$ | $1$ | $\alpha$ | 否 |
| GELU | $x \Phi(x)$ | $\to 1$ | $\to 0$ | 否 |
| Swish | $x \sigma(x)$ | $\to 1$ | $\to 0$ | 否 |

### 8. 实现要点

(1) 使用 `torch.clamp(x, min=0)`、`torch.relu(x)` 或 `F.relu(x)`，三者等价；in-place 版本 `relu_(x)` 可节省显存但破坏原张量。

(2) 反向传播时需要保存符号信息（一个 bool 张量 $X > 0$），相比 GELU 需要保存完整 $X$，ReLU 节省约 $4 \times$ 激活显存（fp32 浮点 vs 1 bit bool）。

(3) 配合 BatchNorm 时，BN 在 ReLU 之前，使输入均值为 0、方差为 1，正负半轴各占约 $50\%$，避免 dead ReLU。

(4) 在 Transformer FFN 中，ReLU 已基本被 GELU 与 SwiGLU 取代；但在 CNN 主干、强化学习策略网络中仍是默认选择。

(5) 量化部署中常用 ReLU6（$\min(\max(0, x), 6)$）将输出限定在 $[0, 6]$，更适配 INT8 量化范围。

### 9. 主要扩展方向

- [Rectifier Nonlinearities Improve Neural Network Acoustic Models](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf)：LeakyReLU 的原始提出，缓解 dead ReLU。
- [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)：PReLU 与 He 初始化。
- [Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)](https://arxiv.org/abs/1511.07289)：ELU 用指数形式取代硬截断。
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)：GELU 用 CDF 门控替代硬截断，成为 Transformer 默认激活。
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)：ReLU6 在移动端 INT8 部署中的实践。


---

## 23. QLoRA

- 难度：HARD
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/qlora

### 题目描述

实现 QLoRA：带 LoRA 适配器的量化线性层。

QLoRA 将基础权重以 int8 格式存储（模拟 4-bit 量化），配合每行 fp32 缩放因子，同时 LoRA 适配器保持全精度，实现高效微调。

**签名:** `QLoRALinear(in_features, out_features, rank, alpha=1.0)`（nn.Module）

**存储的参数:**
- `quantized_weight`：(out_features, in_features)，dtype=int8，requires_grad=False
- `scale`：(out_features, 1)，fp32 每行缩放因子
- `lora_A`：(in_features, rank)，初始化 ~ N(0, 0.01²)
- `lora_B`：(rank, out_features)，初始化为零

**前向传播:**
1. 反量化：`W_fp = quantized_weight.float() * scale`
2. 基础输出：`x @ W_fp.T`
3. LoRA 增量：`x @ lora_A @ lora_B * (alpha / rank)`
4. 返回 base + delta

**辅助方法:** `set_weight(W_fp32)` 按行量化浮点权重：
- `scale = W.abs().max(dim=1, keepdim=True).values / 127`
- `quantized = (W / scale).round().clamp(-127, 127).to(int8)`

**示例:**

```python
import torch, torch.nn as nn
layer = QLoRALinear(in_features=16, out_features=8, rank=4)
```

**测试样例格式：**

```input-schema
in_features | int | 输入维度
out_features | int | 输出维度
rank | int | LoRA 低秩值
x_shape | tuple | 输入张量形状
```

```output-schema
out | torch.Tensor | QLoRA 前向输出，形状 (*, out_features)；4-bit 量化权重 + LoRA 增量
out.mean() | float | @expected 中以输出张量的均值作为可核实的代表数值
```

### 知识解析

## QLoRA：量化基座 + 低秩适配

### 1. 提出背景

LoRA 解决了「可训练参数过多」的问题，但**冻结的基座**本身仍以 fp16 / bf16 存储，70B 模型基座占 $2 \times 7 \times 10^{10}\,\text{B} \approx 140\,\text{GB}$，单张 80 GB 显卡仍无法承载。

QLoRA 的目标：把基座以 4-bit 量化形式存储，将参数内存压缩到 $0.5 \times 7 \times 10^{10}\,\text{B} \approx 35\,\text{GB}$，使 65B 量级模型可在单张 48 GB 显卡上完成微调。

### 2. 核心思想

该方法由 [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) 提出，由三项技术组成：

1. **NF4（NormalFloat-4）**：针对正态分布权重设计的 4-bit 数据类型，量化误差小于均匀分布；
2. **Double Quantization**：把 NF4 的 per-block 缩放因子（fp32）再做一次 8-bit 量化，每参数额外开销从 $0.5\,\text{B}$ 降至约 $0.127\,\text{B}$；
3. **Paged Optimizers**：利用 NVIDIA Unified Memory，把优化器状态分页到 CPU，应对长序列训练时的显存峰值。

在简化实现中，常用「per-row int8 + fp32 scale」近似 NF4 + double quant，前向时反量化得到 fp32 权重，加上 LoRA 旁路输出。

### 3. 数学定义

记基座线性层权重 $W_0 \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$。量化阶段：

$$s_i = \frac{\max_j |W_{0, ij}|}{127},\qquad W_{0,\text{int8}, ij} = \text{round}(W_{0, ij} / s_i)$$

其中 $s \in \mathbb{R}^{d_\text{out} \times 1}$ 为逐行（per-output-channel）缩放因子。反量化：

$$\hat{W}_0 = W_{0,\text{int8}} \odot s$$

LoRA 旁路与标准 LoRA 一致：

$$A \in \mathbb{R}^{r \times d_\text{in}},\quad B \in \mathbb{R}^{d_\text{out} \times r},\quad \Delta W = \frac{\alpha}{r} B A$$

前向：

$$y = x \hat{W}_0^\top + \frac{\alpha}{r}\, (x A^\top) B^\top$$

反向只对 $A, B$ 求梯度，$\hat{W}_0$ 视为常量。

### 4. 关键设计

**(1) NF4 的分位数设计。**

预训练权重经验上接近正态分布。NF4 将标准正态的累积分布函数等分为 16 个分位点，作为 4-bit 编码的取值，使每个码字对应的概率质量相等，量化误差期望最小。

**(2) Block-wise 量化。**

按 64 或 128 个元素一个 block 共享一个 scale，可以让局部权重幅度差异不被全局极值淹没。Block 越小精度越高，但 scale 元数据越多。

**(3) Double Quantization。**

以 block size $= 64$、scale 为 fp32 为例，单参数 scale 开销为 $32 / 64 = 0.5\,\text{bit}$；再把 scale 量化到 fp8 / int8，可降至约 $0.127\,\text{bit/参数}$。

**(4) LoRA 旁路保持高精度。**

$A, B$ 以 bf16 训练；梯度与优化器状态保留 fp32（或 paged 到 CPU）。基座的量化误差由 LoRA 来「补偿」，实验表明在多数下游任务上几乎无精度损失。

### 5. 显存收益

以 7B 模型为例，记 $P = 7 \times 10^9$：

- 原始 fp16 基座：$2P \approx 14\,\text{GB}$；
- 4-bit 基座 + 双重量化：$\approx 0.55 P \approx 3.9\,\text{GB}$；
- LoRA 参数（$r=8$，作用于全部投影）：约 $4 \times 10^7$ 参数，bf16 占 $80\,\text{MB}$；
- 优化器状态（fp32 Adam）：$12 \cdot 4 \times 10^7 \approx 480\,\text{MB}$。

参数侧总开销约 $4.5\,\text{GB}$，相比全量微调降至 $1/25$。65B 模型在 48 GB 单卡上完成微调正是这一收益的直接体现。

### 6. 推理 / 部署考虑

部署时 LoRA 旁路可合并入反量化后的基座，但合并后基座需以 fp16 存储，失去量化压缩优势。常见做法是**保持基座 4-bit + 在线反量化**进行推理：

$$y = x\,\text{dequant}(W_{0,\text{int8}}, s)^\top + \Delta y_\text{LoRA}$$

现代推理引擎（bitsandbytes、AWQ、GPTQ）将反量化与矩阵乘融合为一个 kernel，避免显式构造 $\hat{W}_0$，吞吐接近 fp16。

### 7. 与相关方法对比

| 方法 | 基座存储 | 可训练参数 | 单卡可承载 65B 训练 |
|---|---|---|---|
| 全量微调 | fp16 ($2P$) | $P$ | 否（需 8 卡） |
| LoRA | fp16 ($2P$) | $0.5\% P$ | 否（基座仍占 130 GB） |
| QLoRA | 4-bit ($0.5P$) | $0.5\% P$ | 是（单张 48 GB） |
| GPTQ + LoRA | 4-bit GPTQ | $0.5\% P$ | 是（与 QLoRA 接近） |

### 8. 实现要点

(1) 量化粒度选择 per-row（per-output-channel）而非 per-tensor：单一 scale 难以兼顾所有行的幅度范围，per-row 精度显著更高。

(2) `quantized_weight` 应注册为 `buffer` 而非 `Parameter`，其 `requires_grad = False`，否则优化器会尝试更新整数张量。

(3) $B$ 初始化为零、$A$ 用 Kaiming 初始化，与 LoRA 原始约定一致，保证训练第 0 步的输出严格等于反量化基座的输出。

(4) 反量化时用 `quantized_weight.float() * scale` 即可，但实际部署应使用融合 kernel（如 bitsandbytes 的 `matmul_4bit`），否则反量化张量占满显存。

(5) 梯度只回流到 $A, B$；若用 paged optimizer，可把 $m, v$ 卸载到 CPU，进一步释放显存。

### 9. 主要扩展方向

- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)：原始论文，详细给出 NF4、双重量化、paged optimizer 的实现。
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)：基于二阶信息的训练后量化，可与 LoRA 结合。
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)：按激活幅度选择性保留显著权重，部署友好。
- [LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models](https://arxiv.org/abs/2310.08659)：在量化阶段就考虑后续 LoRA 微调，初始化更友好。

QLoRA 是单卡微调大模型的事实标准，几乎所有开源指令微调项目都基于该范式。


---

## 24. Prefix Tuning 前缀微调

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/prefix-tuning

### 题目描述

实现 Prefix Tuning 的前向传播。

Prefix Tuning 在注意力层的 Key 和 Value 前拼接可学习的前缀向量，实现参数高效微调。

**签名:** `prefix_tuning_forward(Q, K, V, prefix_k, prefix_v) -> Tensor`

**参数:**
- `Q` — 查询 (B, S, D)
- `K` — 键 (B, S, D)
- `V` — 值 (B, S, D)
- `prefix_k` — 前缀键 (B, P, D) 或 (P, D)
- `prefix_v` — 前缀值 (B, P, D) 或 (P, D)

**返回:** 注意力输出 (B, S, D)

**约束:**
- 将 prefix 拼接到 K 和 V 的序列维度前面
- 使用标准缩放点积注意力
- Q 不变，只扩展 K 和 V

**示例:**

```python
import torch

B, S, P, D = 2, 10, 5, 64
Q = torch.randn(B, S, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
prefix_k = torch.randn(P, D)
prefix_v = torch.randn(P, D)

output = prefix_tuning_forward(Q, K, V, prefix_k, prefix_v)
# output.shape = (2, 10, 64)
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
prefix_k | torch.Tensor | 参数 prefix_k
prefix_v | torch.Tensor | 参数 prefix_v
```

```output-schema
out | torch.Tensor | Prefix-Tuning 注意力输出，形状 (B, S, D)
```

### 知识解析

## Prefix Tuning：前缀微调

### 1. 提出背景

全量微调一个百亿参数模型需要存储优化器状态约 $12P$ 字节，单任务即上百 GB；多任务场景下需为每个任务保留一份完整模型副本，存储与切换成本都难以承受。Adapter 系列方法虽然减小了可训练参数，但在推理时需要额外的前向通路。

Prefix Tuning 的目标：在冻结整个预训练模型的前提下，仅训练少量「前缀向量」即可适配下游任务，且这些前缀的语义层级很高，对生成类任务效果接近全量微调。

### 2. 核心思想

该方法由 [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) 提出。核心思想是：把任务信息写成一段**连续的、可学习的虚拟 token**，附在每一层注意力的 Key / Value 序列之前，使每一层注意力都能「看到」任务条件。

与 Prompt Tuning 把可学习向量只加在 embedding 层不同，Prefix Tuning 在 Transformer 的**每一层注意力**都注入独立的 prefix，等价于给每一层提供专属的「软提示」，因此在小模型上也能取得稳定效果。

### 3. 数学定义

记标准注意力为：

$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

其中 $Q \in \mathbb{R}^{B \times S \times d}$，$K, V \in \mathbb{R}^{B \times S \times d}$。引入 prefix 长度为 $P_\text{len}$ 的可学习张量：

$$P_K \in \mathbb{R}^{P_\text{len} \times d},\qquad P_V \in \mathbb{R}^{P_\text{len} \times d}$$

沿 batch 维广播到 $(B, P_\text{len}, d)$ 后，与 $K, V$ 在序列维拼接：

$$K' = [P_K\,;\,K] \in \mathbb{R}^{B \times (P_\text{len} + S) \times d}$$
$$V' = [P_V\,;\,V] \in \mathbb{R}^{B \times (P_\text{len} + S) \times d}$$

注意力输出为：

$$y = \text{softmax}\!\left(\frac{Q (K')^\top}{\sqrt{d_k}}\right) V' \in \mathbb{R}^{B \times S \times d}$$

Query 不被扩展，输出长度仍为 $S$，前缀只是为每一个 query 提供额外的可见上下文。

### 4. 关键设计

**(1) 在 K/V 上拼接而非在输入上拼接。**

若把 prefix 拼到输入 token，下一层的 Q/K/V 都会被重新投影，prefix 的语义会被模型自身的参数稀释；直接在每层的 K/V 上拼接，使 prefix 的作用绕过了 $W_K, W_V$ 投影，保留为「纯粹的任务信号」。

**(2) Prefix 的重参数化。**

直接训练 $P_K, P_V$ 会因维度过高（$P_\text{len} \times d$ 远大于实际有效自由度）而优化不稳。原论文引入一个小型 MLP：先训练低维向量 $z \in \mathbb{R}^{P_\text{len} \times d'}$，再经 MLP 升到 $d$ 维。训练完成后只保存 MLP 输出，推理时不再使用 MLP。

**(3) Prefix 长度的选择。**

$P_\text{len}$ 通常取 $10 \sim 200$。过短会限制表达能力，过长则削减有效序列长度（KV 缓存中前缀始终占位）。在生成任务上 $P_\text{len} \approx 100$ 时通常达到收益平台。

### 5. 参数与显存收益

以 GPT-2 medium 为例：$L = 24$ 层，$d = 1024$，$P_\text{len} = 100$。每层需要 $P_K, P_V$：

$$P_\text{prefix} = 2 \cdot L \cdot P_\text{len} \cdot d = 2 \times 24 \times 100 \times 1024 \approx 4.92 \times 10^6$$

相比全量参数 $3.55 \times 10^8$，可训练比例约 $1.4\%$。在 70B 量级模型上配合多头 KV，比例可降到 $0.1\%$ 量级。

### 6. 推理 / 部署考虑

Prefix 不能合并入 $W_0$，推理时 KV 缓存的前 $P_\text{len}$ 位置永远被前缀占据。这带来两点影响：

1. 注意力矩阵的有效列数从 $S$ 增至 $S + P_\text{len}$，FLOPs 与延迟随之上升；
2. 每个任务对应一组独立的 $\{P_K^{(\ell)}, P_V^{(\ell)}\}_{\ell=1}^L$，切换任务只需替换这组张量，存储仅几 MB。

### 7. 与相关方法对比

| 方法 | 注入位置 | 每层独立 | 推理额外开销 | 训练参数比例 |
|---|---|---|---|---|
| Prompt Tuning | 仅 embedding | 否 | KV 缓存延长 | $\approx 0.01\%$ |
| Prefix Tuning | 每层 K/V | 是 | KV 缓存延长 | $\approx 0.1\%$ |
| Adapter | FFN 后 | 是 | 额外前向 | $\approx 3\%$ |
| LoRA | 每层投影旁路 | 是 | 0（合并后） | $\approx 0.5\%$ |

### 8. 实现要点

(1) Prefix 维度若使用 multi-head 注意力，应按 head 切分：$P_K \in \mathbb{R}^{h \times P_\text{len} \times d_k}$，与 $K$ 的 head 维对齐后再拼接，否则会破坏头间独立性。

(2) Prefix 不应参与 dropout；它本身就是确定性参数，被 dropout 屏蔽后梯度方差会被放大。

(3) Causal 掩码要正确处理：当前 token 应能看到前缀（前缀视为「过去」），但前缀之间不应彼此 mask 掉；常见做法是把前缀视为额外的「无 mask 区域」。

(4) 初始化建议使用预训练词向量或随机小方差（$\sigma = 0.02$），避免初始扰动过大。

### 9. 主要扩展方向

- [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks](https://arxiv.org/abs/2110.07602)：把 Prefix Tuning 推广到 NLU 任务并系统化超参。
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)：研究模型规模与 prompt tuning 效果的关系。
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)：另一种主流 PEFT 方法，可与 Prefix Tuning 互补。

Prefix Tuning 作为 PEFT 早期代表方法，在 controllable generation、多任务部署等场景仍有应用。


---

## 25. PPO (Proximal Policy Optimization) Clipped Loss

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/ppo-loss

### 题目描述

实现 PPO 裁剪代理损失。

PPO 通过裁剪重要性采样比率来约束策略更新，防止强化学习中的破坏性大幅更新。

**签名:** `ppo_loss(new_logps, old_logps, advantages, clip_ratio=0.2) -> Tensor`

**参数:**
- `new_logps` — 当前策略对数概率 (B,)
- `old_logps` — 旧策略对数概率 (B,)，视为常量
- `advantages` — 优势估计 (B,)，视为常量
- `clip_ratio` — 裁剪范围 epsilon

**返回:** 标量损失

**约束:**
- 比率：`r = exp(new_logps - old_logps.detach())`
- 损失：`-min(r * A, clamp(r, 1-eps, 1+eps) * A).mean()`
- 梯度仅通过 new_logps 流动

**示例:**

```python
import torch
from torch import Tensor
new_logps = torch.randn(16, requires_grad=True)
old_logps = torch.randn(16)
advantages = torch.randn(16)
loss = ppo_loss(new_logps, old_logps, advantages)
```

**测试样例格式：**

```input-schema
new_logps | torch.Tensor | 参数 new_logps
old_logps | torch.Tensor | 参数 old_logps
advantages | torch.Tensor | 参数 advantages
```

```output-schema
loss | torch.Tensor | 标量 PPO 截断目标
```

### 知识解析

## PPO（Proximal Policy Optimization）裁剪损失

### 1. 提出背景

策略梯度方法的基本形式为

$$\nabla_\theta J(\theta) = \mathbb{E}_{a \sim \pi_\theta}\!\left[\nabla_\theta \log\pi_\theta(a|s)\,A(s, a)\right]$$

其中 $A(s, a)$ 是优势函数。问题是：若单步更新过大，新的策略 $\pi_{\theta'}$ 可能与采样策略 $\pi_{\theta_\text{old}}$ 差异过大，从而导致旧 trajectory 收集的样本完全失效，训练崩塌。Trust Region Policy Optimization（TRPO）通过显式 KL 约束 $\mathbb{E}[\text{KL}(\pi_\text{old}\|\pi)] \le \delta$ 求解二阶子问题来限制步长，但实现复杂、计算昂贵。

[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) 提出 PPO：用一个简单的「裁剪重要性采样比」替代 TRPO 的显式 KL 约束，在保留稳定性的前提下退化为一阶优化，工程实现仅几十行代码。

### 2. 核心思想

定义重要性采样比：

$$r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_\text{old}}(a_t | s_t)} = \exp\!\left(\log\pi_\theta - \log\pi_{\theta_\text{old}}\right)$$

无约束的代理目标为 $\mathbb{E}[r_t A_t]$，但 $r_t$ 远离 $1$ 时该目标的梯度方向可能与真实策略梯度不符。PPO 把目标改造为：

$$\mathcal{L}^\text{CLIP}(\theta) = \mathbb{E}\!\left[\min\!\left(r_t(\theta) A_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\,A_t\right)\right]$$

含义：若 $A_t > 0$（动作好于平均），更新会推高 $r_t$，但一旦 $r_t > 1 + \epsilon$ 即截断，不再获得增益；若 $A_t < 0$（动作差于平均），更新会压低 $r_t$，一旦 $r_t < 1 - \epsilon$ 同样截断。$\min$ 操作保证「只在不利方向上限制更新」，永远不会因为裁剪而错误地推动策略远离合理区域。

### 3. 数学定义

最终损失（取负号，因为优化器最小化）：

$$\mathcal{L}_\text{PPO}(\theta) = -\mathbb{E}_t\!\left[\min\!\left(r_t A_t,\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\,A_t\right)\right]$$

完整 PPO 训练目标通常还包括 value 损失和熵正则：

$$\mathcal{L}_\text{total} = \mathcal{L}_\text{PPO} + c_1\,\mathcal{L}_\text{value} - c_2\,\mathcal{H}[\pi_\theta]$$

参考实现只对 $\mathcal{L}_\text{PPO}$ 部分求解。形式上：

$$r = \exp(\text{new\_logps} - \text{old\_logps}.\text{detach}()),\quad \mathcal{L} = -\frac{1}{B}\sum_i \min(r_i A_i,\ \text{clip}(r_i, 1-\epsilon, 1+\epsilon) A_i)$$

### 4. 关键设计

**(1) `old_logps` 与 `advantages` 必须 `detach`。** 这两者来自上一轮 rollout，作为冻结的 baseline；如果允许梯度反传，重要性采样比的分母会跟随更新，破坏比率「相对旧策略」的语义。参考实现中显式调用 `.detach()`。

**(2) $\min$ 而非 $\max$ 的方向。** 直观看似乎应该裁剪到更小的目标值，但 $A_t > 0$ 时 $\min(r A, \text{clip}(r) A)$ 实际给出更悲观的估计，等价于拒绝过激的更新；$A_t < 0$ 时也成立。这一非对称结构是 PPO 的核心。

**(3) $\epsilon$ 的取值。** 常用 $\epsilon = 0.2$，在 RLHF 场景中有时取 $\epsilon = 0.1$ 以更保守地更新语言模型策略。$\epsilon$ 越小，单步更新越保守，需要更多 epoch；过大则失去稳定性。

**(4) 多 epoch on-policy。** PPO 允许把同一批 rollout 数据使用 $K$ 个 epoch（典型 $K = 4$），因为 clip 机制天然防止策略偏离旧策略过远。这极大提升了样本利用率，使 PPO 优于纯 REINFORCE。

### 5. 在 RLHF 中的具体形式

RLHF 中 PPO 的状态-动作定义为：state 是「prompt + 已生成 token」，action 是「下一个 token」。Advantage 通常由 GAE（Generalized Advantage Estimation）计算：

$$\hat A_t^\text{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\,\delta_{t+l},\quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

奖励 $r_t$ 来自奖励模型 $r_\phi$ 加上 KL penalty：$r_t = r_\phi(s_t, a_t) - \beta\,\text{KL}(\pi\|\pi_\text{ref})$。Value $V(s)$ 通常与策略共享 backbone，只增加一个标量头。

### 6. 复杂度分析

PPO 训练阶段需同时驻留四个模型副本：策略 $\pi_\theta$、参考 $\pi_\text{ref}$、奖励 $r_\phi$、价值 $V$。以 7B 模型 fp16 为例显存下限：

$$M \ge 4 \times 7 \times 10^9 \times 2\,\text{B} = 56\,\text{GB}$$

再加策略 Adam 优化器状态 $12 \times 7 \times 10^9 = 84\,\text{GB}$，故 PPO 训练通常需要多张 80 GB 显卡或大规模 LoRA 化。

### 7. 与替代方法的对比

| 方法 | 步长约束 | 实现复杂度 | 样本利用率 | 需要 Critic |
|---|---|---|---|---|
| REINFORCE | 无 | 低 | 低 | 否 |
| TRPO | 二阶 KL | 高 | 中 | 是 |
| PPO（本方法） | 一阶 clip | 中 | 高 | 是 |
| GRPO | 组内归一化 | 中 | 高 | 否 |
| DPO | 离线监督 | 低 | 高 | 否 |

### 8. 实现要点

(1) `ratio = exp(new_logps - old_logps)` 在 new 与 old 相差较大时数值不稳定，应对差值先 clip 到 $\pm 20$ 范围内或使用 fp32 计算指数。

(2) Advantage 归一化：在 batch 内做 $A \leftarrow (A - \text{mean}(A)) / (\text{std}(A) + \epsilon)$ 是标准实践，能显著降低梯度方差。注意必须在所有微批次合并后再统计。

(3) Value loss 通常也使用 clipping 形式：$\max((V - V_\text{target})^2, (\text{clip}(V, V_\text{old} \pm \epsilon) - V_\text{target})^2)$，与策略 clip 对称。

(4) 序列级 vs token 级损失：参考实现以 token 级求平均；序列级（先按句长归一化再 mean）会缓解长答案被过度强化的问题，是后续 RLHF 工程的常用调整。

(5) Early stopping by KL：监控 $\mathbb{E}[\text{KL}(\pi_\text{old}\|\pi_\theta)]$，超过阈值（典型 $0.02$）立即停止当前 batch 训练，避免策略漂移。

### 9. 主要扩展方向

- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)：在 PPO 的优势估计中引入偏差-方差权衡参数 $\lambda$。
- [Phasic Policy Gradient](https://arxiv.org/abs/2009.04416)：将策略与价值的训练分阶段进行，减少互相干扰。
- [Decoupled PPO](https://arxiv.org/abs/2009.04416)：策略和价值使用不同的优化频率与学习率。
- [RLHF without RL](https://arxiv.org/abs/2305.18290)（即 DPO）：直接消除 PPO 的复杂度。
- [GRPO](https://arxiv.org/abs/2402.03300)：以组内 baseline 替代显式 critic，进一步简化 PPO。
- [REINFORCE++](https://arxiv.org/abs/2501.03262)：在 PPO 框架下复用 token-level baseline，省去 critic。

PPO 自 2017 年以来一直是连续控制与 RLHF 阶段的事实标准；理解其 clip 机制是理解后续所有改进算法的前提。


---

## 26. 困惑度（Perplexity）

- 难度：EASY
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/perplexity

### 题目描述

计算语言模型的困惑度。

**签名:** `compute_perplexity(logits, targets, ignore_index=-100) -> float`

**参数:**
- `logits` — 模型输出 (B, S, V)
- `targets` — 目标 ID (B, S)
- `ignore_index` — 忽略的 ID

**返回:** 困惑度值

**约束:**
- PPL = exp(cross_entropy_loss)
- 忽略 padding token

**示例:**

```python
import torch

logits = torch.randn(1, 5, 100)  # (batch, seq_len, vocab)
targets = torch.randint(0, 100, (1, 5))

ppl = compute_perplexity(logits, targets)
# ppl > 1.0（随机预测困惑度约等于词表大小）
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
targets | torch.Tensor | 目标 id 张量
```

```output-schema
ppl | torch.Tensor | 标量困惑度；exp(平均 NLL)
```

### 知识解析

## 困惑度（Perplexity）

### 1. 提出背景

语言模型的本质是估计联合分布 $P(w_1, w_2, \dots, w_T)$，通过链式法则分解为：

$$P(w_1, \dots, w_T) = \prod_{t=1}^{T} P(w_t | w_{<t})$$

损失通常用 token 级交叉熵 $\mathcal{L} = -\frac{1}{T}\sum_t \log P(w_t | w_{<t})$ 表达。但交叉熵的数值（如 $2.5$、$3.0$）对人不直观——它表示对数概率的均值，难以与"模型预测能力"直接对应。

困惑度（Perplexity, PPL）是交叉熵的指数形式，把"对数概率"还原为"等效选择数"，单位与词表元素一致：PPL $= 10$ 意味着模型对每个位置平均在 $10$ 个候选 token 间犹豫。这一直观性使 PPL 成为语言模型的标准评估指标。

### 2. 核心思想

困惑度衡量分布的"不确定性"，是熵的指数形式：

$$\text{PPL}(P) = b^{H_b(P)} = b^{-\sum_x P(x) \log_b P(x)}$$

通常取 $b = e$ 或 $b = 2$。对语言模型在测试集 $\mathcal{D} = \{w_1, \dots, w_T\}$ 上：

$$\text{PPL} = \exp\Big(-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t | w_{<t})\Big) = \exp(\mathcal{L}_\text{CE})$$

PPL 与 CE 一一对应，但 PPL 在直观比较上更易理解。

### 3. 数学定义

给定 logits $z \in \mathbb{R}^{B \times S \times V}$、目标 token $y \in \{0, \dots, V-1\}^{B \times S}$、忽略索引 $\iota$。

**步骤 1：log-softmax 取目标位置对数概率。**

$$\log p_{i,t} = \log\frac{\exp(z_{i,t,y_{i,t}})}{\sum_v \exp(z_{i,t,v})}$$

**步骤 2：构造掩码并计算 NLL 均值。**

$$m_{i,t} = \mathbb{1}[y_{i,t} \ne \iota],\quad \overline{\text{NLL}} = \frac{\sum_{i,t} -\log p_{i,t} \cdot m_{i,t}}{\sum_{i,t} m_{i,t}}$$

**步骤 3：取指数。**

$$\text{PPL} = \exp(\overline{\text{NLL}})$$

复杂度 $O(BSV)$（log-softmax 主导）；显存与 logits 同量级。

### 4. 关键设计

**(1) 上下界。** 给定词表大小 $V$：

- 完美模型：每个位置正确预测，$\log p = 0$，PPL $= 1$。
- 均匀随机模型：$p_v = 1/V$，$\log p = -\log V$，PPL $= V$。

实际语言模型 PPL 通常远小于 $V$。GPT-2 small（$V = 50257$）在 WikiText-103 上 PPL $\approx 29$，意味着每个位置平均在 $29$ 个候选间选择。LLaMA-2-7B 在 WikiText-2 上 PPL $\approx 5.5$。

**(2) Token-level 与 word-level 的差异。** 同一文本的 PPL 依赖分词。BPE 分词器把英文单词切成 sub-word，token 数 $T$ 大于词数 $T_w$，每个 token 的预测难度低于整词预测难度，token-level PPL 偏低。跨模型比较时需统一到相同分词；若强制做 word-level PPL：

$$\text{PPL}_\text{word} = \exp\Big(\frac{T}{T_w} \overline{\text{NLL}}_\text{token}\Big)$$

**(3) 长上下文滑动窗口评估。** 对长文档（$T > $ 模型上下文窗口），无法一次性放入模型。常用 sliding window：以 stride $s < L$ 滚动评估，每窗口只统计后 $s$ 个 token 的损失（前 $L - s$ 个作为上下文）。

**(4) 数值稳定性。** 直接 `exp(loss)` 在 loss 较大时溢出（$\exp(100) \approx 10^{43}$），但实际 PPL 数值通常远小于 fp32 上界 $3.4 \times 10^{38}$，不必过度担心。若评估极端弱模型（$\mathcal{L} > 80$），可用 log-space 比较：`log_ppl = loss`，直接报告。

### 5. 不同任务下的典型 PPL

| 模型 | 测试集 | PPL |
|---|---|---|
| 5-gram (KN smoothing) | WikiText-103 | $\sim 65$ |
| GPT-2 small | WikiText-103 | $\sim 29$ |
| GPT-2 large | WikiText-103 | $\sim 22$ |
| LLaMA-2-7B | WikiText-2 | $\sim 5.5$ |
| LLaMA-2-70B | WikiText-2 | $\sim 3.3$ |

规模法则（[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)）显示 PPL 随训练 FLOPs 呈幂律下降。

### 6. 实现要点

(1) PyTorch 实现核心两行：`loss = F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-100)`，`ppl = torch.exp(loss)`。

(2) 评估时应使用 `model.eval()` + `torch.no_grad()`，关闭 dropout 并避免显存累积。

(3) `targets.view(-1)` 与 `logits.view(-1, V)` 的展平顺序必须一致，否则错位严重。

(4) 多 GPU 评估时各卡的 loss 与有效 token 数应分别聚合：先 all-reduce sum loss 与 sum count，再 `exp(sum_loss / sum_count)`，而不是 `mean(exp(per_gpu_loss))`，否则数学不等价。

(5) 报告 PPL 应附带评估配置：分词器、上下文长度、滑动 stride、是否包含 BOS/EOS。这些差异可造成 $10\%$ 以上数值偏差。

### 7. 与相关指标对比

| 指标 | 形式 | 取值 | 适用 |
|---|---|---|---|
| Cross-Entropy | $-\mathbb{E}\log p$ | $[0, \infty)$ | 通用 |
| Perplexity | $\exp(\text{CE})$ | $[1, \infty)$ | 语言模型 |
| Bits-per-byte | $\text{CE} \cdot \log_2 e / \text{bytes per token}$ | $(0, 8)$ | 跨分词比较 |
| BLEU | n-gram 重叠 | $[0, 1]$ | 翻译 |

Bits-per-byte（BPB）由 [Pile](https://arxiv.org/abs/2101.00027) 推广，规避 token 化差异，是跨模型比较的更严谨度量。

### 8. 局限与扩展

Perplexity 反映语言模型的局部预测能力，但不直接反映长程一致性、事实正确性、推理能力。在 LLM 时代 PPL 已不再是唯一指标，需配合：

- 下游任务准确率（MMLU、HellaSwag、GSM8K）
- 人类偏好评分（MT-Bench、Chatbot Arena）
- 长文一致性（Needle-in-a-Haystack）

但作为预训练阶段的损失监控指标，PPL 仍是不可替代的核心信号。


---

## 27. Swin Patch Merging

- 难度：EASY
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/patch-merging

### 题目描述

实现 Swin Transformer 的 Patch Merging 层。

Patch Merging 将 2×2 相邻 patches 拼接后通过线性层降维，类似于 CNN 中的下采样操作。

**签名:** `patch_merging(x, linear_weight) -> Tensor`

**参数:**
- `x` — 输入特征 (B, H, W, C)
- `linear_weight` — 线性投影权重 (4C, 2C)

**返回:** 合并后的特征 (B, H/2, W/2, 2C)

**约束:**
- 将 2×2 相邻 patches 沿通道维度拼接得到 (B, H/2, W/2, 4C)
- 通过线性投影降维到 2C

**示例:**

```python
import torch

B, H, W, C = 1, 8, 8, 64
x = torch.randn(B, H, W, C)
weight = torch.randn(4 * C, 2 * C)

output = patch_merging(x, weight)
# output.shape = (1, 4, 4, 128)
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
linear_weight | torch.Tensor | 参数 linear_weight
```

```output-schema
out | torch.Tensor | merge 后特征，形状 (B, H/2, W/2, 2C)
```

### 知识解析

## Swin Patch Merging

### 1. 提出背景

ViT（[An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)）将图像切成固定大小的 patch 后输入 Transformer，全程保持单一空间分辨率，与 CNN 的多尺度特征金字塔（FPN）思想相违背。多尺度特征对密集预测任务（检测、分割）至关重要：底层小感受野捕捉纹理与边缘，高层大感受野表达语义。

[Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) 引入 **Patch Merging** 层，在 Transformer 模块之间显式做下采样，使得 Swin 像 ResNet 一样具有 4 个 stage 的特征金字塔结构，分辨率依次为 $H/4, H/8, H/16, H/32$，与 detection / segmentation 头无缝衔接。

### 2. 核心思想

Patch Merging 实现「空间分辨率减半、通道数翻倍」的操作，但不使用卷积，而是通过 patch 重排 + 线性投影完成。形式上：

$$(B, H, W, C) \xrightarrow{\text{rearrange}} (B, H/2, W/2, 4C) \xrightarrow{\text{linear}} (B, H/2, W/2, 2C)$$

每个 $2 \times 2$ 邻域的 4 个 patch 沿通道维拼接，再用一个共享线性层把维度从 $4C$ 压回 $2C$。这与 CNN 中 stride $= 2$ 的 $3 \times 3$ 卷积在「分辨率减半、通道加倍」上的效果一致，但参数量与计算量更可控。

### 3. 数学定义

输入张量 $X \in \mathbb{R}^{B \times H \times W \times C}$，假设 $H, W$ 均为偶数。定义四个空间偏移切片：

$$X^{(0)} = X[:, 0::2, 0::2, :],\quad X^{(1)} = X[:, 1::2, 0::2, :]$$

$$X^{(2)} = X[:, 0::2, 1::2, :],\quad X^{(3)} = X[:, 1::2, 1::2, :]$$

每个 $X^{(k)} \in \mathbb{R}^{B \times H/2 \times W/2 \times C}$。沿通道维拼接：

$$Y = \text{Concat}(X^{(0)}, X^{(1)}, X^{(2)}, X^{(3)}) \in \mathbb{R}^{B \times H/2 \times W/2 \times 4C}$$

通过线性投影 $W \in \mathbb{R}^{4C \times 2C}$ 得到输出：

$$Z = Y\,W \in \mathbb{R}^{B \times H/2 \times W/2 \times 2C}$$

原论文在线性层前通常会先做 LayerNorm（$Y \to \text{LN}(Y)$），参考实现的题面规范化只保留核心矩阵乘。

### 4. 关键设计

**(1) 拼接而非池化。** AvgPool 或 MaxPool 会丢失 $2 \times 2$ 区域内 3/4 的信息；Patch Merging 把 4 个 patch 全部保留在通道维，再让线性层学习如何聚合。线性层是数据驱动的，可以学到「重要 patch 的加权平均」等灵活模式。

**(2) 通道翻倍而非保持。** 若拼接后直接降到 $C$，单次下采样会损失大量信息容量；翻倍到 $2C$ 与 CNN 的「downsampling + channel doubling」惯例对齐，使得每次 stage 后总参数量大致守恒：

$$\text{Tokens} \times \text{Dim} = \frac{HW}{4}\cdot 2C = \frac{HWC}{2}$$

即每个 stage 的 token-dim 乘积按 $1/2$ 衰减。

**(3) 共享线性投影。** 该层对每个 $H/2 \times W/2$ 的空间位置使用同一组参数，是 1×1 卷积的等价形式。共享性保留了平移等变性，参数量仅 $4C \cdot 2C = 8 C^2$。

**(4) 与卷积下采样的等价性。** 将 4 个偏移切片拼接 + 线性投影展开后，等价于一个 stride $= 2$、kernel $= 2$、output channel $= 2C$ 的卷积。Swin 之所以仍选用拼接 + 线性的写法，是为了在 Transformer 框架内保持「显式 token 序列」的语义，而不引入卷积模块。

### 5. 参数与复杂度

以 stage 1 → stage 2 的过渡为例：输入 $H \times W = 56 \times 56$、$C = 96$。

**参数量：**

$$P = 4C \times 2C = 8 C^2 = 8 \times 96^2 = 7.37 \times 10^4$$

加上 LayerNorm 的 $4C \times 2 = 8C$ 参数后约 $7.4 \times 10^4$。

**FLOPs：**

$$F = (H/2)(W/2)\cdot 4C \cdot 2C = \frac{HW}{4}\cdot 8 C^2 = 2 HW C^2$$

代入数值：$2 \times 56 \times 56 \times 96^2 = 5.78 \times 10^7$。相比同 stage 的 Swin Block 自注意力 FLOPs（量级 $10^9$），Patch Merging 是「廉价」的下采样器，但语义信息聚合作用关键。

### 6. 在 Swin Transformer 中的级联

Swin-T 配置：四个 stage 的输出维度为 $\{C, 2C, 4C, 8C\} = \{96, 192, 384, 768\}$，分辨率为 $\{56, 28, 14, 7\}$（输入 $224 \times 224$）。Patch Merging 在每个 stage 之间出现一次，共 3 次下采样，把分辨率从 $H/4$ 一路压到 $H/32$，与 ResNet 的 stage 输出尺度一一对应。

### 7. 与其他下采样方法的对比

| 方法 | 操作 | 参数量 | 是否可学 | 信息保留 |
|---|---|---|---|---|
| AvgPool 2×2 | 算术平均 | 0 | 否 | 1/4 |
| MaxPool 2×2 | 取最大 | 0 | 否 | 1/4 |
| Strided Conv 2×2 | 卷积 | $4 C \cdot 2C$ | 是 | 全部 |
| Patch Merging | 拼接 + linear | $4 C \cdot 2C$ | 是 | 全部 |
| Pixel Unshuffle + linear | 等价重排 | $4 C \cdot 2C$ | 是 | 全部 |

Patch Merging 与 Strided Conv 数学等价，与 Pixel Unshuffle 实现等价；区别仅在语义和工程接口。

### 8. 实现要点

(1) 切片顺序约定：参考实现使用 $\{(0,0), (1,0), (0,1), (1,1)\}$ 的顺序拼接，对应「左上、左下、右上、右下」。该顺序需在整个网络中保持一致，否则不同层的线性投影会学习不到一致语义。

(2) $H, W$ 必须为偶数。处理任意输入分辨率时需先 padding 到偶数；Swin 默认输入 $224$、$384$ 等 32 的倍数，避免边界 padding。

(3) LayerNorm 应置于线性层之前而非之后，即对拼接后的 $4C$ 维做归一化；这是原论文的做法，能稳定训练。

(4) 参数初始化通常使用 truncated normal $\sigma = 0.02$；不需要特殊的零初始化，因为整个层本身就是「主干流」而非旁路。

(5) 反向传播无特殊操作；切片 + cat + matmul 都对 autograd 友好。在导出 ONNX 或 TensorRT 时，需注意将切片折叠为常量切片或转写为 Space-to-Depth 算子以获得更好性能。

### 9. 主要扩展方向

- [Swin Transformer V2: Scaling Up Capacity and Resolution](https://arxiv.org/abs/2111.09883)：在 Patch Merging 前增加 LayerNorm，提升大模型训练稳定性。
- [PVT: Pyramid Vision Transformer](https://arxiv.org/abs/2102.12122)：使用 Spatial Reduction 的另一种层级化方案，本质上类似 Patch Merging。
- [Focal Modulation Networks](https://arxiv.org/abs/2203.11926)：用聚焦调制替代窗口注意力，仍保留 Patch Merging 形式的层级化。
- [MaxViT: Multi-Axis Vision Transformer](https://arxiv.org/abs/2204.01697)：在每个 stage 用卷积 + Block Attention + Grid Attention 替代纯 Transformer，下采样仍由类似 Patch Merging 的模块完成。
- [HiViT: A Simpler and More Efficient Design of Hierarchical Vision Transformer](https://arxiv.org/abs/2205.14949)：直接使用 strided conv 替代 Patch Merging，证明二者效果几乎一致。

Patch Merging 是 Hierarchical Vision Transformer 的标志性组件，将 Transformer 引入了 CNN 时代的多尺度特征金字塔体系。


---

## 28. Paged Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/paged-attention

### 题目描述

实现分页注意力（vLLM 风格）。

KV 缓存不再连续存储，而是存在固定大小的页（block）中。block table 将逻辑块索引映射到物理页索引，实现非连续内存分配。

**签名:** `paged_attention(Q, k_pages, v_pages, block_table, context_len, block_size) -> Tensor`

**参数:**
- `Q` — 查询张量 `(B, 1, D)`（单步解码）
- `k_pages` — 键页 `(num_pages, block_size, D)`
- `v_pages` — 值页 `(num_pages, block_size, D)`
- `block_table` — 整数张量 `(B, max_blocks)`，逻辑块 → 物理页
- `context_len` — 每条序列有效 KV token 数（标量）
- `block_size` — 每页 token 数

**返回:** 输出张量 `(B, 1, D)`

**步骤:** 用 block_table gather K/V 页，截取到 context_len，再做标准缩放点积注意力。

**示例:**

```python
import torch
B, D, block_size, num_pages = 2, 16, 4, 8
context_len = 6
max_blocks = (context_len + block_size - 1) // block_size
Q = torch.randn(B, 1, D)
k_pages = torch.randn(num_pages, block_size, D)
v_pages = torch.randn(num_pages, block_size, D)
block_table = torch.zeros(B, max_blocks, dtype=torch.long)
for b in range(B):
    for i in range(max_blocks):
        block_table[b, i] = b * max_blocks + i
out = paged_attention(Q, k_pages, v_pages, block_table, context_len, block_size)
# result shape: torch.Size([2, 1, 16])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量
k_pages | torch.Tensor | K 页缓存
v_pages | torch.Tensor | V 页缓存
block_table | torch.Tensor | 块映射表
context_len | torch.Tensor | 每条 query 上下文长度
block_size | int | 每块 token 数
num_pages | int | 总页数
```

```output-schema
out | torch.Tensor | PagedAttention 输出，形状 (Q, D)；按 block_table 索引页式 K/V
```

### 知识解析

## Paged Attention：分页 KV cache

### 1. 提出背景

LLM 推理服务的核心瓶颈是 KV cache。每条请求需要一段连续的显存放置 KV：

$$M_\text{KV per request} = 2 L S h_{kv} d_k \cdot \text{dtype}$$

但不同请求的长度差异极大（聊天可能 200 token、文档摘要可能 8000 token），且生成长度事先未知。传统做法预留每条请求的最大长度，朴素分配下 KV cache 利用率仅 20–40%，大量显存被"已分配但未使用"的空洞占据。

[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) 借鉴操作系统虚拟内存的页表机制，把每条请求的 KV cache 切成大小固定（如 16 token）的"页"（block），物理页可分散在显存任意位置，逻辑顺序由请求自己的 block table 维护。这就是 vLLM 的核心算子。

### 2. 数据结构

**全局 KV pool**：预先分配的物理页池，每页形状 $(B_\text{blk}, h_{kv}, d_k)$，K 与 V 各占一份；物理地址上无序，由空闲链表管理。

**block table**：每条请求一个整数数组 $T[b, k]$ 指向请求 $b$ 第 $k$ 个逻辑页对应的物理页。逻辑位置 $p$ 通过 $\text{pid} = T[b, \lfloor p / B_\text{blk}\rfloor],\, \text{offset} = p \bmod B_\text{blk}$ 找到物理位置。

**context length**：每条请求当前的有效 KV token 数 $\ell_b$，告知 kernel 不要越界读取页内空位。

### 3. attention 计算

单步解码：

```
for b in 1..B:
    n_blocks = ceil(context_len[b] / block_size)
    K_b, V_b = [], []
    for k in 0..n_blocks-1:
        pid = block_table[b, k]
        K_b.append(K_pages[pid]); V_b.append(V_pages[pid])
    K_b = concat(K_b)[:context_len[b]]
    V_b = concat(V_b)[:context_len[b]]
    out[b] = softmax(Q[b] @ K_b.T / sqrt(d_k)) @ V_b
```

教学实现以 Python 循环展示语义；生产 CUDA kernel 直接在 GPU 上用 block table 做 gather，不显式拼接——每个 warp 处理一段页，softmax 用 Flash Attention 风格的在线累加跨页合并。

### 4. 关键设计

**(1) 页大小 $B_\text{blk}$ 的折中。**

页太小（$B_\text{blk} = 1$）：block table 体积大、kernel 启动开销线性增；页太大（$B_\text{blk} = 256$）：内部碎片高。vLLM 默认 $B_\text{blk} = 16$。

**(2) 内存共享与 Copy-on-Write。**

多个请求共享同一前缀（系统 prompt、多 beam 同一历史）时，让它们的 block table 指向同一组物理页。开始写入新页时分配独立页并复制（COW）。这是 vLLM 实现 prefix caching、beam search、parallel sampling 高效率的关键。

**(3) 与 GQA/MLA 的组合。**

页内布局 $(B_\text{blk}, h_{kv}, d_k)$ 自然支持 GQA 的 $h_{kv} < h$；MLA 下页内变为 $(B_\text{blk}, r)$，逻辑一致。

**(4) 调度与显存收益。**

显存紧张时可把某请求的若干页 swap 到 host RAM，后续再 swap 回。配合 continuous batching，请求可以在任意 token 边界加入/退出 batch。实证 vLLM 把 LLaMA-2 13B 的吞吐相对朴素实现提升 2–4 倍。

### 5. 实现要点

(1) block table 是 int32 索引张量，配合 `torch.gather` 或自定义 CUDA kernel 完成查找。

(2) `context_len` 必须显式传入，越界位置的注意力贡献必须置 0（kernel 通过 mask 实现）。

(3) 新 token 写入按 $\ell_b \bmod B_\text{blk}$ 决定当前页的 slot，溢出时分配新页并更新 block table。

(4) 请求结束时所有页归还空闲链表，元数据 $O(1)$ 完成，无需移动数据。

(5) 多 GPU TP：K/V pool 沿 head 维切分，block table 在所有 GPU 上同步复制（页编号一致）。

### 6. 与传统 KV cache 对比

| 维度 | 连续 KV cache | Paged KV cache |
|---|---|---|
| 分配 | 每请求连续显存 | 固定大小页池 |
| 浪费 | 预分配上限 - 实际 | 仅末页内部碎片 |
| 共享 | 难 | block table 自然支持 |
| 调度灵活性 | 低 | 高（页可换入换出） |
| 实现复杂度 | 简单 | 高（kernel + 调度器） |

### 7. 与其它推理优化的协同

continuous batching：请求可独立 batch，页表让"中途加入"无需特殊处理；prefix caching：共享前缀只存一份物理页；speculative decoding：回滚只需还原 block table，不动物理页；MoE + paged expert cache：类似思路用于稀疏专家激活缓存。

### 8. 主要扩展方向

- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)：原始论文，页表 + COW + 调度器。
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)：RadixAttention 在 PagedAttention 之上构建前缀复用 Radix 树。
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://arxiv.org/abs/2401.09670)：把 prefill 与 decode 分到不同 GPU，paged KV 通过高速链路传递。
- [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677)：prefill/decode 解耦的工业实践。

Paged Attention 把"操作系统虚拟内存"思想引入 LLM 推理，让 KV cache 利用率从 30% 量级跃升到 95%+，是 2023 年后所有商用推理服务（vLLM、SGLang、TensorRT-LLM）的事实默认。


---

## 29. NTK-aware RoPE Scaling

- 难度：EASY
- 分类：模型架构
- 链接：https://llmforge.cn/problems/ntk-rope

### 题目描述

实现 NTK-aware RoPE 缩放，用于长上下文外推。

标准 RoPE 在超过训练上下文长度的序列上性能下降。NTK-aware 缩放调整基础频率，保留高频维度同时拉伸低频维度，无需微调即可外推。

**签名:** `ntk_rope(q, k, scale) -> (Tensor, Tensor)`

**参数:**
- `q, k` — 形状 `(B, S, D)` 的张量
- `scale` — 上下文长度比例（新长度/训练长度），如 4× 上下文传 4.0

**返回:** 旋转后的 `(q, k)`，形状不变

**NTK 基底:** `base_new = 10000 * scale^(D/(D-2))`

然后用新基底应用标准 RoPE。

**示例:**

```python
import torch
q = torch.randn(2, 16, 32)
k = torch.randn(2, 16, 32)
q_rot, k_rot = ntk_rope(q, k, scale=4.0)
```

**测试样例格式：**

```input-schema
q | torch.Tensor | 查询张量 Q
k | torch.Tensor | 键张量 K
```

```output-schema
q_rot | torch.Tensor | NTK 缩放后旋转的 Q，形状同输入
k_rot | torch.Tensor | NTK 缩放后旋转的 K，形状同输入
@expected 格式 | str | "q_rot=[...] | k_rot=[...]"，分别列出旋转后 Q 和 K 的完整数值
```

### 知识解析

## NTK-aware RoPE：通过频率基底拉伸实现长度外推

### 1. 提出背景

RoPE 在预训练上下文 $L_\text{train}$ 内表现良好，但当推理上下文 $L_\text{test}$ 超过 $L_\text{train}$ 时，注意力 logits 急剧崩塌，模型几乎无法生成有意义的输出。原因在于 RoPE 的低频维度 $\theta_i = 10000^{-2i/d}$ 在 $i$ 较大时极小，相位 $\phi = m\theta_i$ 在训练阶段从未跨越 $2\pi$ 的完整周期，模型只见过该相位的一个小弧段；外推到 $L_\text{test} \gg L_\text{train}$ 时相位进入未见区域，注意力打分函数失效。

[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) 提出 Position Interpolation（PI），把所有位置 $m$ 缩放为 $m / s$，使外推区落入训练相位范围。但 PI 对所有维度均匀压缩，会破坏高频细节。

Reddit 用户 `bloc97` 在 r/LocalLLaMA 讨论中提出 NTK-aware 方案：不缩放位置，而是放大基底 $\text{base}$，让低频维度被拉伸、高频维度几乎不变，从而保留细粒度位置感知。

### 2. 核心思想

NTK-aware 缩放的核心是观察：RoPE 的频率谱 $\theta_i = \text{base}^{-2i/d}$ 在不同维度上扮演不同角色。

- 高频维度（$i$ 接近 0）：$\theta_i \to 1$，编码局部位置差，对相邻 token 关系敏感
- 低频维度（$i$ 接近 $d/2$）：$\theta_i \to 0$，编码全局位置，对长距离关系敏感

PI 把所有 $m$ 同等压缩，破坏了高频的局部建模能力。NTK-aware 的思路是：选一个新的基底 $\text{base}'$，使得最低频维度恰好满足 $\text{base}'^{-2((d/2)-1)/d} \cdot L_\text{test} \le \theta_{(d/2)-1} \cdot L_\text{train}$，即最低频在新上下文长度下的相位与原训练区间一致。

推导得到：

$$\text{base}' = \text{base} \cdot s^{d/(d-2)},\quad s = L_\text{test} / L_\text{train}$$

高频维度 $\theta_i \approx 1$ 几乎不受 $\text{base}$ 变化影响，低频维度被显著拉伸。

### 3. 数学定义

标准 RoPE 频率：

$$\theta_i = \text{base}^{-2i/d},\quad i = 0, 1, \ldots, d/2 - 1$$

NTK-aware 新频率：

$$\theta_i' = \text{base}'^{-2i/d} = (\text{base} \cdot s^{d/(d-2)})^{-2i/d}$$

对 $i = 0$：$\theta_0' = 1 = \theta_0$，高频完全保留。

对 $i = d/2 - 1$（最低频）：

$$\theta_{d/2-1}' = \text{base}'^{-(d-2)/d} = \text{base}^{-(d-2)/d} \cdot s^{-1} = \theta_{d/2-1} \cdot s^{-1}$$

恰好等价于把最低频对应的相位压缩 $s$ 倍，与 PI 在该维度上的效果一致。

应用方式与标准 RoPE 相同，对每对相邻维度施加旋转：

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = R(m \theta_i') \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

### 4. 关键设计

**(1) 非均匀缩放。** 不同于 PI 在所有维度上施加相同的位置压缩 $1/s$，NTK-aware 通过基底变化让缩放因子随维度从 1（最高频）平滑过渡到 $s^{-1}$（最低频）。这一设计保留了高频维度对相邻 token 关系的精细分辨力。

**(2) 无需微调。** NTK-aware 是纯推理时的位置编码调整，权重保持不变。这一性质使其极易部署：只需在生成代码中替换频率张量，即可把 4 K 上下文模型零样本扩展到 16 K 甚至 32 K。

**(3) 指数 $d/(d-2)$ 的来源。** 选择 $\text{base}' = \text{base} \cdot s^{d/(d-2)}$ 是为了让最低频维度的相位刚好等价于 PI 缩放后的相位。$d = 128$ 时 $d/(d-2) = 128/126 \approx 1.016$，因此 $\text{base}'$ 与 $\text{base} \cdot s$ 极接近。$s = 4$ 时 $\text{base}' \approx 4.08 \cdot 10^4$。

**(4) 性能上限。** NTK-aware 通常可将上下文扩展 2–8 倍而不显著降低质量，但当 $s$ 超过 16 后效果开始衰减。后续工作 [YaRN](https://arxiv.org/abs/2309.00071) 通过引入 ramp 函数与温度修正进一步把外推因子推至 32 倍以上。

### 5. 复杂度与外推效果

推理阶段额外开销为零：只需在初始化时按新基底计算 $\cos, \sin$ 表。表大小 $L_\text{test} \cdot d / 2 \cdot 4\,\text{B}$，$L_\text{test} = 16 \times 10^3, d = 128$ 时约 $4.1\,\text{MB}$。

以 LLaMA-7B（$L_\text{train} = 2048$）为例：

- PI scale = 4：困惑度 $\approx 5.8$（4 K 上下文）
- NTK-aware scale = 4：困惑度 $\approx 5.5$（4 K 上下文）
- NTK-aware scale = 8：困惑度 $\approx 5.9$（16 K 上下文）

相比从头训练 16 K 上下文，NTK-aware 节省了数百 GPU 天的计算。

### 6. 与相关方法对比

| 方法 | 调整对象 | 需要微调 | 高频保留 |
|---|---|---|---|
| 直接外推 | 无 | 否 | 是 |
| PI（线性内插） | 位置 $m \to m/s$ | 推荐 | 否 |
| NTK-aware | 基底 $\text{base} \to \text{base}'$ | 否 | 是 |
| NTK-by-parts | 分段缩放 | 否 | 是 |
| YaRN | NTK + ramp + 温度 | 可选 | 是 |

### 7. 实现要点

(1) 新基底应在频率张量初始化时计算，而非在每次前向中重算；可在模型构造时一次性生成 $\cos, \sin$ 表。

(2) 缩放因子 $s$ 应取 `target_length / original_length`，而非 `target_length / current_seq_len`；后者会随推理 batch 中的最大长度变化，导致缓存失效。

(3) 与 KV cache 配合时需注意：cache 中的 $K$ 已经按某个基底旋转过，若中途切换基底必须重算整段 cache。生产环境通常在加载模型时固定 $s$。

(4) $d = 2$ 是奇异点（$d/(d-2)$ 分母为零），实际 LLM head dim 通常 $\ge 64$，无需特别处理。

(5) 经验上 $s$ 设置略大于实际外推比（如目标 16 K 时取 $s = 4.5$ 对应 $L_\text{train} = 4 K$）能获得最佳质量，因为外推区域边界附近仍可能略有衰减。

### 8. 主要扩展方向

- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)：在 NTK-aware 基础上引入按波长分段的 ramp 函数与 attention 温度修正，把上下文窗口扩展能力提升到 64 K 以上。
- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)：PI 方法，与 NTK-aware 互为对照基线。
- [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)：用进化搜索为每个维度学习独立的缩放因子，把上下文推至 2 M。
- [Code Llama: Open Foundation Models for Code](https://arxiv.org/abs/2308.12950)：把 RoPE 基底直接改为 $10^6$，等价于一种隐式的 NTK-aware，专门用于长代码上下文。


---

## 30. Diffusion Noise Schedules

- 难度：EASY
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/noise-schedule

### 题目描述

实现扩散模型中使用的三种噪声调度。

每种调度返回 `alpha_bar`（ᾱ），即各时间步 (1 - β) 的累积乘积。ᾱ_t 控制信噪比：接近 1 表示主要是信号，接近 0 表示主要是噪声。

**签名:** `noise_schedule(num_timesteps, schedule_type='cosine') -> Tensor`

**参数:**
- `num_timesteps` — 扩散时间步数 T
- `schedule_type` — `'linear'`、`'cosine'` 或 `'sigmoid'` 之一

**返回:** 形状为 `(num_timesteps,)` 的 `alpha_bar` 张量，值域 (0, 1]，单调递减

**公式:**

`linear`：β_t = β_start + (β_end − β_start) × t/(T−1)，然后 ᾱ = cumprod(1 − β)
- 使用 β_start=1e-4，β_end=0.02

`cosine`：ᾱ_t = cos²((t/T + s)/(1+s) × π/2) / cos²(s/(1+s) × π/2)
- 使用 s=0.008，截断到 [0.0001, 0.9999]

`sigmoid`：β_t = sigmoid(t/T × 12 − 6)，缩放到 [β_start, β_end]，然后 ᾱ = cumprod(1 − β)
- 使用 β_start=1e-4，β_end=0.02

**示例:**

```python
import torch
for stype in ['linear', 'cosine', 'sigmoid']:
    out = noise_schedule(100, stype)
# result shape: torch.Size([100])
```

**测试样例格式：**

```input-schema
num_timesteps | int | 总时间步数（脚本会迭代 linear/cosine/sigmoid 三种调度）
```

```output-schema
alpha_bar | torch.Tensor | 累积 alpha，形状 (num_timesteps,)；单调递减，值域 (0, 1]
```

### 知识解析

## 扩散噪声调度（Noise Schedule）

### 1. 提出背景

去噪扩散概率模型（DDPM）通过正向加噪过程 $q(x_t | x_{t-1}) = \mathcal{N}(\sqrt{1-\beta_t}\, x_{t-1}, \beta_t I)$ 将数据 $x_0$ 逐步噪化为标准正态分布。定义 $\alpha_t = 1 - \beta_t$、$\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$，则有：

$$q(x_t|x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\, x_0, (1-\bar\alpha_t) I)$$

$\bar\alpha_t$ 直接决定信噪比 $\text{SNR}(t) = \bar\alpha_t / (1 - \bar\alpha_t)$。在 $T = 1000$ 步设定下，若 $\bar\alpha_t$ 衰减过快，中间时间步全部进入「高噪低信」区间，模型在大部分采样轨迹上无法获得有效梯度；衰减过慢则末端 $x_T$ 仍残留可见结构，与训练时假设的 $x_T \sim \mathcal{N}(0, I)$ 不一致。$\{\beta_t\}_{t=1}^{T}$ 的具体函数形式即噪声调度。

### 2. 三种主流调度的核心思想

**Linear schedule** 由 [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) 提出，将 $\beta_t$ 在 $[\beta_\text{start}, \beta_\text{end}] = [10^{-4}, 0.02]$ 之间线性插值。其优点是实现简单，但在 $64 \times 64$ 及以下分辨率下衰减过快，[Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672) 指出大约从 $t = T/2$ 起 $\bar\alpha_t$ 已接近 $0$，后半段几乎不携带信号。

**Cosine schedule** 在同一篇 Improved DDPM 论文中提出。直接定义

$$\bar\alpha_t = \frac{f(t)}{f(0)},\qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot \frac{\pi}{2}\right)$$

其中 $s = 0.008$ 是为了避免 $t = 0$ 处 $\bar\alpha$ 过于接近 $1$ 的微小偏移。该调度在两端（$t \to 0$、$t \to T$）变化平缓，中段近似线性，使中间时间步集中于「信号与噪声混合均衡」的有效训练区间。

**Sigmoid schedule** 把 $\beta_t = \sigma(12 \cdot t/T - 6)$（先压缩再缩放到 $[\beta_\text{start}, \beta_\text{end}]$）。其形状居于线性与余弦之间，在大型图像生成（$256 \times 256$ 及以上）和潜空间扩散里被部分文献当作替代方案。

### 3. 数学定义与参考实现一致性

对于离散步数 $T$，三种调度均返回向量 $\bar\alpha \in (0, 1]^T$，单调非增。

线性调度：

$$\beta_t = 10^{-4} + \frac{t-1}{T-1}\,(0.02 - 10^{-4}),\quad \bar\alpha_t = \prod_{s=1}^{t}(1 - \beta_s)$$

余弦调度：直接由上节 $f(t)$ 给出 $\bar\alpha_t$，并在数值层面截断到 $[10^{-4}, 0.9999]$，避免对数运算时出现 $\log 0$。

Sigmoid 调度：先在 $[-6, 6]$ 上等距取 $T$ 个点 $t_i$，令 $\bar\alpha_i = \sigma(-t_i)$ 后截断。该构造直接给出 $\bar\alpha$ 而非 $\beta$，体现了「先在 $\bar\alpha$ 空间设计、再反推 $\beta$」的设计哲学。

### 4. 关键设计要点

**(1) SNR 视角下的等价表达。** 由 [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512) 提出，将调度抽象为 $\log\text{SNR}(t) = \log\bar\alpha_t - \log(1 - \bar\alpha_t)$ 的单调函数。Linear 调度的 $\log\text{SNR}$ 在末端急剧下降；Cosine 调度近似在 $[t/T \in (0,1)]$ 上线性下降，因而被认为「在 SNR 空间中均匀采样」。

**(2) 末端边界条件。** 训练要求 $q(x_T) \approx \mathcal{N}(0, I)$，即 $\bar\alpha_T \to 0$。若调度过早达到 $0$，会造成「dead steps」；若 $T = 1000$ 时 $\bar\alpha_T$ 仍较大，采样初始点应做近似修正，否则会出现颜色偏移（color shift）。

**(3) 分辨率敏感性。** Improved DDPM 实验表明，$32 \times 32$ 与 $64 \times 64$ 上线性调度尚可接受；$128 \times 128$ 及以上必须使用 cosine 或更慢的衰减。其根因在于像素数增加导致 $\|x_0\|$ 量级增大，相对噪声 $\sqrt{1 - \bar\alpha_t}\,\epsilon$ 必须更慢地接近 $\|x_0\|$ 才能保持有效信号。

**(4) 截断与数值稳定。** 参考实现中 `clamp(min=1e-8, max=1.0)` 是为了避免 $\sqrt{1 - \bar\alpha_t}$ 或 $\sqrt{\bar\alpha_t}$ 在反传时产生 NaN；推理时再用 $\bar\alpha_t$ 计算 $x_0$ 预测，$1/\sqrt{\bar\alpha_t}$ 在末端会放大数值，需要在最后几步使用浮点 32 位防止溢出。

### 5. 推理阶段对调度的依赖

DDPM 反向采样 $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\epsilon_\theta(x_t, t)\right) + \sigma_t z$，方差 $\sigma_t^2 = \beta_t$ 或 $\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\beta_t$。Cosine 调度下 $\beta_t$ 在末段并非常数，使得末段 $\sigma_t$ 较小，采样轨迹更接近确定性。

### 6. 三种调度的横向对比

| 调度 | 形式 | 末段衰减 | 适用分辨率 | 代表论文 |
|---|---|---|---|---|
| Linear | $\beta_t$ 线性 | 较快 | $\le 64$ | [DDPM](https://arxiv.org/abs/2006.11239) |
| Cosine | $\bar\alpha_t = \cos^2(\cdot)$ | 平缓 | 任意 | [Improved DDPM](https://arxiv.org/abs/2102.09672) |
| Sigmoid | $\beta_t = \sigma(\cdot)$ | 中等 | 中高分辨率 | 工程经验 |

### 7. 实现要点

(1) 返回的 $\bar\alpha$ 必须严格单调不增；若由于浮点误差出现局部反向，可在 cumprod 前对 $\beta_t$ 显式 clip 到非负。

(2) 余弦调度的索引应包含 $t = 0$ 到 $t = T$ 共 $T+1$ 点，再取 `alpha_bar[1:]`，否则会出现首步过小偏差。

(3) Linear 调度的 $\beta_\text{start}, \beta_\text{end}$ 与分辨率耦合：低分辨率沿用 $10^{-4}, 0.02$；潜空间扩散（如 Stable Diffusion）使用 $8.5 \times 10^{-4}, 0.012$ 等更小的值。

(4) 训练时 $t$ 的采样分布并非必须均匀。Min-SNR weighting（[Min-SNR](https://arxiv.org/abs/2303.09556)）对损失乘以 $\min(\text{SNR}(t), \gamma)$，是「重新分配调度的有效训练步」的等价手段。

(5) 推理调度可与训练调度解耦。DDIM 允许在训练好的模型上以子集时间步 $\{\tau_1, \dots, \tau_K\}\subset\{1, \dots, T\}$ 采样，只要使用对应的 $\bar\alpha_{\tau_i}$ 即可。

### 8. 主要扩展方向

- [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)：以 $\sigma$ 而非 $\beta$ 为基本设计变量，给出 EDM 调度。
- [Variational Diffusion Models](https://arxiv.org/abs/2107.00630)：学习 $\log\text{SNR}(t)$ 的参数化曲线，将调度纳入梯度优化。
- [Min-SNR Weighting for Diffusion Models](https://arxiv.org/abs/2303.09556)：在固定调度下重新加权时间步，提升收敛速度。
- [Simple Diffusion: End-to-End Diffusion for High Resolution Images](https://arxiv.org/abs/2301.11093)：针对高分辨率提出 shifted cosine 调度。
- [Rectified Flow](https://arxiv.org/abs/2209.03003)：将扩散调度的概念推广为直线传输路径，是 Flow Matching 的基础之一。

调度的选择直接影响 FID、训练收敛速度与采样所需步数，是扩散模型工程化中最早需要确定的设计变量之一。


---

## 31. Multi-Token Prediction Loss

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/multi-token-prediction

### 题目描述

实现 Meta 2024 年论文中的多 Token 预测（MTP）训练损失。

不只预测下一个 token，而是训练 N 个独立的预测头，从相同的隐藏状态同时预测接下来的 N 个 token。对所有头的交叉熵损失取平均。

**签名:** `multi_token_prediction_loss(hidden_states, heads, targets) -> Tensor`

**参数:**
- `hidden_states` — Transformer 隐藏状态 (B, S, D)
- `heads` — N 个权重矩阵的列表，每个形状为 (D, vocab_size)
- `targets` — 目标 token ID (B, S, N)，其中 `targets[:, :, i]` 是第 i 个头的标签

**返回:** 标量均值损失（所有 N 个头的 CE 均值）

**约束:**
- 手动实现交叉熵：log-softmax 后 gather
- 不能使用 F.cross_entropy 或 F.log_softmax
- 使用数值稳定的 log-softmax：exp 前先减去最大值

**示例:**

```python
import torch
B, S, D, vocab, N = 2, 6, 16, 50, 3
hidden = torch.randn(B, S, D)
heads = [torch.randn(D, vocab) for _ in range(N)]
targets = torch.randint(0, vocab, (B, S, N))
loss = multi_token_prediction_loss(hidden, heads, targets)
```

**测试样例格式：**

```input-schema
hidden_states | torch.Tensor | 参数 hidden_states
heads | torch.Tensor | 参数 heads
targets | torch.Tensor | 目标 id 张量
```

```output-schema
loss | torch.Tensor | 标量多 token 预测平均损失
```

### 知识解析

## Multi-Token Prediction（MTP）损失

### 1. 提出背景

标准自回归语言模型仅预测下一个 token：

$$\mathcal{L}_\text{NTP} = -\sum_t \log P(w_{t+1} | w_{\le t})$$

每步监督信号仅来自下一个位置，训练效率受限。实际生成时下游 token 强依赖前序选择，模型需要在每个位置同时具备短程与长程预测能力，但训练目标只暴露短程信号。

[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)（Meta, 2024）提出：从同一隐藏状态 $h_t$ 同时预测未来 $K$ 个 token $w_{t+1}, w_{t+2}, \dots, w_{t+K}$，让每个位置承载更丰富的监督信号，提高样本效率并改善推理质量。该机制后被 DeepSeek-V3 等大规模模型采用作为标准训练目标。

### 2. 核心思想

标准 transformer 在最后一层共享一个 LM head $W \in \mathbb{R}^{D \times V}$ 预测下一个 token。MTP 引入 $K$ 个并行预测头 $W_1, \dots, W_K$，分别预测 $w_{t+1}, w_{t+2}, \dots, w_{t+K}$：

$$P_k(w_{t+k} | w_{\le t}) = \text{softmax}(h_t W_k),\quad k = 1, \dots, K$$

训练损失为 $K$ 个头的交叉熵均值：

$$\mathcal{L}_\text{MTP} = \frac{1}{K}\sum_{k=1}^{K} \mathcal{L}_\text{CE}^{(k)}$$

$k = 1$ 头退化为标准 NTP，$k > 1$ 头需要从相同 $h_t$ 推断更远的未来 token，迫使表示学习"远视"能力。

### 3. 数学定义

给定 transformer 输出隐藏状态 $H \in \mathbb{R}^{B \times S \times D}$、$K$ 个 LM head $\{W_k \in \mathbb{R}^{D \times V}\}_{k=1}^K$、目标张量 $Y \in \{0, \dots, V-1\}^{B \times S \times K}$ 满足 $Y_{i, t, k} = w_{t+k}^{(i)}$。

第 $k$ 头的 logits：

$$Z^{(k)} = H W_k \in \mathbb{R}^{B \times S \times V}$$

第 $k$ 头的交叉熵：

$$\mathcal{L}^{(k)} = -\frac{1}{BS} \sum_{i, t}\log \text{softmax}(Z^{(k)}_{i, t})_{Y_{i,t,k}}$$

总损失：

$$\mathcal{L}_\text{MTP} = \frac{1}{K}\sum_{k=1}^{K}\mathcal{L}^{(k)}$$

### 4. 关键设计

**(1) 共享 transformer 主干，独立 LM head。** $K$ 个头共享 $H$，每个头仅是一个线性层 $W_k$。参数增量为 $K \cdot D \cdot V$，相对完整 transformer（$\sim 10 D^2 \cdot L$）通常 $< 5\%$。这一设计避免主干分叉，保持训练效率。

**(2) 数值稳定的 log-softmax。** 多头训练时每个位置都需做 softmax，词表 $V = 10^5$ 量级时数值精度成为瓶颈：

$$\log \text{softmax}(z)_c = z_c - z_\max - \log\sum_{c'}\exp(z_{c'} - z_\max)$$

必须先减去最大值再 exp，避免溢出。

**(3) 头权重的衰减。** 论文实验显示对 $k$ 较大的头使用较小权重（如 $1/k$）可避免远未来预测的高方差梯度污染主干训练。DeepSeek-V3 使用统一权重并仅在 $K = 2$ 时启用 MTP，平衡训练稳定性与远视收益。

**(4) 推理时的解码加速。** MTP 还可作为投机解码（speculative decoding）的天然替代：从 $h_t$ 直接得到 $\hat{w}_{t+1}, \dots, \hat{w}_{t+K}$，再用基础模型 $K$-token 并行验证。若全部一致则一次前向解码 $K$ 个 token，吞吐提升约 $K \times$。

### 5. 复杂度与显存

以 $B = 4$、$S = 2048$、$D = 4096$、$V = 32000$、$K = 4$ 为例：

- 标准 NTP logits：$B \times S \times V = 2.6 \times 10^8$ 元素，fp32 占 $1.05\,\text{GB}$。
- MTP logits：$K$ 倍即 $4.2\,\text{GB}$，需配合 chunked CE 或 fp16 计算。
- LM head 参数：标准 $D \times V = 1.31 \times 10^8$；MTP 多 $K - 1$ 份共 $5.24 \times 10^8$。
- 计算量增加约 $K \times$ 在 LM head 与 CE 上，主干 transformer 不变。

相对总训练成本，MTP 的额外开销通常 $< 15\%$，远小于其样本效率提升带来的总训练时间节省。

### 6. 实现要点

(1) 目标张量构造：`targets[..., k] = input_ids[:, (k+1):S+k+1]`，注意右侧填充足够 padding 防越界。

(2) $K$ 个头可用一个大矩阵 $W \in \mathbb{R}^{D \times KV}$ 实现并 `reshape(..., K, V)`，减少 GEMM kernel launch 开销。

(3) 各头使用独立的 LM head 时 tied embedding（输入 embedding 与 LM head 权重共享）仅作用于 $k = 1$ 头，其余头需独立参数。

(4) 训练时 $K$ 个头的损失通常等权求和，但可监控各头单独的 PPL 判断"远视"学习进度。$k = K$ 头的 PPL 应稳定下降，否则说明该头未学到有效信号。

(5) 推理时只使用 $k = 1$ 头（与标准 NTP 一致），其余头可丢弃或保留用于投机解码。

### 7. 与相关方法对比

| 方法 | 训练目标 | 头数 | 推理用途 |
|---|---|---|---|
| NTP（标准） | $P(w_{t+1} | w_{\le t})$ | 1 | 主流推理 |
| MTP | $\{P(w_{t+k} | w_{\le t})\}_{k=1}^K$ | $K$ | NTP 头主推理 + 投机加速 |
| Span Corruption（T5） | 预测被 mask 的 span | 1 | 主流推理 |
| PrefixLM | 双向编码 prefix + 单向 decode | 1 | 主流推理 |

### 8. 主要扩展方向

- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)：MTP 的原始论文，在 7B 与 13B 规模上验证。
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)：将 MTP 引入万亿参数 MoE 训练，并配合投机解码实现 $1.8 \times$ 推理加速。
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)：以 MTP 思路实现投机解码，只在推理阶段微调多头。
- [Speculative Decoding](https://arxiv.org/abs/2211.17192)：以 draft 模型预测多 token 再由大模型验证的通用加速框架，MTP 是其单模型变体。


---

## 32. MoE Load Balancing Loss

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/moe-load-balance

### 题目描述

实现 Switch Transformer / DeepSeek 风格混合专家（MoE）中的辅助负载均衡损失。

没有这个损失，MoE 模型会退化：所有 token 都路由到同一个专家，浪费容量。该损失通过将不可微的路由分数与可微的概率项结合，惩罚不均匀的 token 分布。

**签名:** `moe_load_balance_loss(router_logits, num_experts) -> Tensor`

**参数:**
- `router_logits` — softmax 前的原始路由分数 (N_tokens, num_experts)
- `num_experts` — 专家数量

**返回:** 标量辅助损失

**公式:**
- `f_i` = 路由到专家 i 的 token 比例（通过 argmax，不可微）
- `P_i` = 专家 i 的平均路由概率（通过 softmax，可微）
- `L_aux = num_experts * Σ(f_i * P_i)`

**注意:** 梯度只通过 `P_i`（softmax 项）传播，`f_i` 是停止梯度的计数项。

**示例:**

```python
import torch
N_tokens, num_experts = 16, 4
logits = torch.randn(N_tokens, num_experts)
loss = moe_load_balance_loss(logits, num_experts)
```

**测试样例格式：**

```input-schema
router_logits | torch.Tensor | router 的 logits
num_experts | int | 专家数
```

```output-schema
loss | torch.Tensor | 标量负载均衡损失；N·Σ(f_i·P_i)
```

### 知识解析

## MoE 负载均衡损失

### 1. 提出背景

稀疏混合专家（Mixture-of-Experts, MoE）通过路由器 $G(x)$ 将每个 token 分发到 $N$ 个并行专家中的 top-$k$ 个，从而以 $\Theta(k/N)$ 的激活比例换取近似 $N$ 倍参数容量。考虑 $N = 64$、$k = 2$ 的 MoE 层，每 token 实际激活的专家参数仅占总量的 $2/64 = 3.125\%$。

然而 MoE 训练存在路由崩塌问题：训练初期某些专家因初始化扰动获得轻微优势，路由器倾向把更多 token 发给这些专家，导致它们梯度更新更频繁、表示更强，反过来进一步抢走 token，形成正反馈。最终常出现 1～2 个超载专家承担 80% 以上 token，其余专家无法获得有效梯度。

额外问题是计算资源利用率：MoE 通常通过 expert parallelism 分散到不同设备，负载不均会让某些 GPU 满载阻塞、另一些空闲等待，吞吐被瓶颈设备限制。

### 2. 核心思想

负载均衡损失由 [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) 与 [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) 提出，思想是构造一个辅助标量损失 $\mathcal{L}_\text{aux}$，当且仅当 token 在专家间均匀分配时取得最小值，并以小权重加到主任务损失上：

$$\mathcal{L}_\text{total} = \mathcal{L}_\text{task} + \alpha\, \mathcal{L}_\text{aux},\quad \alpha \approx 10^{-2}$$

关键设计是让损失既反映实际路由频率（不可微但准确），又含可微的路由概率（提供梯度路径），通过二者乘积把均衡压力传回 router 参数。

### 3. 数学定义

设 batch 内 token 数为 $T$，专家数为 $N$。路由器对每个 token $t$ 输出 logits $z_t \in \mathbb{R}^N$，softmax 后得概率向量 $p_t = \text{softmax}(z_t)$。

定义两个统计量：

$$f_i = \frac{1}{T}\sum_{t=1}^{T} \mathbb{1}[\arg\max_j p_{t,j} = i]$$

$$P_i = \frac{1}{T}\sum_{t=1}^{T} p_{t,i}$$

$f_i$ 是被路由到专家 $i$ 的 token 比例（通过 argmax，离散不可微），$P_i$ 是专家 $i$ 的平均路由概率（连续可微）。负载均衡损失为：

$$\mathcal{L}_\text{aux} = N \sum_{i=1}^{N} f_i \cdot P_i$$

前缀因子 $N$ 用于归一化：完全均衡时 $f_i = P_i = 1/N$，$\mathcal{L}_\text{aux} = N \cdot N \cdot (1/N)^2 = 1$。

### 4. 关键设计

**(1) $f_i$ 不可微但提供"实际负载"信号。** $f_i$ 由 argmax 得到，反向传播时其梯度恒为零，等同于 stop-gradient 系数。它的作用是放大已经过载的专家所对应的损失项：若 $f_i$ 很大，则 $P_i$ 上的梯度被放大，迫使 router 降低该专家的概率。

**(2) $P_i$ 提供唯一可微路径。**

$$\frac{\partial \mathcal{L}_\text{aux}}{\partial z_{t,j}} = N \sum_i f_i\, \frac{\partial P_i}{\partial z_{t,j}}$$

而 $\partial P_i / \partial z_{t,j} = (p_{t,i}(\delta_{ij} - p_{t,j}))/T$。梯度只通过 $P_i$ 流向 router 参数 $W_\text{router}$，与 expert 内部参数完全解耦。

**(3) 最小值证明。** 由 Cauchy-Schwarz 不等式 $\sum_i f_i P_i \ge (\sum_i \sqrt{f_i P_i})^2 / N$，再结合 $\sum_i f_i = \sum_i P_i = 1$，可得当且仅当所有 $f_i = P_i = 1/N$ 时损失取最小值 $1$。

**(4) 容量因子（capacity factor）配合使用。** 仅靠辅助损失无法严格保证均衡，实际实现中给每个专家设置一个容量上限：

$$C = \text{capacity\_factor} \cdot \frac{T \cdot k}{N}$$

超出容量的 token 被丢弃或回退到下一选择，与 $\mathcal{L}_\text{aux}$ 配合保证训练与推理时的硬约束。

### 5. 复杂度与开销

负载均衡损失的额外计算开销可忽略：相比 expert FFN 的 $O(T d_\text{model} d_\text{ff})$ FLOPs，aux loss 仅需 $O(TN)$ 计算（softmax 已在 router 中计算）。对 $T = 8192$、$N = 64$，aux loss 计算量约为 $5 \times 10^5$ 次浮点运算，相比 expert FFN 的 $10^{10}$ 量级几乎为零。

### 6. 实现要点

(1) `argmax` 使用 `torch.argmax(probs, dim=-1)` 取得 top-1 索引，需 `F.one_hot(..., num_classes=N).float()` 转回 one-hot 形式才能与平均概率相乘。

(2) $f_i$ 计算时应用 `.detach()` 显式切断梯度（虽然 argmax 已经不可微，显式 detach 可避免框架自动微分尝试构建图）。

(3) MoE 多层堆叠时，每层各自计算 aux loss 后求和，再乘以全局系数 $\alpha$，避免每层独立加权导致总损失尺度漂移。

(4) 分布式训练下 router 的 $p_t$ 与 token 索引分布在不同设备上，$f_i$ 与 $P_i$ 需要 all-reduce 跨卡聚合，才能反映全局均衡状态。

(5) top-$k > 1$ 时 $f_i$ 改为统计每个专家被选入 top-$k$ 集合的 token 比例，并需相应除以 $k$ 保持归一化。

### 7. 与其他均衡机制对比

| 机制 | 可微性 | 是否硬约束 | 计算成本 |
|---|---|---|---|
| Switch aux loss | 是（通过 $P_i$） | 否 | $O(TN)$ |
| Expert capacity drop | 否 | 是 | $O(T \log T)$ |
| Router z-loss | 是 | 否 | $O(TN)$ |
| Expert Choice routing | 否 | 是 | $O(TN)$ |

### 8. 主要扩展方向

- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)：将 top-2 简化为 top-1，配合 aux loss 训练 $1.6 \times 10^{12}$ 参数模型。
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)：引入 router z-loss 抑制 router logits 数值漂移，稳定 fp16 训练。
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)：top-2 路由 8 个专家，单 batch 跨多个专家的并行调度细节公开。
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)：细粒度专家拆分 + 共享专家，在更高路由数下保持均衡。


---

## 33. Mixture of Experts (MoE)

- 难度：HARD
- 分类：模型架构
- 链接：https://llmforge.cn/problems/moe

### 题目描述

实现混合专家（MoE）层（nn.Module）。

MoE 通过学习的路由器将每个 token 路由到 top-k 个专家，用 softmax 归一化的权重组合它们的输出，实现条件计算。

**签名:** `MixtureOfExperts(d_model, d_ff, num_experts, top_k=2)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (B, S, d_model)

**返回:** 输出张量 (B, S, d_model)

**约束:**
- 路由器：`nn.Linear(d_model, num_experts)` -> topk -> softmax
- 每个专家：Linear -> ReLU -> Linear
- 专家存储在 `self.experts`（nn.ModuleList）中

**示例:**

```python
import torch, torch.nn as nn
moe = MixtureOfExperts(d_model=32, d_ff=64, num_experts=4, top_k=2)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
x | torch.Tensor | 输入张量 x
d_ff | int | 前馈维度
num_experts | int | 专家数
top_k | int | 激活专家数
```

```output-schema
out | torch.Tensor | MoE 输出，形状同输入；按 top-k 路由到专家加权融合
```

### 知识解析

## Mixture of Experts（MoE）：稀疏激活的条件计算层

### 1. 提出背景

密集 Transformer 在每个 FFN 上对全部参数施加计算：单层 FFN 的 FLOPs 为 $2 B S \cdot 4 d^2 \cdot 2 = 16 B S d^2$。当 $d = 4096, S = 2048, B = 1$ 时单层即 $5.50 \times 10^{11}$ FLOPs。在万亿参数规模下，密集模型训练成本与推理时延都难以承受。

[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) 提出 sparsely-gated MoE：把单个 FFN 替换为 $N$ 个并行的专家 FFN，每个 token 只路由到 $k$ 个专家（通常 $k = 2$）。模型总参数随 $N$ 线性扩张，但每 token 的激活参数与 FLOPs 仅与 $k$ 成正比，实现「参数规模与计算成本解耦」。

### 2. 核心思想

MoE 的核心是稀疏路由（sparse routing）。给定输入 $x \in \mathbb{R}^d$，路由器 $G$ 输出 $N$ 个专家的得分：

$$g(x) = \text{softmax}(\text{TopK}(W_R\, x, k))$$

TopK 操作保留得分最高的 $k$ 个专家、其余置为 $-\infty$，softmax 后这些维度归零。最终输出：

$$y = \sum_{e \in \text{TopK}(x)} g_e(x) \cdot E_e(x)$$

其中 $E_e$ 是第 $e$ 个专家的 FFN。每个 token 仅触发 $k$ 个专家的前向计算，其余专家不参与。

### 3. 数学定义

设输入 $X \in \mathbb{R}^{B \times S \times d}$。路由：

$$L = X W_R,\quad W_R \in \mathbb{R}^{d \times N}$$

$L \in \mathbb{R}^{B \times S \times N}$。TopK 选择：

$$\text{vals}, \text{idx} = \text{TopK}(L, k)$$

$\text{vals} \in \mathbb{R}^{B \times S \times k}$，$\text{idx} \in \{0, \ldots, N-1\}^{B \times S \times k}$。门控权重：

$$g_{b,s,i} = \frac{\exp(\text{vals}_{b,s,i})}{\sum_{j=1}^{k} \exp(\text{vals}_{b,s,j})}$$

注意 softmax 仅在 $k$ 个候选专家间归一化，不跨整个 $N$ 维。每个专家：

$$E_e(x) = W_2^{(e)}\, \text{GELU}(W_1^{(e)} x + b_1^{(e)}) + b_2^{(e)}$$

$W_1^{(e)} \in \mathbb{R}^{d_\text{ff} \times d}, W_2^{(e)} \in \mathbb{R}^{d \times d_\text{ff}}$，$d_\text{ff}$ 通常等于 $4d$。

输出聚合：

$$y_{b,s} = \sum_{i=1}^{k} g_{b,s,i} \cdot E_{\text{idx}_{b,s,i}}(x_{b,s})$$

### 4. 关键设计

**(1) TopK 稀疏路由。** $k$ 通常取 1 或 2。$k = 1$（Switch Transformer）每 token 仅一个专家，路由实现最简；$k = 2$（GShard、Mixtral）保留一定冗余，对路由器误差更鲁棒。代价是 $k$ 越大计算量越高。

**(2) 负载均衡损失（load balancing loss）。** 朴素路由会出现「赢家通吃」：少数专家承担大部分 token，其余专家长期处于低占用状态。引入辅助损失：

$$\mathcal{L}_\text{aux} = N \cdot \sum_{e=1}^{N} f_e \cdot P_e$$

其中 $f_e$ 是 batch 中路由到专家 $e$ 的 token 比例，$P_e$ 是路由器对专家 $e$ 的平均得分。最小化该损失推动 $f_e, P_e$ 均接近 $1/N$，使各专家均匀承担计算。

**(3) 专家容量（capacity factor）。** 实际硬件需为每个专家分配固定大小的缓冲区。设容量 $C = \lceil c \cdot k \cdot S / N \rceil$，其中 $c$ 为 capacity factor（通常 1.0–1.5）。超出容量的 token 被丢弃（dropped），其残差通道仍可传递信息但不经过 FFN 变换。$c$ 过小丢弃率高，$c$ 过大浪费显存。

**(4) softmax 归一化位置。** 在 TopK 之前还是之后做 softmax 影响梯度回传：先 softmax 再 TopK 可保留所有专家梯度，但 TopK 操作不可微，实际效果差异不大；先 TopK 再在 $k$ 个候选上 softmax 是 Switch Transformer 与 Mixtral 的标准做法。

### 5. 复杂度与显存

FLOPs：每 token 仅 $k$ 个专家激活，FFN 计算量为 $k \cdot 8 d^2$，与密集模型的 $8 d^2$ 相比仅多 $k$ 倍。但参数量从 $8 d^2$ 扩展到 $N \cdot 8 d^2$。

以 Mixtral 8x7B 为例：$N = 8, k = 2, d = 4096, d_\text{ff} = 14336$。

- 单专家 FFN 参数：$2 \cdot d \cdot d_\text{ff} = 1.17 \times 10^8$
- 总参数（仅 FFN）：$N \cdot 1.17 \times 10^8 = 9.4 \times 10^8$
- 每 token 激活参数：$k \cdot 1.17 \times 10^8 = 2.35 \times 10^8$

推理时每 token 的 FFN FLOPs 等价于一个 $k = 2$ 的密集模型，但模型总容量是其 4 倍（$N/k = 4$）。

显存方面，训练时所有专家参数必须驻留显存，单卡难以承载；通常采用 expert parallelism，将专家分布到多卡上，token 通过 all-to-all 通信路由到对应卡。

### 6. 与密集 FFN 的对比

| 维度 | 密集 FFN | MoE FFN |
|---|---|---|
| 参数 / 层 | $8 d^2$ | $N \cdot 8 d^2$ |
| FLOPs / token | $8 d^2$ | $k \cdot 8 d^2$ |
| 通信 | 无 | all-to-all（多卡） |
| 负载均衡 | 自然均衡 | 需辅助损失 |
| 部署难度 | 低 | 高（路由 + 容量） |

### 7. 实现要点

(1) 路由器是一个 `nn.Linear(d, N)`，输出 logits 后做 TopK；TopK 的索引用于从 `nn.ModuleList(experts)` 中选取专家。实现时常用 token-wise dispatch：把所有 token 按路由结果重新排序，每个专家接收一段连续的 token 子集，计算完再 scatter 回原位。

(2) 训练时辅助损失系数通常取 $\alpha = 10^{-2}$，过大会牺牲质量，过小则负载不均。某些工作（DeepSeek-MoE）使用专家偏置而非 aux loss。

(3) 容量溢出时被丢弃的 token 仍通过残差通道传递信息，对模型最终表现影响有限；推理阶段常将 $c$ 调到 1.5 或更大以保证零丢弃。

(4) 多卡 expert parallelism 中，all-to-all 通信开销显著，需用 NVLink 或 InfiniBand 才能保证吞吐。专家越多通信越重，实践中 $N = 8, 16, 32$ 最常见。

(5) 推理阶段路由器可在 fp16 / bf16 下计算，但 TopK 与索引必须在更高精度下保证稳定；混合精度路由错误会显著降低生成质量。

### 8. 主要扩展方向

- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)：采用 $k = 1$ 的极简路由，把 MoE 推至 1.6 T 参数。
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)：提出 $k = 2$ 路由与多卡专家并行的工程实现。
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)：开源 8x7B SMoE，每 token 激活 2 个专家，证明 MoE 在开源社区可达 GPT-3.5 水平。
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)：把专家细分为更小粒度（如 64 个细专家 + 共享专家），提升专业化程度。


---

## 34. SwiGLU MLP

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/mlp

### 题目描述

实现 SwiGLU MLP（nn.Module）。

SwiGLU 是 LLaMA 等现代 LLM 使用的门控 MLP 变体：对一个投影应用 SiLU 门控，与另一个投影逐元素相乘。

**签名:** `SwiGLUMLP(d_model, d_ff)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (*, d_model)

**返回:** 输出张量 (*, d_model)

**约束:**
- 三个投影：gate_proj(d, d_ff)、up_proj(d, d_ff)、down_proj(d_ff, d)
- `forward(x) = down_proj(silu(gate_proj(x)) * up_proj(x))`
- SiLU(x) = x * sigmoid(x)

**示例:**

```python
import torch, torch.nn as nn
mlp = SwiGLUMLP(d_model=64, d_ff=128)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
d_ff | int | 前馈维度
x_shape | tuple | 输入张量形状
```

```output-schema
out | torch.Tensor | SwiGLU MLP 输出，形状同输入；down(silu(gate(x)) · up(x))
```

### 知识解析

## SwiGLU MLP：门控前馈网络

### 1. 提出背景

Transformer 的前馈网络（FFN）最初由 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 给出，形式为两层线性变换夹一个 ReLU 激活：

$$\text{FFN}(x) = W_2 \, \text{ReLU}(W_1 x + b_1) + b_2$$

隐藏维度通常取 $d_\text{ff} = 4 d_\text{model}$。这一结构在大模型中暴露两个问题：ReLU 在负半轴梯度为 0，部分单元长期处于「死神经元」状态；激活函数为单分支，缺乏门控能力。门控线性单元（GLU）由 [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083) 提出；其在 Transformer FFN 中的系统对比由 [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 给出，SwiGLU 在该论文中表现最佳。LLaMA、PaLM、Mistral 等现代 LLM 均采用 SwiGLU FFN。

### 2. 核心思想

把 FFN 的第一层拆为两个并行投影：一个走非线性「门」，一个走线性「上投影」，二者逐元素相乘后再下投影：

$$\text{SwiGLU}(x) = W_\text{down} \big( \text{SiLU}(W_\text{gate} x) \odot (W_\text{up} x) \big)$$

其中 SiLU（Sigmoid Linear Unit，亦称 Swish）由 [Searching for Activation Functions](https://arxiv.org/abs/1710.05941) 提出：

$$\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$$

相对 ReLU，SiLU 处处可导、负半轴有非零梯度，且在小输入处近似 $z/2$、大正输入处近似 $z$，过渡平滑。

### 3. 数学定义

三个投影矩阵：

$$W_\text{gate}, W_\text{up} \in \mathbb{R}^{d_\text{ff} \times d_\text{model}},\qquad W_\text{down} \in \mathbb{R}^{d_\text{model} \times d_\text{ff}}$$

前向：

$$g = W_\text{gate} x \in \mathbb{R}^{d_\text{ff}},\qquad u = W_\text{up} x \in \mathbb{R}^{d_\text{ff}}$$

$$h = \text{SiLU}(g) \odot u,\qquad y = W_\text{down} h \in \mathbb{R}^{d_\text{model}}$$

通常省略偏置（LLaMA 的 FFN bias = False）。整体复杂度 $O(d_\text{model} \cdot d_\text{ff})$，与标准 FFN 相同量级。

### 4. 隐藏维度的取法

标准 FFN 用 2 个投影 + 1 个激活，参数量 $2 d_\text{model} d_\text{ff}$。SwiGLU 用 3 个投影 + 1 个门控，参数量 $3 d_\text{model} d_\text{ff}$。为了在同等参数预算下进行公平比较，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 把隐藏维度从 $4 d_\text{model}$ 缩放到：

$$d_\text{ff} = \frac{8}{3} d_\text{model}$$

LLaMA 进一步把 $d_\text{ff}$ 取整为 $256$ 的倍数以匹配 GPU tensor core 对齐要求。以 LLaMA-7B 为例：$d_\text{model} = 4096$，$d_\text{ff} = 11008$ 而非 $4096 \times 8/3 \approx 10923$。

### 5. 与其他 FFN 变体的对比

| 变体 | 激活 | 投影数 | 隐藏维度 | 代表模型 |
|---|---|---|---|---|
| 标准 FFN | ReLU | 2 | $4 d$ | 原版 Transformer |
| GeGLU | GELU | 3 | $8d/3$ | T5 1.1 |
| ReGLU | ReLU | 3 | $8d/3$ | — |
| SwiGLU | SiLU/Swish | 3 | $8d/3$ | LLaMA, Mistral, PaLM |
| Squared ReLU | $\text{ReLU}^2$ | 2 | $4d$ | Primer |

### 6. 参数量与计算量

以 $d_\text{model} = 4096, d_\text{ff} = 11008$ 为例：

$$P = 3 \cdot d_\text{model} \cdot d_\text{ff} = 3 \times 4096 \times 11008 = 1.35 \times 10^8$$

对一个长度 $S = 2048$ 的序列单个 batch：

$$F = 2 \cdot S \cdot 3 \cdot d_\text{model} \cdot d_\text{ff} = 1.66 \times 10^{12}\,\text{FLOPs}$$

FFN 通常占整层算力的 70% 左右，是分布式推理优化的重点对象。

### 7. 实现要点

(1) 三个 `nn.Linear` 必须各自独立，不可共享权重；`gate_proj` 与 `up_proj` 形状相同（$d_\text{ff} \times d_\text{model}$），但功能不同。

(2) `F.silu(x)` 等价于 `x * torch.sigmoid(x)`，前者在 PyTorch 内核中融合两步，显存与速度更优。

(3) `bias = False` 是 LLaMA 的标准配置，对应 [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) 提出的 RMSNorm 设计，省去偏置减少非线性敏感的参数。

(4) 推理量化时三个矩阵可分别量化为 INT8 / INT4；FlashFFN 等工程优化将三次 GEMM 融合为一次以减少访存。

(5) 残差连接在 SwiGLU MLP 之外封装：典型 Transformer 块为 `x + SwiGLU(LayerNorm(x))`，Dropout 可放在 SwiGLU 输出与残差加法之间。

### 8. 与门控机制的统一视角

SwiGLU 可视为 LSTM/GRU 门控机制在前馈网络中的推广：「门」决定哪些隐藏维度被强化或抑制，「值」提供具体的内容。这种乘法交互在表达「特征选择 + 特征生成」上比单分支 ReLU 更灵活，是其在大模型上稳定占优的内在原因。

### 9. 主要扩展方向

- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：系统对比 ReGLU、GeGLU、SwiGLU 等门控 FFN。
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)：在 7B–65B 规模上验证 SwiGLU + RMSNorm + RoPE 的组合稳定性。
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)：在 540B 规模上采用 SwiGLU，并探讨与并行训练的协同。
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)：把 SwiGLU FFN 作为 MoE 专家单元，进一步扩展容量。

---

## 35. Multi-Head Latent Attention (MLA)

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/mla

### 题目描述

实现 DeepSeek V2/V3 中的多头潜在注意力（MLA）。

MLA 的核心创新：不缓存完整的 K 和 V 张量，而是将其压缩为低秩潜在向量 `c_kv`，推理时再即时解压。这大幅降低了推理时的 KV 缓存内存占用。

**签名:** `mla_attention(X, W_dkv, W_uk, W_uv, W_q, num_heads) -> Tensor`

**参数:**
- `X` — 输入张量 (B, S, D)
- `W_dkv` — KV 压缩矩阵 (D, kv_rank)
- `W_uk` — K 解压矩阵 (kv_rank, num_heads * D_h)
- `W_uv` — V 解压矩阵 (kv_rank, num_heads * D_h)
- `W_q` — Q 投影矩阵 (D, num_heads * D_h)
- `num_heads` — 注意力头数

**返回:** 输出张量 (B, S, num_heads * D_h)

**步骤:**
1. 压缩：`c_kv = X @ W_dkv` → (B, S, kv_rank)
2. 解压：`K = c_kv @ W_uk`，`V = c_kv @ W_uv`
3. 投影查询：`Q = X @ W_q`
4. 重塑为 (B, num_heads, S, D_h)
5. 缩放点积注意力
6. 重塑输出为 (B, S, num_heads * D_h)

**示例:**

```python
import torch
B, S, D, kv_rank, num_heads, D_h = 2, 6, 64, 16, 4, 8
W_dkv = torch.randn(D, kv_rank)
W_uk  = torch.randn(kv_rank, num_heads * D_h)
W_uv  = torch.randn(kv_rank, num_heads * D_h)
W_q   = torch.randn(D, num_heads * D_h)
X = torch.randn(B, S, D)
out = mla_attention(X, W_dkv, W_uk, W_uv, W_q, num_heads)
# result shape: torch.Size([2, 6, 32])
```

**测试样例格式：**

```input-schema
X | torch.Tensor | 输入张量 x
W_dkv | torch.Tensor | 参数 W_dkv
W_uk | torch.Tensor | 参数 W_uk
W_uv | torch.Tensor | 参数 W_uv
W_q | torch.Tensor | 参数 W_q
```

```output-schema
out | torch.Tensor | MLA 输出，形状 (B, S, num_heads * D_h)
```

### 知识解析

## Multi-Head Latent Attention (MLA)

### 1. 提出背景

GQA/MQA 通过减少 KV head 数把 KV cache 缩小到 $g/h$ 或 $1/h$，但 head 数本身就是表达能力的关键超参，无限缩小会拉低模型质量。能否保留 $h$ 个 query head 不变，仅在 K/V 表示上做信息压缩？

[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) 提出的 MLA 把每个 token 的多头 K/V 压缩到一个低秩潜在向量 $c_{kv} \in \mathbb{R}^{r}$（$r \ll h d_k$）；attention 计算时再把 $c_{kv}$ 在线解压。配合 $W^Q$ 与解压矩阵的吸收技巧，推理时 KV cache 体积接近 MQA、表达能力接近 MHA。DeepSeek-V3 沿用此设计。

### 2. 数学定义

输入 $X \in \mathbb{R}^{B \times S \times d}$，四个投影矩阵：

$$W^{dkv} \in \mathbb{R}^{d \times r},\, W^{uk} \in \mathbb{R}^{r \times h d_k},\, W^{uv} \in \mathbb{R}^{r \times h d_k},\, W^Q \in \mathbb{R}^{d \times h d_k}$$

前向流水线：

1. **压缩**：$C_{kv} = X W^{dkv} \in \mathbb{R}^{B \times S \times r}$，唯一需要缓存的张量。
2. **解压**：$K = C_{kv} W^{uk},\, V = C_{kv} W^{uv}$。
3. **query 投影**：$Q = X W^Q$。
4. reshape 到 $(B, h, S, d_k)$ 后做标准缩放点积注意力，最后经 $W^O$ 回到 $d$。

### 3. 关键设计

**(1) 低秩瓶颈 $r \ll h d_k$。**

DeepSeek-V2 配置 $h = 128, d_k = 128, h d_k = 16384$，压缩秩 $r = 512$，cache 缩减比 $32$。且仅缓存一份 $r$ 维向量（不是 K、V 两份），比 MQA 的 $2 d_k$ 更经济。

**(2) 矩阵吸收让推理无需显式解压。**

attention 中 query 与 key 的点积：

$$Q K^\top = (X W^Q)(C_{kv} W^{uk})^\top = X W^Q W^{uk\top} C_{kv}^\top$$

把 $W^Q W^{uk\top}$ 离线合并成 $\tilde W^Q \in \mathbb{R}^{d \times h r}$，推理时 query 直接与 $C_{kv}$ 做点积，省去 K 的显式重建。类似地把 $V$ 侧 $W^{uv}$ 吸收到 $W^O$。这是 MLA 工程上跑赢 GQA 的关键。

**(3) RoPE 的解耦设计。**

K 压缩到 $r$ 维后标准 RoPE 无法直接套用。DeepSeek-V2 把 K 拆成 $K = [K^c \mid K^r]$：$K^c$ 通过 $C_{kv}$ 在线解压，$K^r \in \mathbb{R}^{d_k^r}$ 由独立小路径生成并施加 RoPE，作为位置通道。cache 中除 $C_{kv}$ 外还需存小 $K^r$（每 token 几十字节）。

**(4) 训练时表达能力等价于 MHA。**

训练阶段不做矩阵吸收，按公式直接走压缩-解压-注意力。低秩 $r = 512$ 在 $h d_k = 16384$ 子空间中保留绝大部分信息（实证 ppl 与 MHA 相当）。

### 4. KV cache 体积对比

| 方案 | cache size | DeepSeek 数值 |
|---|---|---|
| MHA | $2 h d_k \cdot \text{dtype}$ | $\approx 65.5\,\text{kB}$ |
| GQA $g=8$ | $2 g d_k \cdot \text{dtype}$ | $\approx 4.1\,\text{kB}$ |
| MQA | $2 d_k \cdot \text{dtype}$ | $\approx 0.5\,\text{kB}$ |
| MLA | $(r + d_k^r) \cdot \text{dtype}$ | $\approx 1.15\,\text{kB}$ |

MLA 把 KV cache 压到与 MQA 接近的水平，同时保留 $h = 128$ 个独立 query head 的表达能力。

### 5. 推理流水线（含矩阵吸收）

```
prefill: c_kv = x @ W_dkv          # (B, S, r)
         k_rope, q_rope = ...       # 独立 RoPE 通道
         缓存 (c_kv, k_rope)
decode:  c_t = x_t @ W_dkv          # (B, 1, r)
         q_t = x_t @ W_q_absorbed   # 已吸收 W_uk
         scores = q_t @ c_kv^T + rope_term
         out = softmax(scores) @ c_kv  # W_uv 吸收到 W_o
```

整个 decode 路径完全在压缩空间内计算，不需要重建完整 K/V。

### 6. 实现要点

(1) 训练版与推理版的算子顺序不同但数值可对齐；单元测试建议关闭矩阵吸收以与训练逻辑直接比对。

(2) RoPE 通道维度 $d_k^r$ 通常取 $d_k / 2$ 或固定 $64$，过大会侵占主信号。

(3) 多 GPU TP 切分应同步作用在 $h$ 维与 $r$ 维；$r$ 不可整除 TP 大小时需 padding。

(4) 低秩压缩在 bf16 下可能丢约 $1\%$ KV 信息，DeepSeek 训练时部分张量用 fp32 累加。

(5) 与 MoE 配合：MLA 省下的 KV cache 显存正好用于承载更多 expert，整体效率与质量双赢。

### 7. 与其他 KV 压缩方案对比

| 方案 | KV cache | 质量 | 推理改动 |
|---|---|---|---|
| MHA | 高 | 基线 | 无 |
| GQA | 中 | $\approx$ 基线 | K/V head 数变化 |
| MQA | 低 | 略降 | K/V head 数变化 |
| MLA | 低 | $\approx$ 基线 | 矩阵吸收 + 解耦 RoPE |
| KV 量化 | 中（int8/int4） | 视码本而定 | 反量化路径 |

### 8. 主要扩展方向

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)：MLA 在 671B MoE 上的工程实现。
- [DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding](https://arxiv.org/abs/2412.10302)：MLA 在多模态架构中的应用。
- [KV-Cache Compression with Cross-Layer Sharing](https://arxiv.org/abs/2410.18517)：层间共享 KV cache 的进一步压缩方向。
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)：DeepSeek 在 MLA 之上叠加稀疏注意力。

MLA 把 decoder 推理的显存瓶颈从二次方 head 数压到接近常数，让 128 head、千亿参数 MoE 在普通 H100 上仍能高吞吐解码。


---

## 36. Mixed Precision Training Step

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/mixed-precision

### 题目描述

实现一步混合精度训练。

混合精度训练用 fp16 做前向/反向传播（更快、更省内存），同时保留 fp32 主权重以保证数值稳定性。Loss scaling 防止 fp16 梯度下溢。

**签名:** `mixed_precision_step(model, optimizer, loss_fn, x, y, loss_scale=1024.0) -> float`

**参数:**
- `model` — 持有 fp32 参数的 nn.Module
- `optimizer` — 持有 fp32 参数的优化器
- `loss_fn` — 可调用对象 `(output, target) -> 标量损失`
- `x, y` — 输入和目标张量
- `loss_scale` — 反向传播前乘以 loss 的缩放系数

**返回:** 未缩放的 loss 值（float）

**步骤:**
1. 将模型转为 fp16，运行前向传播
2. 计算 loss，乘以 `loss_scale`
3. 对缩放后的 loss 做反向传播
4. 反缩放梯度（除以 `loss_scale`）
5. 更新优化器（fp32 主权重）
6. 将模型恢复为 fp32
7. 返回原始（未缩放）loss

**示例:**

```python
import torch
import torch.nn as nn
model = nn.Linear(8, 4)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
x = torch.randn(4, 8)
y = torch.randn(4, 4)
loss_val = mixed_precision_step(model, opt, nn.functional.mse_loss, x, y)
```

**测试样例格式：**

```input-schema
model | torch.Tensor | 参数 model
optimizer | torch.Tensor | 参数 optimizer
x | torch.Tensor | 输入张量 x
y | torch.Tensor | 目标/标签 y
```

```output-schema
loss | float | 标量损失值（fp16 前向 + fp32 主权重更新）
```

### 知识解析

## Mixed Precision：混合精度训练

### 1. 提出背景

现代 GPU 在 fp16 / bf16 上的吞吐显著高于 fp32：A100 的 fp32 算力为 19.5 TFLOPS，而 Tensor Core 上的 fp16 算力可达 312 TFLOPS，提升约 $\times 16$。同时半精度张量占用 2 字节，激活内存减半。

但直接使用 fp16 训练会面临两个数值问题：

1. fp16 的最小正规数约为 $6.1 \times 10^{-5}$，反向传播中小梯度容易下溢为 0；
2. fp16 的有效尾数只有 10 位，小步长 $\eta \cdot g$ 加到大权重 $\theta$ 上会因舍入而被吞掉。

### 2. 核心思想

该方法由 [Mixed Precision Training](https://arxiv.org/abs/1710.03740) 提出。其核心思想由三件事组成：

1. **fp32 主权重**：优化器持有一份 fp32 的参数 $\theta_\text{master}$，每步将其转成 fp16 副本进入计算图；
2. **fp16 前向 / 反向**：模型在 fp16 上完成计算，吃尽 Tensor Core 红利；
3. **Loss Scaling**：在反向传播前把 loss 乘以放大系数 $S$，让原本会下溢的小梯度落入 fp16 的可表示范围；反传完成后对梯度做 $1/S$ 反缩放，再回写到 fp32 主权重。

### 3. 数学定义

记一步训练为：

$$\theta_\text{fp16} \leftarrow \text{cast}_\text{fp16}(\theta_\text{master})$$
$$y = f(\theta_\text{fp16}, x_\text{fp16}),\quad \mathcal{L} = \ell(y, y^*)$$
$$\tilde{\mathcal{L}} = S \cdot \mathcal{L},\quad \tilde g = \partial \tilde{\mathcal{L}} / \partial \theta_\text{fp16}$$
$$g_\text{fp32} = \text{cast}_\text{fp32}(\tilde g) / S$$
$$\theta_\text{master} \leftarrow \text{OptimizerStep}(\theta_\text{master}, g_\text{fp32})$$

放大系数 $S$ 常取 $2^{10} \sim 2^{15}$；现代实现使用动态 loss scaling，遇到溢出（NaN/Inf）则减小 $S$，连续若干步无溢出则倍增 $S$。

### 4. 关键设计

**(1) fp32 主权重不可省。**

参数更新 $\theta \leftarrow \theta - \eta g$ 中，$\eta g$ 量级常为 $10^{-7}$ 而 $\theta$ 量级为 $10^{0}$。在 fp16 下，$10^{0} + 10^{-7}$ 的加法会因尾数精度被截断为 $10^{0}$，参数停止更新。fp32 主权重提供 23 位尾数，足以承载小步长累加。

**(2) 哪些算子留在 fp32。**

LayerNorm 的统计量、softmax 的指数、loss 的求和等数值敏感算子保留 fp32 计算。PyTorch 的 `torch.cuda.amp.autocast` 内建了一张 op 列表，按需切换精度。

**(3) BF16 与 FP16 的取舍。**

BF16 与 fp32 共享 8 位指数，动态范围相同，不存在下溢问题，因此**不需要 loss scaling**；代价是尾数只有 7 位，精度低于 fp16。在 LLM 预训练中梯度量级跨度大，BF16 是事实标准。FP16 在视觉任务、A100 之前的硬件上仍常用。

### 5. 显存收益

以参数量 $P$ 计：

- 纯 fp32：权重 $4P$ + 梯度 $4P$ + Adam 状态 $8P$ = $16P$
- 混合精度：fp16 权重 $2P$ + fp16 梯度 $2P$ + fp32 主权重 $4P$ + fp32 Adam 状态 $8P$ = $16P$

参数部分的总开销并未下降，**真正的节省在激活**：fp16 激活的存储量是 fp32 的一半。对于 Transformer，激活内存通常远大于参数内存，因此整体显存节省可达 $\times 1.5 \sim \times 2$，配合 Tensor Core 还能获得 $\times 2 \sim \times 3$ 的训练加速。

### 6. 与相关方法对比

| 精度方案 | 计算精度 | 权重存储 | Loss Scaling | 动态范围 |
|---|---|---|---|---|
| FP32 | fp32 | fp32 | 不需要 | 大 |
| FP16 only | fp16 | fp16 | 需要 | 小（易下溢） |
| Mixed FP16 | fp16 / fp32 | fp32 主 + fp16 副 | 需要 | 通过缩放扩展 |
| Mixed BF16 | bf16 / fp32 | fp32 主 + bf16 副 | 不需要 | 与 fp32 相同 |
| FP8 (H100) | fp8 / fp32 | fp32 主 + fp8 副 | 需要逐张量缩放 | 极小 |

### 7. 实现要点

(1) PyTorch 推荐使用 `torch.cuda.amp.autocast` + `GradScaler`，避免手动管理类型转换。

(2) Loss scaling 的反缩放要在 `optimizer.step()` 之前完成，否则梯度裁剪、weight decay 等操作会被放大系数污染。

(3) 优化器状态（Adam 的 $m, v$）必须保留 fp32；BF16 优化器状态会因为尾数精度不足导致训练发散。

(4) 注意 `loss.backward()` 后 fp16 梯度的范围。若动态 scaler 长期处于上限（如 $2^{24}$）说明梯度本身偏小，可能是初始化或学习率问题。

### 8. 主要扩展方向

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740)：奠基工作，定义了 fp32 主权重 + loss scaling 范式。
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)：H100 提供的 E4M3 与 E5M2 两种 fp8 格式，进一步减半内存与带宽。
- [Training and Inference of Large Language Models using 8-bit Floating Point](https://arxiv.org/abs/2309.17224)：FP8 在 LLM 训练中的稳定性研究。

Mixed Precision 是当前所有大规模训练的标配，BF16 已成为 LLM 默认精度。


---

## 37. Multi-Head Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/mha

### 题目描述

从零实现多头注意力。

MHA 将输入投影到多个头，每个头计算缩放点积注意力，然后拼接并投影结果。

**签名:** `MultiHeadAttention(d_model, num_heads)`

**方法:** `forward(Q, K, V) -> Tensor`
- `Q` — 查询张量 (B, S_q, d_model)
- `K` — 键张量 (B, S_k, d_model)
- `V` — 值张量 (B, S_k, d_model)

**返回:** 注意力输出 (B, S_q, d_model)

**约束:**
- 使用 W_q、W_k、W_v、W_o 作为 `nn.Linear(d_model, d_model)`
- `d_k = d_model // num_heads`
- 支持交叉注意力（S_q != S_k）

**示例:**

```python
import torch
B, S, D, H = 2, 6, 32, 4
mha = MultiHeadAttention(d_model=D, num_heads=H)
x = torch.randn(B, S, D)
out = mha.forward(x, x, x)
# result shape: torch.Size([2, 6, 32])
```

**测试样例格式：**

```input-schema
B | int | 批量大小
S | int | 序列长度
d_model | int | 模型维度
num_heads | int | head 数
```

```output-schema
out | torch.Tensor | 多头注意力输出，形状 (B, S, d_model)
```

### 知识解析

## Multi-Head Attention：多头注意力

### 1. 提出背景

单一注意力头只能在一种相似度子空间里做加权检索。对自然语言来说，token 之间的相关性是多层次的：句法上的主谓宾依存、语义上的同指与角色、篇章层面的话题与衔接、字面上的 n-gram 重复——这些模式若被压缩进同一组 $W^Q, W^K, W^V$ 中，必然互相干扰。

多头注意力由 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 提出，把 $d_\text{model}$ 维表示切成 $h$ 份独立的子空间，让每个 head 各自学习一种相关性模式，再把结果拼接回原维度，整体参数量保持不变。

### 2. 数学定义

记 $d_\text{model} = d$，head 数为 $h$，每头维度 $d_k = d / h$。输入 $X \in \mathbb{R}^{B \times S \times d}$ 经四组投影：

$$Q = X W^Q,\quad K = X W^K,\quad V = X W^V,\quad W^{Q,K,V} \in \mathbb{R}^{d \times d}$$

reshape 到 $(B, h, S, d_k)$ 后逐头做缩放点积注意力：

$$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i,\quad i = 1, \dots, h$$

最后拼接并经输出投影：

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O,\quad W^O \in \mathbb{R}^{d \times d}$$

### 3. 关键设计

**(1) 切头而非堆头。**

朴素直觉可能是"用 $h$ 套独立的 $d \times d$ 投影并行跑"，参数量将膨胀到 $4 h d^2$。MHA 在投影时一次性输出 $d$ 维再 reshape 成 $(h, d_k)$，参数量始终为 $4 d^2$。代价是每头维度从 $d$ 缩到 $d/h$，但实证显示 $h = 8 \sim 16$ 区间维度足够。

**(2) 维度顺序 (B, h, S, d_k)。**

把 head 维放在 batch 之后、序列之前，是为了让 `q @ k.transpose(-2, -1)` 触发 batched matmul，单次调用处理 $B \times h$ 个独立的 $S \times S$ 矩阵。若 head 维放在最后则需要额外的 permute，吃掉缓存带宽。

**(3) 输出投影 $W^O$ 不可省。**

不少教程把 $W^O$ 描述为"恢复维度"。它更重要的作用是**跨头混合**：拼接后的向量在不同 head 子空间中各占 $d_k$ 个分量，$W^O$ 允许后续层把这些子空间线性组合。去掉 $W^O$ 等价于强制后续 FFN 在固定的"分块"基底上工作，性能会下降。

**(4) 参数与头数无关。**

总参数量：

$$P_\text{MHA} = 4 d^2$$

无论 $h$ 取多少（前提是 $h \mid d$），$W^Q, W^K, W^V, W^O$ 都各占 $d^2$。这意味着调整头数只在"分辨率与冗余"之间换平衡，不增加参数预算。

### 4. 参数与显存

取 $d = 4096, h = 32, d_k = 128, S = 2048, B = 1$：

$$P_\text{MHA} = 4 \times 4096^2 \approx 6.71 \times 10^7$$

注意力矩阵显存：

$$M_\text{attn} = B \times h \times S^2 \times 4\,\text{B} = 32 \times 2048^2 \times 4\,\text{B} \approx 5.37 \times 10^8\,\text{B} = 512\,\text{MB}$$

这一项随 $S^2$ 增长，是 Flash Attention 主要要消除的开销。

### 5. 与 GQA / MQA / MLA 的关系

| 方案 | $h_q$ | $h_{kv}$ | 单 token KV cache | 典型模型 |
|---|---|---|---|---|
| MHA | $h$ | $h$ | $2 h d_k$ | GPT-3、原版 Transformer |
| MQA | $h$ | $1$ | $2 d_k$ | PaLM |
| GQA | $h$ | $g$ | $2 g d_k$ | LLaMA-2 70B、Mistral |
| MLA | $h$ | 低秩 $r$ | $r$ | DeepSeek-V2/V3 |

MHA 保留最大表达能力但 KV cache 最厚；后续方法都在尝试在保持 query 头数 $h$ 不变的前提下压缩 KV 侧。

### 6. 实现要点

(1) `view(B, S, h, d_k).transpose(1, 2)` 顺序不能颠倒：先 reshape 再 transpose 才能保证内存连续性符合 batched matmul 预期。

(2) 投影矩阵建议合并为单个 `nn.Linear(d, 3d)` 后再 split，配合 fused kernel 减少 launch 开销；但这只适用于自注意力（Q/K/V 同源），交叉注意力 K/V 与 Q 不同源时仍需分开。

(3) `softmax(dim=-1)` 沿 key 维归一化；若误写 `dim=-2` 会让 query 维做归一，结果完全错误且不易在数值上立刻发现。

(4) 输出 reshape 用 `.transpose(1, 2).reshape(B, S, d)`，由于 transpose 后内存不连续，必须先 `.contiguous()` 或直接 `reshape`（PyTorch 在必要时自动复制）。

(5) head 数应满足 $h \mid d$，否则需补零或下取整；常见配置 $d=4096, h=32, d_k=128$，或 $d=2048, h=16, d_k=128$。

### 7. 主要扩展方向

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)：在 query 头数不变的情况下减少 K/V 头数。
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)：MQA 的早期提出，所有 query 共用一对 K/V。
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)：MLA 用低秩潜在向量替代 KV cache。
- [Differential Transformer](https://arxiv.org/abs/2410.05258)：把每个 head 进一步拆成两组注意力相减以抑制噪声。

MHA 是 Transformer 的标志算子，后续 GQA、MQA、MLA、Differential 都建立在它"切头并行"的基本范式之上。


---

## 38. MCTS for Reasoning

- 难度：HARD
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/mcts-search

### 题目描述

实现蒙特卡洛树搜索（MCTS）的单步操作——o1/AlphaProof 风格 LLM 推理的核心算法。

**签名:** `mcts_step(values, visit_counts, parent_visits, c_puct=1.414) -> (int, Tensor, Tensor)`

**参数:**
- `values` — N 个子节点的当前价值估计 (N,)
- `visit_counts` — 每个子节点的访问次数 (N,)
- `parent_visits` — 父节点的总访问次数（int 或标量）
- `c_puct` — 探索常数（默认 1.414）

**返回:** `(selected_idx, updated_values, updated_visits)`

**算法:**
1. **选择** — 计算 UCB1 分数并取 `argmax`：
   `UCB(i) = Q(i) + c_puct * sqrt(log(parent_visits + 1) / (visit_counts[i] + 1))`
2. **模拟** — 为选中节点模拟 [0, 1] 内的随机价值
3. **反向传播** — 用滑动均值更新：
   `Q_new = (Q_old * n + rollout_value) / (n + 1)`，其中 `n` 为旧访问次数
4. 将 `visit_counts[selected_idx]` 加 1

**示例:**

```python
import torch
values = torch.rand(5)
visits = torch.zeros(5, dtype=torch.float32)
idx, new_vals, new_visits = mcts_step(values, visits, parent_visits=10)
```

**测试样例格式：**

```input-schema
values | torch.Tensor | 参数 values
visit_counts | torch.Tensor | 参数 visit_counts
```

```output-schema
idx | int | 选中的子节点索引（PUCT 评分最大）
new_values | torch.Tensor | 反向传播后的累计价值
new_visits | torch.Tensor | 反向传播后的访问次数
@expected | int | 仅显示选中的 idx，作为算法行为的核心验证点
```

### 知识解析

## MCTS：蒙特卡洛树搜索在 LLM 推理中的应用

### 1. 提出背景

LLM 在多步推理任务（数学竞赛、定理证明、代码合成）上单次解码受限于贪心或采样的「一路到底」：一旦中间步骤错误，无法回溯。OpenAI o1、DeepMind AlphaProof 等系统通过把每个推理 token / step 视为搜索树的节点，引入 MCTS 在解码过程中执行回溯、价值估计与策略迭代，从而显著提升 hard reasoning 表现。

MCTS 的形式化基础来自 [Bandit based Monte-Carlo Planning](https://link.springer.com/chapter/10.1007/11871842_29) 中的 UCT 算法；AlphaGo（[Mastering the game of Go with deep neural networks and tree search](https://www.nature.com/articles/nature16961)）将其与神经网络价值函数结合并推广至连续策略空间；当代 LLM 推理工作如 [AlphaMath Almost Zero: Process Supervision without Process](https://arxiv.org/abs/2405.03553) 把它移植到 token 树上。

### 2. 核心思想

把推理过程视为决策过程：状态 $s$ 为当前 prefix，动作 $a$ 为下一步（一个 token 或一段 thought），转移由 LLM 给出。MCTS 在每次决策前进行 $N$ 次模拟，每次模拟包含四阶段：选择（Selection）、扩展（Expansion）、模拟（Simulation）、回传（Backpropagation）。其核心权衡由 UCB / PUCT 公式提供：

$$\text{UCB}(i) = Q(i) + c_\text{puct}\, \sqrt{\frac{\ln(N_p + 1)}{N_i + 1}}$$

$Q(i)$ 编码 exploitation，$\sqrt{\ln N_p / N_i}$ 编码 exploration。$N_i = 0$ 时第二项无穷大，强制先访问未访问节点；$N_i$ 增大后逐步让位给 $Q(i)$。

### 3. 数学定义

每个节点维护三元组 $(Q_i, N_i, P_i)$：累积价值估计 $Q_i$、访问数 $N_i$、先验策略概率 $P_i$（来自 LLM 的 softmax）。AlphaGo 的 PUCT 形式：

$$U(i) = c_\text{puct}\, P_i \cdot \frac{\sqrt{\sum_j N_j}}{1 + N_i}$$

$$a^\star = \arg\max_i\; (Q_i + U_i)$$

回传：从叶子获得奖励 $r$ 后，对路径上每个节点 $i$：

$$N_i \leftarrow N_i + 1,\qquad Q_i \leftarrow \frac{Q_i \cdot (N_i - 1) + r}{N_i}$$

即维护访问加权的滑动均值。

### 4. 算法四阶段

(1) **选择（Selection）**。从根节点出发，按 UCB / PUCT 沿树下降，直到遇到未完全扩展的节点。

(2) **扩展（Expansion）**。在该节点新增一个或多个子节点，由 LLM 提供先验 $P_i$。

(3) **模拟（Simulation / Rollout）**。从新节点开始用 fast policy（轻量模型或采样）走完一条 trajectory，得到终局奖励 $r$。LLM 推理场景下常用「答案是否正确」作为奖励。

(4) **回传（Backpropagation）**。沿路径回到根，更新每个节点的 $Q$ 与 $N$。

执行 $N$ 次模拟后，根节点的访问分布 $\pi(a) = N_a / \sum_b N_b$ 即为搜索得到的策略。

### 5. 关键设计

(1) **PUCT 中的先验**。先验 $P_i$ 让搜索从随机扩展转为偏向 LLM 高概率方向。该策略来自 [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815)。

(2) **价值网络辅助**。Rollout 在 LLM 上代价很高，常以 value model 评估中间节点的成功概率作为近似奖励。AlphaProof 与 AlphaMath 用这一近似把搜索开销控制在可接受范围。

(3) **过程监督**。[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) 训练 process reward model 给每一步打分，使 MCTS 在每一步即得到信号，无需走到终局。

(4) **温度退火**。训练阶段为鼓励探索使用 $\tau > 0$ 从访问分布采样；推理阶段令 $\tau \to 0$ 退化为 $\arg\max N_a$。

### 6. 单步实现细节

单步 `mcts_step` 的最小实现遵循 selection → simulation → backprop：

(1) 计算每个子节点的 UCB（PUCT 简化为 UCB 时设 $P_i = 1$），取 $\arg\max$ 得到 idx。

(2) Rollout 模拟：在最小实现中用 $r \sim \text{Uniform}(0,1)$ 替代真实 LLM rollout。

(3) 更新 visit 与滑动均值：

$$N_i \leftarrow N_i + 1,\quad Q_i \leftarrow \frac{n \cdot Q_i + r}{n + 1}$$

其中 $n$ 为旧访问数。代码上必须先用旧 $n = N_i$ 计算 $Q$ 再增 $N_i$，否则均值偏移一个量级。

### 7. 与其它推理增强的对比

| 方法 | 计算开销 | 是否回溯 | 是否需价值/奖励信号 |
|---|---|---|---|
| Greedy | $O(T)$ | 否 | 否 |
| Beam Search | $O(kT)$ | 否 | 否 |
| Self-Consistency | $O(NT)$ | 否 | 答案投票 |
| Tree-of-Thoughts | $O(bdT)$ | 是 | 启发式 |
| MCTS | $O(NT \cdot \text{sim})$ | 是 | 价值/奖励 |
| Best-of-N | $O(NT)$ | 否 | 奖励 |

Tree-of-Thoughts 见 [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601)。

### 8. 实现要点

(1) `parent_visits` 用作 $\ln$ 内的常数项时必须 `max(parent_visits, 1)`，否则根节点首次访问 $\ln 0$ 无定义。

(2) PUCT 中分母用 `1 + N_i` 而非 `N_i`，防止未访问节点除零，同时让 $N_i = 0$ 的子节点 $U_i$ 取最大值，被首选扩展。

(3) 滑动均值更新顺序：先用旧 $N_i$ 计算分母 $n + 1$ 中的 $n$，再把 $N_i$ 自增。Off-by-one 是 MCTS 实现最常见的错误。

(4) Backprop 沿路径回更新所有祖先节点，而非仅当前节点；只更新单步是单步 unit test 的合法行为，但在完整搜索中会导致父节点 $Q$ 不收敛。

(5) `c_puct` 通常取 $\sqrt 2 \approx 1.414$；具体任务最佳值需通过验证集网格搜索。

(6) Rollout 阶段在 LLM 场景下成本高，应缓存中间 KV 与子树访问统计，避免重复前向。

### 9. 主要扩展方向

- [Mastering the game of Go with deep neural networks and tree search](https://www.nature.com/articles/nature16961) 把策略网络与价值网络与 MCTS 结合，奠定 AlphaGo 框架。
- [AlphaMath Almost Zero: Process Supervision without Process](https://arxiv.org/abs/2405.03553) 把 MCTS 用于数学推理，自动生成 step-level 监督。
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) 提出 process reward model，为 MCTS 提供稠密信号。
- [Reasoning with Reinforced Functional Token Tuning](https://arxiv.org/abs/2306.14552) 将搜索与 token 微调结合，提升复杂推理任务的成功率。
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) 在 LLM 推理上引入显式树搜索框架。

MCTS 是 o1 类推理系统的核心算法之一；理解其四阶段循环、PUCT 平衡机制与回传更新规则，是搭建可扩展 LLM 推理框架的前提。

---

## 39. Max Pooling 2D

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/max-pool2d

### 题目描述

从零实现二维最大池化。

最大池化在特征图的空间维度上滑动窗口，取每个窗口内的最大值。

**签名:** `max_pool2d(x, kernel_size, stride=None) -> Tensor`

**参数:**
- `x` — 输入张量，形状为 (B, C, H, W)
- `kernel_size` — 池化窗口大小（正方形）
- `stride` — 窗口步长；若为 `None` 则默认等于 `kernel_size`

**返回:** 形状为 (B, C, H_out, W_out) 的张量，其中
- `H_out = (H - kernel_size) // stride + 1`
- `W_out = (W - kernel_size) // stride + 1`

**约束:**
- 结果必须与 `torch.nn.functional.max_pool2d` 在数值上一致
- 不得调用任何 `F.*` 或 `nn.functional.*` 函数

**示例:**

```python
import torch
x = torch.randn(2, 3, 8, 8)
out = max_pool2d(x, kernel_size=2, stride=2)
# result shape: torch.Size([2, 3, 4, 4])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | 池化输出，形状 (B, C, H_out, W_out)
```

### 知识解析

## Max Pooling 2D：二维最大池化

### 1. 提出背景

卷积神经网络中存在两个对抗目标：保留尽可能多的空间信息以学习细节，与压缩特征图分辨率以扩大有效感受野并降低后续层的计算量。最大池化作为一种**无参数下采样算子**，由 [Backpropagation Applied to Handwritten Zip Code Recognition](https://www.cs.toronto.edu/~hinton/absps/lecun-89e.pdf) 与 [Gradient-Based Learning Applied to Document Recognition](https://ieeexplore.ieee.org/document/726791) 等早期 CNN 工作引入，在每个局部窗口内仅保留最大响应，从而：

- 提供局部平移不变性；
- 降低空间分辨率，节省后续层算力；
- 强化最显著的激活，抑制噪声响应。

### 2. 数学定义

输入张量 $X \in \mathbb{R}^{B \times C \times H \times W}$，窗口大小 $k$，步长 $s$。输出张量 $Y$ 的尺寸：

$$H_\text{out} = \left\lfloor \frac{H - k}{s} \right\rfloor + 1,\qquad W_\text{out} = \left\lfloor \frac{W - k}{s} \right\rfloor + 1$$

元素级定义：

$$Y[b, c, h, w] = \max_{0 \leq i < k,\, 0 \leq j < k} X[b, c, h \cdot s + i, w \cdot s + j]$$

通道维不参与池化运算，输出通道数与输入相同。

### 3. 反向传播

最大池化的梯度只回传到每个窗口内取得最大值的位置：

$$\frac{\partial \mathcal{L}}{\partial X[b, c, h \cdot s + i^\star, w \cdot s + j^\star]} = \frac{\partial \mathcal{L}}{\partial Y[b, c, h, w]}$$

其中 $(i^\star, j^\star)$ 为窗口内 argmax 位置；其它位置梯度为零。若多个位置并列最大，梯度可均分或仅归给首个位置（实现依赖）。该「稀疏梯度」是池化与卷积反向传播的核心差异。

### 4. 关键设计

**(1) stride 与 kernel 的关系。**

常见配置 $k = s = 2$，对应不重叠窗口，分辨率精确减半；$k = 3, s = 2$ 为重叠池化，由 [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)（AlexNet）提出，相邻窗口共享一行/列像素，提供少量额外平滑。

**(2) 与步长大于 1 的卷积的对比。**

ResNet 在某些下采样位置以 stride = 2 的卷积替代池化，引入可学习参数；Vision Transformer 完全弃用池化，改为非重叠 patch 划分。最大池化适合早期低参数预算阶段，可学习卷积适合追求表达力的深层网络。

**(3) 无 padding 的边界处理。**

题面约定不使用 padding，因此输出尺寸为 $\lfloor (H - k)/s \rfloor + 1$。若启用 padding，需先以 $-\infty$（不是 0）填充边缘，否则池化结果被 0 影响。

### 5. 从零实现思路

要求不调用 `F.max_pool2d`，可采用两条路径：

**(a) unfold 路径。** 调用 `x.unfold(2, k, s).unfold(3, k, s)`，把张量重排为 $(B, C, H_\text{out}, W_\text{out}, k, k)$；随后沿最后两维同时取最大值：`out = patches.amax(dim=(-1, -2))`。

**(b) 显式循环路径。** 双重循环遍历 $(i, j) \in [0, k)^2$，对每个偏移切片 `x[:, :, i::s, j::s]` 与当前最大值取 `torch.maximum`。该写法仅 $k^2$ 次迭代，可矢量化执行。

两种实现与 `F.max_pool2d` 在数值上完全等价。

### 6. 与其他池化算子的对比

| 算子 | 输出 | 是否可微 | 参数 | 典型用途 |
|---|---|---|---|---|
| Max Pooling | 窗口最大值 | 稀疏梯度 | 0 | 早期 CNN 下采样 |
| Average Pooling | 窗口均值 | 全梯度 | 0 | 全局平均池化、分类头 |
| Global Average Pooling | 整图均值 | 全梯度 | 0 | 替代全连接分类 |
| Stochastic Pooling | 概率采样 | 有偏估计 | 0 | 正则化 |
| Strided Conv | 学习下采样 | 全梯度 | $C^2 k^2$ | 现代 CNN |

### 7. 实现要点

(1) 默认 `stride = None` 时取 `stride = kernel_size`，与 PyTorch 行为一致；显式传入 stride 后两者解耦。

(2) 浮点 `-inf` 用 `float('-inf')` 或 `torch.finfo(x.dtype).min` 初始化最大值缓存，确保任何正常输入均能覆盖初始值。

(3) 池化只在空间维度操作，batch 与 channel 维需保持不变，避免误用 `dim=0` 或 `dim=1`。

(4) 大 kernel（$k \geq 7$）下 unfold 会构造 $k^2$ 倍冗余张量，显存开销显著，应改用循环或调用 cuDNN 原生 kernel。

(5) 输出形状必须以 `floor` 计算，与 PyTorch 默认行为一致；若启用 `ceil_mode = True` 则改用 `ceil`，并以 $-\infty$ 填充越界位置。

### 8. 主要扩展方向

- [Striving for Simplicity: The All Convolutional Net](https://arxiv.org/abs/1412.6806)：完全用 stride = 2 卷积替代池化，简化网络结构。
- [Network In Network](https://arxiv.org/abs/1312.4400)：在分类头使用 Global Average Pooling 替代全连接。
- [Mixed Pooling: Combining Max and Average](https://link.springer.com/chapter/10.1007/978-3-319-09333-8_18)：将最大池化与平均池化按学习权重混合。
- [SoftPool: Refining activation downsampling with SoftPool](https://arxiv.org/abs/2101.00440)：以加权 softmax 替代硬最大值，保留全部梯度。

---

## 40. Mamba SSM Step

- 难度：HARD
- 分类：模型架构
- 链接：https://llmforge.cn/problems/mamba-ssm

### 题目描述

实现 Mamba 选择性状态空间模型（SSM）的单步递推。

Mamba 的核心创新在于 B、C 和 delta 是**输入相关的**（选择性的），不同于经典 SSM 中的固定参数。这使模型能够选择性地记忆或遗忘信息。

**签名:** `mamba_ssm_step(x, h, A, B, C, delta) -> (y, h_new)`

**参数:**
- `x` — 当前步输入，形状 (B, D)
- `h` — 隐藏状态，形状 (B, D, N)
- `A` — 状态转移矩阵，形状 (D, N)（上游使用 `A = -exp(A_log)`）
- `B` — 输入投影（选择性），形状 (B, D, N)
- `C` — 输出投影（选择性），形状 (B, D, N)
- `delta` — 离散化步长（选择性，经过 softplus），形状 (B, D)

**离散化（零阶保持）:**
- `dA = exp(delta.unsqueeze(-1) * A)` — 形状 (B, D, N)
- `dB = delta.unsqueeze(-1) * B` — 形状 (B, D, N)

**递推:**
- `h_new = dA * h + dB * x.unsqueeze(-1)`
- `y = (h_new * C).sum(dim=-1)` — 形状 (B, D)

**返回:** 元组 `(y, h_new)`

**示例:**

```python
import torch
B_sz, D, N = 2, 8, 4
x = torch.randn(B_sz, D)
h = torch.randn(B_sz, D, N)
A = torch.randn(D, N)
B = torch.randn(B_sz, D, N)
C = torch.randn(B_sz, D, N)
delta = torch.rand(B_sz, D) + 0.1
y, h_new = mamba_ssm_step(x, h, A, B, C, delta)
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 当前步输入，形状 (B, D)
h | torch.Tensor | 隐藏状态，形状 (B, D, N)
A | torch.Tensor | 状态转移矩阵，形状 (D, N)
B | torch.Tensor | 输入投影矩阵，形状 (B, D, N)
C | torch.Tensor | 输出投影矩阵，形状 (B, D, N)
delta | torch.Tensor | 离散化步长，形状 (B, D)
```

```output-schema
y | torch.Tensor | 当前步输出，形状 (B, D)
h_new | torch.Tensor | 更新后的隐藏状态，形状 (B, D, N)
```

### 知识解析

## Mamba SSM：选择性状态空间的离散化与单步递推

### 1. 提出背景

Transformer 的自注意力对序列长度 $S$ 具有 $O(S^2)$ 的复杂度。当 $S = 10^5$、batch $B = 1$、$d = 4096$ 时，注意力矩阵需要 $S^2 = 10^{10}$ 次乘加并占用 $40\,\text{GB}$ 的中间显存，单卡难以承载长上下文训练。

经典状态空间模型（SSM）将序列建模为线性时不变（LTI）系统：

$$h_t = \bar{A} h_{t-1} + \bar{B} x_t,\qquad y_t = \bar{C} h_t$$

复杂度为 $O(S \cdot d \cdot N)$，关于 $S$ 线性。但 LTI 性质使所有 token 共享同一组 $(\bar A, \bar B, \bar C)$，缺乏对上下文的选择能力，在语言任务上明显落后于 Transformer。

[Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) 提出选择性 SSM（S6），让 $B, C, \Delta$ 随输入 $x_t$ 变化，从而获得选择性记忆与遗忘能力。

### 2. 核心思想

Mamba 让离散化步长 $\Delta_t$ 与投影矩阵 $B_t, C_t$ 都是输入相关的：

$$\Delta_t = \text{softplus}(W_\Delta x_t),\quad B_t = W_B x_t,\quad C_t = W_C x_t$$

这样状态转移矩阵 $\bar A_t = \exp(\Delta_t A)$ 也随时间变化，模型可在不同 token 上选择性地保留或遗忘历史。该思想等价于把 RNN 的门控机制赋予 SSM 的参数化形式，同时保留了 SSM 在长序列上的并行扫描能力。

### 3. 数学定义

连续 SSM 写作 $h'(t) = A h(t) + B x(t),\, y(t) = C h(t)$，其中 $A \in \mathbb{R}^{N \times N}$ 为状态矩阵。零阶保持（ZOH）离散化给出：

$$\bar A = \exp(\Delta A),\quad \bar B = (\Delta A)^{-1}(\exp(\Delta A) - I) \cdot \Delta B$$

Mamba 采用对角化 $A$（每个通道独立）并近似 $\bar B \approx \Delta B$：

$$\bar A_{d,n} = \exp(\Delta_{d} \cdot A_{d,n}),\quad \bar B_{d,n} = \Delta_{d} \cdot B_{d,n}$$

维度记号：$x \in \mathbb{R}^{B \times D}$，$h \in \mathbb{R}^{B \times D \times N}$，$A \in \mathbb{R}^{D \times N}$，$B, C \in \mathbb{R}^{B \times D \times N}$，$\Delta \in \mathbb{R}^{B \times D}$。单步递推：

$$h_\text{new} = \bar A \odot h + \bar B \odot x_\text{exp}$$

$$y = \sum_{n=1}^{N} C_{:, :, n} \odot h_{\text{new}, :, :, n}$$

其中 $\odot$ 表示逐元素乘法，$x_\text{exp}$ 是 $x$ 在 $N$ 维度上的广播。

### 4. 关键设计

**(1) $A$ 参数化为 $A = -\exp(A_\text{log})$。** 该形式保证 $A$ 始终为负值，从而 $\exp(\Delta A)$ 落入 $(0, 1)$，对应稳定的指数衰减。若不施加该约束，训练初期可能出现 $|\bar A| > 1$ 的发散状态。

**(2) $\Delta$ 的 softplus 参数化。** $\Delta_t = \text{softplus}(W_\Delta x_t) = \log(1 + \exp(W_\Delta x_t)) > 0$，确保步长始终为正。当 $\Delta_t$ 较小时 $\bar A \approx I$，$h$ 几乎不变，等价于忽略当前 token；当 $\Delta_t$ 较大时 $\bar A \to 0$，$h$ 被重置，等价于强写入新信息。

**(3) $B, C$ 的选择性。** 在 LTI SSM 中 $B, C$ 是固定矩阵，模型对每个时刻施加相同的输入投影与输出读取。Mamba 让二者随 $x_t$ 变化，相当于对每个 token 学习个性化的「记忆通道分配」，使模型可以选择把哪些信息写入哪些维度。

**(4) 对角 $A$ 与硬件友好。** $A$ 取对角形式后状态更新解耦为 $D \cdot N$ 个独立的标量递推，便于在 GPU 的 SRAM 中以 parallel scan 算法实现并行；同时显存中只需保留 $h \in \mathbb{R}^{B \times D \times N}$，不需要写回 $\bar A_t$ 序列。

### 5. 复杂度与显存

推理单步：状态形状 $(B, D, N)$，每次更新需 $O(B D N)$ 乘加。整个序列 $S$ 步合计 $O(B S D N)$，关于 $S$ 线性。对比注意力 $O(B S^2 D)$，当 $S \gg N$ 时 Mamba 显著占优。

以 $D = 4096$、$N = 16$、$S = 10^5$、$B = 1$ 为例：

- Mamba：$1 \cdot 10^5 \cdot 4096 \cdot 16 = 6.55 \times 10^9$ 乘加
- 注意力：$1 \cdot (10^5)^2 \cdot 4096 = 4.10 \times 10^{13}$ 乘加

相差约 4 个数量级。显存方面，Mamba 推理只需保存 $h$，常数大小 $B \cdot D \cdot N \cdot 4\,\text{B} \approx 256\,\text{KB}$，而 Transformer 的 KV cache 随 $S$ 线性增长。

### 6. 与相关方法对比

| 模型 | 复杂度（$S$ 维） | 状态规模 | 选择性 |
|---|---|---|---|
| Transformer | $O(S^2)$ | KV cache $O(S)$ | 通过 attention |
| RNN / LSTM | $O(S)$ | $O(1)$ | 通过门控 |
| S4 (LTI SSM) | $O(S \log S)$ | $O(1)$ | 无 |
| Mamba (S6) | $O(S)$ | $O(1)$ | 输入相关 $B, C, \Delta$ |

### 7. 实现要点

(1) `A_log` 通常初始化为 $\log(1), \log(2), \ldots, \log(N)$ 形式的 HiPPO 类衰减谱，保证不同通道关注不同时间尺度。

(2) $\Delta$ 的偏置项常初始化在 $[0.001, 0.1]$ 范围内，使初始 $\bar A$ 接近 $I$，模型从近似恒等映射开始训练。

(3) 单步推理实现需注意 $A$ 形状为 $(D, N)$，$\Delta$ 形状为 $(B, D)$，需要 `unsqueeze(-1)` 把 $\Delta$ 广播到 $N$ 维。

(4) 训练阶段使用 parallel scan 算法在序列维并行计算，单步实现仅用于自回归生成与单元测试。

(5) 与 Transformer 不同，Mamba 不需要位置编码：位置信息天然由递推顺序编码到 $h$ 中。

### 8. 主要扩展方向

- [Mamba-2: Transformers are SSMs](https://arxiv.org/abs/2405.21060)：用 structured state space duality 框架统一 Mamba 与线性注意力，并把 $A$ 进一步简化为标量。
- [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)：交替堆叠 Transformer 块与 Mamba 块，兼顾全局建模与长上下文效率。
- [Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model](https://arxiv.org/abs/2401.09417)：将 Mamba 扩展到双向 SSM，应用于视觉任务。
- [Hungry Hungry Hippos: Towards Language Modeling with State Space Models](https://arxiv.org/abs/2212.14052)：Mamba 之前的关键工作，证明 SSM 在小规模语言建模上可与 Transformer 竞争。


---

## 41. LoRA (Low-Rank Adaptation)

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/lora

### 题目描述

实现线性层的 LoRA（低秩适配）。

LoRA 冻结基础权重并添加可训练的低秩矩阵 A 和 B，以极少的参数实现高效微调。

**签名:** `LoRALinear(in_features, out_features, rank, alpha=1.0)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (*, in_features)

**返回:** `linear(x) + (x @ A^T @ B^T) * (alpha/rank)`

**约束:**
- 基础 `nn.Linear` 权重必须冻结（requires_grad=False）
- `lora_A`：(rank, in_features)，`lora_B`：(out_features, rank) 初始化为零
- 只有 LoRA 参数应接收梯度

**示例:**

```python
import torch, torch.nn as nn
layer = LoRALinear(in_features=16, out_features=8, rank=4)
x = torch.randn(2, 16)
out = layer(x)  # 形状 (2, 8)
```

**测试样例格式：**

```input-schema
in_features | int | 输入维度
out_features | int | 输出维度
rank | int | LoRA 低秩值 r
x | torch.Tensor | 输入张量，形状 (*, in_features)
```

```output-schema
out | torch.Tensor | LoRA 前向输出，形状 (*, out_features)；初始化时 lora_B=0 → out = linear(x)
```

### 知识解析

## LoRA：低秩适配（Low-Rank Adaptation）

### 1. 提出背景

Adam 类优化器下，参数量为 $P$ 的模型仅优化器状态便需要 $12P$ 字节（权重、一阶矩、二阶矩各 4 字节）：

$$M_\text{opt} = 3 P \cdot 4\,\text{B} = 12 P\,\text{B}$$

$P = 7 \times 10^{10}$ 时 $M_\text{opt} \approx 840\,\text{GB}$，再计入梯度与激活，单卡显存已不足以承载训练；同时多任务部署要求为每个下游任务维护一份完整的模型副本，存储开销随任务数线性增长。

LoRA 的目标：

$$\text{可训练参数比例} \le 1\%,\quad \text{下游性能} \approx \text{全量微调}$$

### 2. 核心假设

该方法由 [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) 提出，其核心假设为：预训练权重 $W_0$ 适配下游任务所需的更新量 $\Delta W$ 具有较低的**内在秩**。

记 $\Delta W \in \mathbb{R}^{d \times d}$，尽管其名义自由度为 $d^2$，承载有效信息的子空间维度 $r^\star$ 满足 $r^\star \ll d$，即存在 $U \in \mathbb{R}^{d \times r^\star}$、$V \in \mathbb{R}^{r^\star \times d}$ 使得 $\Delta W \approx UV$。在此前提下使用 $2 d r^\star$ 个参数已足以表达 $\Delta W$，无需以 $d^2$ 个参数进行拟合。

### 3. 数学定义

冻结预训练权重 $W_0 \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$，引入两个可学习矩阵：

$$A \in \mathbb{R}^{r \times d_\text{in}},\qquad B \in \mathbb{R}^{d_\text{out} \times r},\qquad r \ll \min(d_\text{in}, d_\text{out})$$

定义实际生效的权重为：

$$W = W_0 + \Delta W,\qquad \Delta W = \frac{\alpha}{r}\, B A$$

其中 $r \in \{4,8,16,32\}$ 为预设秩，$\alpha$ 为缩放系数，常取 $\alpha = 2r$。前向传播为：

$$y = W x = W_0 x + \frac{\alpha}{r}\, B(A x)$$

计算顺序至关重要：$Ax \in \mathbb{R}^r$ 先把输入压到低秩空间，再由 $B$ 升回输出维度。整条 LoRA 旁路的浮点运算数为 $O(r(d_\text{in} + d_\text{out}))$，远小于直接显式构造 $\Delta W$ 后再相乘的 $O(d_\text{in} d_\text{out})$。

### 4. 三个关键设计

**(1) $B \leftarrow 0$ 初始化。**

若 $A$、$B$ 同时随机初始化，则 $\Delta W = BA \ne 0$，相当于把预训练模型从最优点 $W_0$ 推开一个随机扰动。LoRA 取 $B = 0$ 强制 $\Delta W = 0$，使得训练第 0 步满足：

$$y_0 = W_0 x$$

即模型行为与原预训练模型严格一致；后续训练从该点出发逐步偏离，动力学稳定。

**(2) $A$ 必须以非零方差初始化（Kaiming）。**

考虑损失 $\mathcal{L}$ 对 $B$ 的梯度：

$$\frac{\partial \mathcal{L}}{\partial B} \;\propto\; \frac{\partial \mathcal{L}}{\partial y}\, (A x)^\top$$

若 $A = 0$，则 $A x = 0$，$B$ 的梯度恒为零，低秩分支无法获得任何更新。因此 $A$ 必须采用具有合理方差的初始化方案（标准 Kaiming 取方差 $\sigma^2 = 2/d_\text{in}$）。

**(3) $\alpha / r$ 缩放因子。**

调整 $r$ 会改变 $BA$ 的整体数值规模，进而影响有效学习率。引入 $\alpha/r$ 后，只要保持 $\alpha$ 不变，更新幅度的等效尺度便与 $r$ 解耦，超参数可以跨实验配置迁移。

### 5. 参数与显存收益

以一个 $2048 \times 2048$ 的注意力投影矩阵为例（$d_\text{in} = d_\text{out} = d = 2048$）：

$$P_\text{full} = d^2 = 4.19 \times 10^6$$

$$P_\text{lora}(r) = r(d_\text{in} + d_\text{out}) = 2 d r$$

取 $r = 8$，$P_\text{lora} = 3.28 \times 10^4$，压缩比：

$$\frac{P_\text{full}}{P_\text{lora}} = \frac{d}{2r} = 128$$

按 Adam 每参数 12 B 计：

$$M_\text{opt}^\text{full} = 12 \cdot 4.19 \times 10^6 \approx 50.3\,\text{MB},\quad M_\text{opt}^\text{lora} \approx 0.39\,\text{MB}$$

在 70B 规模模型的全部 $W_q,W_k,W_v,W_o$ 上启用 $r = 8$ 的 LoRA 后，可训练参数比例降至 $10^{-3}$ 量级，单张 80 GB 显存的硬件即可承载训练。前馈网络（FFN）参数占比较大，表示空间也更为丰富，通常保留全量训练或采用独立的低秩方案。

### 6. 推理时的权重合并

部署时无需保留 $A,B$ 两个矩阵。直接计算：

$$W' = W_0 + \frac{\alpha}{r}\, B A$$

并将合并后的 $W'$ 视为普通线性层权重进行推理。此时模型结构与原预训练模型完全一致：

$$\text{Inference latency}(W') = \text{Inference latency}(W_0)$$

这一性质是 LoRA 相对 Adapter、Prefix Tuning 等其它 PEFT 方法的核心优势，后者在推理时永远需要走额外的旁路结构。

### 7. 与其他参数高效微调方法的对比

| 方法 | 训练参数比例 | 推理额外开销 | 可合并入 $W_0$ |
|---|---|---|---|
| 全量微调 | 100 % | 0 | — |
| Adapter | ≈ 3 % | 一次额外前向 | 否 |
| Prefix Tuning | ≈ 0.1 % | KV 缓存延长 | 否 |
| LoRA | ≈ 0.5 % | 0（合并后） | 是 |
| QLoRA | ≈ 0.5 % | 0（合并后） | 是（基座为 4-bit） |

### 8. 实现层面的注意事项

(1) 显式冻结基础线性层，置 `linear.weight.requires_grad = False` 与 `linear.bias.requires_grad = False`；否则优化器仍会对 $W_0$ 施加更新，违背设计假设。

(2) 若引入 Dropout 正则化，应作用在矩阵 $A$ 之前，即仅扰动输入端进入低秩通道的部分；主路径 $W_0 x$ 不应受影响。

(3) 每层各自拥有独立的 $A,B$ 张量；而 $r,\alpha$ 通常在全模型范围内取相同值，便于统一管理与 checkpoint 加载。

(4) 保存权重时只序列化各层的 $A,B$，体量通常在几 MB；同一基座模型可以同时挂载多份不同任务的 LoRA 权重，按需切换。

### 9. 主要扩展方向

- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)：基座以 4-bit NF4 量化保存，LoRA 参数以 16 位精度训练，使 65B 规模模型可在单张 48 GB 显卡上完成微调。
- [LoRA-FA: Memory-efficient Low-rank Adaptation for Large Language Models Fine-tuning](https://arxiv.org/abs/2308.03303)：固定 $A$、仅训练 $B$，可训练参数进一步减半。
- [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512)：基于奇异值剪枝动态调整各层的秩 $r$，将总参数预算向更重要的层倾斜。
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)：将权重分解为方向分量与模长分量：

  $$W = m \cdot \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|}$$

  对二者分别建模，使训练效果更接近全量微调。

LoRA 及其衍生方法已成为大模型参数高效微调（PEFT）领域的主流方案。

---

## 42. 线性学习率预热

- 难度：EASY
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/linear-warmup

### 题目描述

实现线性学习率预热调度。

在训练初期，学习率从 0 线性增长到目标学习率。

**签名:** `linear_warmup(step, warmup_steps, base_lr) -> float`

**参数:**
- `step` — 当前训练步数
- `warmup_steps` — 预热总步数
- `base_lr` — 目标学习率

**返回:** 当前步的学习率

**约束:**
- step < warmup_steps: lr = base_lr * step / warmup_steps
- step >= warmup_steps: lr = base_lr

**示例:**

```python
# step=50, warmup_steps=100, base_lr=0.001
lr = linear_warmup(50, 100, 0.001)
# lr = 0.0005

lr = linear_warmup(100, 100, 0.001)
# lr = 0.001
```

**测试样例格式：**

```input-schema
step | int | 当前步
warmup_steps | int | warmup 步数
base_lr | float | 基础学习率
```

```output-schema
lr | float | 当前步学习率；step ≤ warmup_steps 线性增长，之后保持 base_lr
```

### 知识解析

## Linear Warmup：线性学习率预热

### 1. 提出背景

Adam 等自适应优化器的更新方向 $\hat m / (\sqrt{\hat v} + \varepsilon)$ 在训练初期受偏差校正项 $1 / (1 - \beta^t)$ 主导，二阶矩 $\hat v$ 由少量样本估计，方差极大。此时若以峰值学习率 $\eta_\text{max}$ 更新：

1. 沿不可靠方向迈大步，参数被推离合理初始化区域；
2. LayerNorm / Softmax 等非线性算子在异常输入下放大数值；
3. 损失曲线出现尖峰甚至 NaN。

线性 warmup 给训练「热身」：从 0 开始线性抬升学习率，让 Adam 在前若干步以小步长积累统计量，待二阶矩稳定后再进入正式衰减阶段。

### 2. 核心思想

Linear Warmup 没有标志性单篇论文，但在大批量训练中被系统化研究，可参阅 [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) 提出的 gradual warmup。

核心思想：把训练初期视为一段「scaling rule 不成立」的特殊区间，用 $T_w$ 步把 lr 从 0 线性插值到目标值 $\eta_\text{base}$，再进入正常调度。

大批量训练中，若直接采用 $\eta_\text{base} = k \eta_\text{small}$（$k$ 倍 batch 对应 $k$ 倍 lr），第一步就会发散；warmup 提供一段缓冲让模型适应大步长。

### 3. 数学定义

给定当前步 $t \in \mathbb{N}$、warmup 步数 $T_w$、目标学习率 $\eta_\text{base}$，调度函数：

$$\eta_t = \begin{cases} \eta_\text{base} \cdot \dfrac{t}{T_w} & t < T_w \\[6pt] \eta_\text{base} & t \ge T_w \end{cases}$$

边界值：
- $t = 0$：$\eta_0 = 0$，第一步参数实际不更新（或更新量极小）；
- $t = T_w$：$\eta_{T_w} = \eta_\text{base}$，进入平稳阶段；
- $t \gg T_w$：维持 $\eta_\text{base}$。

该曲线是分段线性函数，在 $t = T_w$ 处不可导但连续，配合后续余弦衰减可获得 $C^1$ 平滑曲线。

### 4. 关键设计

**(1) Warmup 步数的选择。**

- LLM 预训练：$T_w \approx 0.5\% \sim 2\%$ 的总步数，绝对值 $1000 \sim 5000$ 步；
- 大批量视觉训练：$T_w$ 取 5 个 epoch；
- 小模型 / 小 batch：可以省略 warmup。

经验上 $T_w \ge 1 / (1 - \beta_2) \approx 1000$ 步即可让 Adam 的二阶矩稳定。

**(2) 起点 lr 为 0 还是非零。**

严格线性从 0 起步可能让第一步完全无更新；有些实现从 $\eta_\text{base} / T_w$ 起步（仍线性），效果差异微小。

**(3) Warmup 不只是「为了让初期 lr 小」。**

常被误解为简单的小步长策略。若仅希望初期慢，固定低 lr 即可；warmup 的额外价值在于让 $\hat v$ 累积、参数适应当前损失曲面、随后才能承受更大的步长。

**(4) 与正则化的交互。**

Weight decay、dropout 在 warmup 阶段同样生效；某些工作（如 ViT 训练）建议 warmup 同时 disable weight decay 直到 lr 达到目标值。

### 5. 数值示例

取 $\eta_\text{base} = 10^{-3}$、$T_w = 100$：

| 步 | lr |
|---|---|
| 0 | 0 |
| 25 | $2.5 \times 10^{-4}$ |
| 50 | $5.0 \times 10^{-4}$ |
| 75 | $7.5 \times 10^{-4}$ |
| 100 | $10^{-3}$ |
| 200 | $10^{-3}$ |

### 6. 与相关方法对比

| 调度 | 表达式 | 起点平滑 | 与后续衰减衔接 |
|---|---|---|---|
| 常数 | $\eta_\text{base}$ | 否 | 直接 |
| Linear Warmup | $\eta_\text{base} t / T_w$ | 否（起点 0） | 不连续二阶导 |
| Cosine Warmup | $\eta_\text{base}(1 - \cos(\pi t / T_w))/2$ | 是 | $C^1$ |
| 1Cycle | 三角形上升后下降 | 否 | 单调 |

### 7. 实现要点

(1) `warmup_steps = 0` 时应直接返回 `base_lr`，并避免除零。

(2) Linear warmup 函数应是纯函数，无副作用，便于与各种 scheduler 组合（`LambdaLR(optimizer, lambda step: linear_warmup(step, Tw, 1.0))` 返回相对倍率）。

(3) 与 gradient accumulation 联用时，「step」应解读为优化器步数；按微批次计数会让 warmup 阶段被错误地压缩 $N$ 倍。

(4) Warmup 阶段配合 loss scaling 时，初期梯度量级可能极小，应让动态 scaler 给足上调空间，避免长期下溢。

### 8. 主要扩展方向

- [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677)：系统验证大批量训练下 gradual warmup 的必要性。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：分析 post-norm vs. pre-norm Transformer 对 warmup 的依赖差异。
- [On the adequacy of untuned warmup for adaptive optimization](https://arxiv.org/abs/1910.04209)：从理论角度证明 Adam 类优化器需要 warmup 来稳定二阶矩估计。
- [RAdam: On the Variance of the Adaptive Learning Rate and Beyond](https://arxiv.org/abs/1908.03265)：提出根据二阶矩方差自适应控制 warmup，无需手动设置 $T_w$。

Linear Warmup 是几乎所有 Transformer 训练的默认开关，与余弦衰减组合形成最常见的两段式调度。


---

## 43. Linear Regression

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/linear-regression

### 题目描述

用三种方式实现线性回归：闭式解、梯度下降和 nn.Linear。

本题涵盖拟合线性模型的基本方法，从正规方程到基于 autograd 的训练。

**签名:** `LinearRegression()`（类）

**方法:**
- `closed_form(X, y) -> (w, b)` — 通过正规方程求解
- `gradient_descent(X, y, lr, steps) -> (w, b)` — 手动梯度更新
- `nn_linear(X, y, lr, steps) -> (w, b)` — PyTorch autograd 训练循环

**约束:**
- 三种方法应收敛到相近的权重
- 闭式解不应使用 autograd
- X 为 (N, D)，y 为 (N,)，返回 w (D,) 和 b（标量）

**示例:**

```python
import torch
X = torch.randn(50, 3)
y = X @ torch.tensor([2.0, -1.0, 0.5]) + 3.0 + torch.randn(50) * 0.01
model = LinearRegression()
w, b = model.closed_form(X, y)
```

**测试样例格式：**

```input-schema
X | torch.Tensor | 特征矩阵，形状 (N, D)
y | torch.Tensor | 目标值，形状 (N,)
```

```output-schema
w | torch.Tensor | 最优权重，形状 (D,)；闭式解 (X^T X)^(-1) X^T y
b | torch.Tensor | 截距，标量
@expected 格式 | str | "w=[w1, w2, ...] b=B"，列出拟合结果的所有系数与截距
```

### 知识解析

## Linear Regression：线性回归的三种实现

### 1. 提出背景

线性回归是统计与机器学习的起点：给定 $N$ 个样本 $(x_i, y_i)$，$x_i \in \mathbb{R}^D$、$y_i \in \mathbb{R}$，寻找参数 $w \in \mathbb{R}^D$ 与偏置 $b \in \mathbb{R}$ 使预测 $\hat y_i = w^\top x_i + b$ 与目标 $y_i$ 的平方误差最小：

$$\mathcal{L}(w, b) = \frac{1}{N} \sum_{i=1}^{N} (w^\top x_i + b - y_i)^2$$

该问题既有闭式解，也可通过梯度下降迭代求解。掌握三种实现路径有助于理解神经网络训练循环的所有抽象。

### 2. 矩阵形式与闭式解

记 $X \in \mathbb{R}^{N \times D}$，$y \in \mathbb{R}^N$，把偏置吸收为权重 $\theta = [w; b] \in \mathbb{R}^{D+1}$，对应增广设计矩阵 $\tilde X = [X, \mathbf{1}_N] \in \mathbb{R}^{N \times (D+1)}$。损失：

$$\mathcal{L}(\theta) = \frac{1}{N} \|\tilde X \theta - y\|_2^2$$

令梯度 $\nabla_\theta \mathcal{L} = \frac{2}{N} \tilde X^\top (\tilde X \theta - y) = 0$，得到正规方程：

$$\theta^\star = (\tilde X^\top \tilde X)^{-1} \tilde X^\top y$$

实际实现中直接矩阵求逆数值不稳定，应使用 `torch.linalg.lstsq(X_aug, y)` 或 QR 分解，由 LAPACK 后端给出最小二乘解。复杂度 $O(N D^2 + D^3)$，当 $D \ll N$ 时较为高效。

### 3. 梯度下降解

参数更新公式：

$$w \leftarrow w - \eta \nabla_w \mathcal{L} = w - \eta \cdot \frac{2}{N} X^\top (X w + b - y)$$

$$b \leftarrow b - \eta \cdot \frac{2}{N} \sum_{i=1}^{N} (w^\top x_i + b - y_i)$$

收敛速度由数据条件数 $\kappa(X^\top X) = \lambda_\max / \lambda_\min$ 决定。学习率上界 $\eta < 2/\lambda_\max$ 时单调下降；常见经验设 $\eta = 0.01$ 配合 1000 步迭代足以收敛到 $10^{-4}$ 量级误差（数据已归一化前提下）。

### 4. autograd 与 nn.Linear 实现

第三种实现直接借用 PyTorch 框架：

```
model = nn.Linear(D, 1)
opt = torch.optim.Adam(model.parameters(), lr=lr)
for _ in range(steps):
    opt.zero_grad()
    nn.MSELoss()(model(X), y.view(-1, 1)).backward()
    opt.step()
```

Adam 优化器维护一阶矩与二阶矩，自适应学习率使得它在条件数较大或不归一化的数据上仍可快速收敛。三种方法应收敛到相近权重，差异主要来自：

- 数值精度（lstsq 用双精度内部计算，梯度下降用 fp32）；
- 优化器（SGD 收敛速度依赖 $\eta$，Adam 自适应）；
- 偏置处理（闭式吸收为额外列，nn.Linear 显式参数）。

### 5. 三种实现的对比

| 方法 | 复杂度 | 是否需要 autograd | 收敛性 | 适用规模 |
|---|---|---|---|---|
| 闭式解 | $O(ND^2 + D^3)$ | 否 | 一步到位 | 中小 $D$ |
| 梯度下降 | $O(\text{steps} \cdot ND)$ | 否（可手写） | 与 $\eta, \kappa$ 相关 | 大 $N$ |
| nn.Linear + Adam | $O(\text{steps} \cdot ND)$ | 是 | 自适应步长 | 任意规模 |

### 6. 数值稳定性

直接求 $(\tilde X^\top \tilde X)^{-1}$ 在 $\tilde X$ 列共线时矩阵奇异；常见处理：

**(1) Ridge 正则化。** 加入 $\lambda I$ 项：

$$\theta^\star = (\tilde X^\top \tilde X + \lambda I)^{-1} \tilde X^\top y$$

保证矩阵正定。

**(2) QR 分解。** $\tilde X = QR$，$\theta^\star = R^{-1} Q^\top y$，避免显式构造 $\tilde X^\top \tilde X$。`torch.linalg.lstsq` 内部即采用 QR 或 SVD。

**(3) 输入归一化。** 把每列 $X_{:, j}$ 标准化到零均值单位方差，降低条件数。归一化后梯度下降步长可统一选取。

### 7. 实现要点

(1) 闭式实现以 `torch.cat([X, ones], dim=1)` 构造增广设计矩阵，避免单独处理偏置项；返回时拆分 `theta[:-1], theta[-1]`。

(2) 梯度下降版本若误差未除以 $N$，等价于把学习率乘以 $N$，收敛行为差异巨大；统一使用均方误差形式。

(3) nn.Linear 的权重形状为 $(d_\text{out}, d_\text{in}) = (1, D)$，返回时需 `view(-1)` 拉平到 $(D,)$，偏置同理。

(4) 三种方法测试时使用同一组数据，预期权重差异在 $10^{-2}$ 以内（数据无显著噪声时）。

(5) 在 $N < D$（高维少样本）场景下闭式解的最小二乘退化为最小范数解，由 lstsq 自动给出；梯度下降则需显式加入正则项。

### 8. 与神经网络训练循环的关系

第三种实现的代码结构（`opt.zero_grad → loss.backward → opt.step`）正是任何深度学习训练循环的最小骨架。从线性回归到亿级参数的 LLM，差异仅在于：

- 模型层数与非线性；
- 损失函数（MSE → 交叉熵 → KL 散度）；
- 优化器（SGD → Adam → AdamW → Lion）；
- 数据并行与梯度累积策略。

### 9. 主要扩展方向

- [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://www.jstor.org/stable/1267351)：在最小二乘上加 L2 正则，引出岭回归。
- [Regression Shrinkage and Selection via the Lasso](https://www.jstor.org/stable/2346178)：L1 正则化产生稀疏解，引出 Lasso。
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)：以一阶矩与二阶矩自适应缩放梯度，成为深度学习默认优化器。
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：AdamW 将权重衰减与 Adam 自适应学习率解耦，提升泛化。

---

## 44. Linear Self-Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/linear-attention

### 题目描述

实现基于核特征映射的线性自注意力。

线性注意力用特征映射 phi 替代 softmax，通过重排计算顺序将复杂度从 O(S^2*D) 降至 O(S*D^2)。

**签名:** `linear_attention(Q, K, V) -> Tensor`

**参数:**
- `Q` — 查询张量 (B, S, D_k)
- `K` — 键张量 (B, S, D_k)
- `V` — 值张量 (B, S, D_v)

**返回:** 注意力输出 (B, S, D_v)

**约束:**
- 特征映射：`phi(x) = elu(x) + 1`
- 计算 `phi(Q) @ (phi(K)^T @ V)` 而非 `softmax(Q @ K^T) @ V`
- 通过 `phi(Q) @ sum(phi(K))` 归一化

**示例:**

```python
import torch
out = linear_attention(torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 32))
# result shape: torch.Size([2, 8, 32])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | 线性注意力输出，形状 (B, S, D)；O(SD²) 复杂度
```

### 知识解析

## Linear Attention：核特征映射注意力

### 1. 提出背景

标准 softmax 注意力的时间复杂度 $O(S^2 d)$ 中，二次方因子来自 $QK^\top \in \mathbb{R}^{S \times S}$ 必须显式构造再 softmax。能否绕开这个中间矩阵？关键观察：如果 softmax 可以被分解为某种核函数 $\phi$ 作用在 Q、K 上的内积，注意力可改写为：

$$o_i = \frac{\phi(q_i) \sum_j \phi(k_j)^\top v_j}{\phi(q_i) \sum_j \phi(k_j)^\top}$$

把求和提到 $q_i$ 外部后，$\sum_j \phi(k_j)^\top v_j \in \mathbb{R}^{d_\phi \times d_v}$ 与 $\sum_j \phi(k_j) \in \mathbb{R}^{d_\phi}$ 都只需扫一遍 K/V 即可预计算，整体复杂度降到 $O(S d^2)$——序列长度变线性。该范式由 [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) 系统提出。

### 2. 数学定义

选定特征映射 $\phi: \mathbb{R}^{d_k} \to \mathbb{R}^{d_\phi}$，要求 $\phi(x) \ge 0$ 保证分母为正。常用 $\phi(x) = \text{elu}(x) + 1$（恒正、单调，$x = 0$ 附近近似线性）。

矩阵形式：

$$U = \phi(K)^\top V \in \mathbb{R}^{d_\phi \times d_v},\quad Z = \sum_j \phi(k_j) \in \mathbb{R}^{d_\phi}$$
$$O = \phi(Q) U / (\phi(Q) Z + \epsilon)$$

$\epsilon = 10^{-6}$ 防止分母为 0。

### 3. 关键设计

**(1) 计算顺序的关键性。**

$\phi(Q) (\phi(K)^\top V)$ 与 $(\phi(Q) \phi(K)^\top) V$ 数学等价，但前者先算 $\phi(K)^\top V \in \mathbb{R}^{d_\phi \times d_v}$，复杂度 $O(S d^2)$；后者展开为 $O(S^2 d)$。在 $d \ll S$ 的长上下文场景中前者压倒性占优。

**(2) 因果版本退化为 RNN。**

自回归场景下 $o_i$ 只能依赖 $j \le i$，写成增量形式：

$$U_i = U_{i-1} + \phi(k_i)^\top v_i,\quad Z_i = Z_{i-1} + \phi(k_i)$$

整个序列变成一个固定状态大小 $O(d_\phi d_v)$ 的循环——这就是论文标题"Transformers are RNNs"的含义。推理时每生成一 token 只需 $O(d_\phi d_v)$ 计算，与序列长度无关。

**(3) 特征映射的选择空间。**

- $\text{elu}(x) + 1$：简单稳定但不严格还原 softmax；
- $\text{ReLU}(x)$：稀疏化，部分 head 可能停用；
- $\exp(\omega^\top x)$（随机特征）：Performer 的 FAVOR+ 可无偏近似 softmax 核；
- $\cos / \sin$ 组合：cos-Former、RFA-Gauss。

**(4) 表达能力与 softmax 的差距。**

softmax 天然倾向把概率集中在少数 token 上；线性注意力的 $\phi$ 一般无法实现这种尖锐分布，需要精确指针的任务（复制、检索）上性能下降。这是它未取代 softmax 的根本原因。

### 4. 复杂度对比

| 项 | 标准 softmax | 线性注意力 |
|---|---|---|
| 时间 | $O(S^2 d)$ | $O(S d^2)$ |
| 空间 | $O(S^2 + S d)$ | $O(S d + d^2)$ |
| 推理 cache | $O(S d)$ | $O(d^2)$ 常量 |

当 $S > d$ 时线性注意力占优；$S < d$ 时反而更慢。

### 5. 参考实现

```python
def linear_attention(Q, K, V):
    phi_q = F.elu(Q) + 1
    phi_k = F.elu(K) + 1
    kv = phi_k.transpose(-2, -1) @ V          # (B, d_phi, d_v)
    k_sum = phi_k.sum(dim=-2)                  # (B, d_phi)
    num = phi_q @ kv
    den = (phi_q * k_sum.unsqueeze(-2)).sum(dim=-1, keepdim=True) + 1e-6
    return num / den
```

(1) `phi_k.transpose(-2, -1) @ V` 把序列维 $S$ 提前消掉，得到 $d_\phi \times d_v$ 中间张量；

(2) 分母用 `phi_q * k_sum` 逐元素乘后求和，等价于内积；

(3) $\epsilon$ 防止分母接近 0 时的数值爆炸。

### 6. 实现要点

(1) `elu(x) + 1` 在 $x \to -\infty$ 时趋近 $0^+$，分母可能极小；除 $\epsilon$ 外可对 $\phi(q)$ 做 L2 归一化让分子分母同尺度。

(2) 因果版本必须显式累加 $U_i, Z_i$，张量化实现会泄露未来信息；通常用 `torch.cumsum` 或自定义 CUDA kernel。

(3) RoPE 旋转 Q/K 后破坏正性，需要选其它 $\phi$ 或调整 RoPE；ALiBi 加到 logits 上的方案与线性注意力不兼容。

(4) 与多头组合：每个 head 独立做线性注意力，状态张量不共享。

(5) 实证：纯线性注意力在 LM 困惑度上通常比 softmax 高 1–3 pp；近年 Mamba、RetNet、GLA 通过门控、衰减项部分弥合差距。

### 7. 与相关方法对比

| 方法 | 思想 | 近似 softmax | 因果递推 |
|---|---|---|---|
| Linear Attention | 简单核 | 否 | 是 |
| Performer | 随机特征 | 是（无偏） | 是 |
| Linformer | K/V 低秩投影 | 部分 | 否 |
| RetNet | 衰减线性注意力 | 否 | 是 |
| Mamba | 选择性 SSM | 否 | 是 |

### 8. 主要扩展方向

- [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)：FAVOR+ 随机正交特征，无偏近似 softmax 核。
- [Linformer: Self-Attention with Linear Complexity](https://arxiv.org/abs/2006.04768)：把 K/V 沿序列维投影到固定维 $k$。
- [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)：线性注意力加指数衰减项与多尺度并行/递推。
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)：状态空间模型视角下的线性序列建模。

线性注意力是把 Transformer 从二次方瓶颈拉到线性的最早范式，至今仍是长上下文与流式推理研究的活跃方向。


---

## 45. Simple Linear Layer

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/linear

### 题目描述

从零实现简单线性（全连接）层。

线性层使用可学习的权重和偏置张量计算 `y = x @ W^T + b`。

**签名:** `SimpleLinear(in_features, out_features)`（类）

**方法:** `forward(x) -> Tensor`
- `x` — 输入张量 (*, in_features)

**返回:** 输出张量 (*, out_features)

**约束:**
- 权重形状：(out_features, in_features)，使用 Kaiming 缩放
- 偏置形状：(out_features,)，初始化为零
- 两者都必须 `requires_grad=True`

**示例:**

```python
import torch
layer = SimpleLinear(8, 4)
```

**测试样例格式：**

```input-schema
in_features | int | 输入维度
out_features | int | 输出维度
x | torch.Tensor | 输入张量，形状 (*, in_features)（构造层时可为 None）
```

```output-schema
weight | torch.Tensor | 权重，形状 (out_features, in_features)
bias | torch.Tensor | 偏置，形状 (out_features,)
y | torch.Tensor | x 不为 None 时返回 forward 输出，形状 (*, out_features)
```

### 知识解析

## Simple Linear Layer：线性层

### 1. 提出背景

线性层是几乎一切神经网络结构的基础算子。Transformer 中的 $W_q, W_k, W_v, W_o$ 投影、FFN 的升降维矩阵、分类头、嵌入到 logits 的解码层，本质上都是一次仿射变换：

$$y = x W^\top + b,\qquad W \in \mathbb{R}^{d_\text{out} \times d_\text{in}},\quad b \in \mathbb{R}^{d_\text{out}}$$

相对卷积或注意力，线性层在表达能力上没有空间或序列结构上的归纳偏置，其作用是把输入子空间映射到任意指定维度的子空间。

### 2. 数学定义

输入 $X \in \mathbb{R}^{B \times d_\text{in}}$，输出：

$$Y = X W^\top + \mathbf{1}_B b^\top \in \mathbb{R}^{B \times d_\text{out}}$$

反向传播的三个梯度公式：

$$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W,\quad \frac{\partial \mathcal{L}}{\partial W} = \left(\frac{\partial \mathcal{L}}{\partial Y}\right)^\top X,\quad \frac{\partial \mathcal{L}}{\partial b} = \sum_{b=1}^{B} \frac{\partial \mathcal{L}}{\partial Y_b}$$

前向与反向均为 GEMM（通用矩阵乘法），是 cuBLAS、Tensor Core 等加速单元的天然适配对象。

### 3. 为何 PyTorch 把权重存为 $(d_\text{out}, d_\text{in})$

`nn.Linear` 在内部以 `weight.shape = (out_features, in_features)` 存储，前向写作 `x @ weight.T + bias`。这一约定使得：

- 列向量视角：每一行 $W_{i, :}$ 是从输入空间到第 $i$ 维输出的线性映射；
- 与 `torch.matmul` 的批量矩阵乘法接口一致：$X \in \mathbb{R}^{\cdots \times d_\text{in}}$，输出 $\mathbb{R}^{\cdots \times d_\text{out}}$；
- 与 LoRA、Adapter 等旁路方法兼容：$\Delta W$ 形状与 $W$ 完全一致便于合并。

### 4. 初始化方案

**Uniform 初始化（PyTorch 默认）。** $W \sim \mathcal{U}(-\sqrt{1/d_\text{in}}, \sqrt{1/d_\text{in}})$，对应方差 $1/(3 d_\text{in})$。这是 [Understanding the difficulty of training deep feedforward neural networks](https://arxiv.org/abs/1001.3014) 中 Xavier 的简化版本，旨在使前向方差近似保持。

**Kaiming 初始化。** 对应 ReLU 后激活方差减半的修正：$W \sim \mathcal{N}(0, 2/d_\text{in})$，由 [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852) 给出。

**偏置初始化。** 通常初始化为零；在分类头若已知类别先验，可设为 $\log p_c$ 以加速收敛。

### 5. 参数量与显存

以 Transformer 中的 FFN 第一层 $d_\text{model} = 4096, d_\text{ff} = 11008$（LLaMA 7B）为例：

$$P = d_\text{model} \cdot d_\text{ff} + d_\text{ff} = 4096 \times 11008 + 11008 = 4.51 \times 10^7$$

fp16 下权重占用 $4.51 \times 10^7 \times 2\,\text{B} = 90.2\,\text{MB}$；Adam 训练状态额外需要 $12 P = 542\,\text{MB}$。

FLOPs 为 $2 B d_\text{in} d_\text{out}$（每个输出元素需要一次乘加，含累加约两次浮点运算）。

### 6. requires_grad 与计算图

线性层的两个可学习张量必须显式标记 `requires_grad = True`，否则反向传播不为其建立梯度通路。在手写实现里：

```
self.weight = torch.empty(out_features, in_features).uniform_(-std, std).requires_grad_(True)
self.bias = torch.empty(out_features).uniform_(-std, std).requires_grad_(True)
```

注意 `requires_grad_` 是原地操作，与 `requires_grad = True` 的属性赋值等价但语义更明确。

### 7. 与其他基础算子的差异

| 算子 | 是否含偏置 | 共享参数 | 是否仿射 | 典型用途 |
|---|---|---|---|---|
| Linear | 可选 | 否 | 是 | FFN、投影 |
| Embedding | 无 | 否 | 否（查表） | 词嵌入 |
| Conv2d | 可选 | 是（空间） | 是 | 视觉特征 |
| LayerNorm | gain/bias | 否 | 仿射（归一化后） | 残差稳定 |

### 8. 实现要点

(1) `x @ weight.T` 与 `F.linear(x, weight, bias)` 在底层均走 GEMM，但后者会把 bias 加入到 cuBLAS 调用中合并为一个 kernel，减少访存。

(2) 输入可为任意前缀维度 $(\ast, d_\text{in})$，PyTorch 在内部自动展平再恢复。

(3) 在 fp16 推理时建议把 bias 升为 fp32 累加，避免长序列累加误差。

(4) LoRA、QLoRA 等旁路方法只需替换 `self.weight` 为冻结版本，再加上 $A, B$ 的低秩分支即可，与基础线性层接口一致。

(5) 当 `bias = False` 时（如 LLaMA 的 FFN），需在初始化与前向两端同时移除偏置项，保证状态字典与计算图自洽。

### 9. 主要扩展方向

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)：以 $W_0 + BA$ 形式重写线性层，仅训练低秩分支。
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)：把线性层权重量化到 4-bit 以压缩部署体积。
- [Tensor Train Decomposition](https://arxiv.org/abs/1509.06569)：以张量列形式表示大型权重矩阵，参数压缩比可达数百倍。

---

## 46. LeakyReLU 激活函数

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/leaky-relu

### 题目描述

实现 Leaky ReLU 激活函数。

Leaky ReLU 在输入为负时乘以一个小的斜率系数，解决了 ReLU 的"死神经元"问题。

**签名:** `leaky_relu(x, negative_slope=0.01) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量
- `negative_slope` — 负值区域的斜率

**返回:** 逐元素 Leaky ReLU 激活

**示例:**

```python
import torch

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
result = leaky_relu(x, negative_slope=0.1)
# result = tensor([-0.2, -0.1, 0.0, 1.0, 2.0])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | LeakyReLU 输出，形状同输入；x ≥ 0 时为 x，否则 negative_slope·x
```

### 知识解析

## LeakyReLU 带泄漏的修正线性单元

### 1. 提出背景

ReLU 在负半轴梯度恒为零：

$$\frac{d}{dx}\text{ReLU}(x) = \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}$$

一旦某神经元的输入分布在训练中长期偏负，其前置权重的梯度恒为零，参数不再更新，被称为"死神经元"（dead ReLU）。在学习率较大或初始化偏差较大时，整层都可能进入死亡状态。该问题由 [Rectifier Nonlinearities Improve Neural Network Acoustic Models](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf) 与 [Empirical Evaluation of Rectified Activations in Convolutional Network](https://arxiv.org/abs/1505.00853) 系统讨论，提出在负半轴保留一个小斜率以维持梯度。

考虑一个 $d = 2048$ 的隐藏层，假设初始化后约 $30\%$ 的预激活落在负半轴：在 ReLU 下这些通道梯度为零，相当于实际可训练通道仅 $\sim 1430$ 个；LeakyReLU 通过 $\alpha = 0.01$ 的微弱斜率让所有通道都能接收梯度。

### 2. 核心思想

引入泄漏斜率 $\alpha > 0$，定义：

$$\text{LeakyReLU}(x) = \begin{cases} x & x \ge 0 \\ \alpha x & x < 0 \end{cases} = \max(\alpha x, x)$$

当 $\alpha = 0$ 时退化为 ReLU，当 $\alpha = 1$ 时退化为恒等函数。$\alpha$ 通常取 $0.01$ 或 $0.2$（GAN 判别器常用），表示"负半轴信息以何种衰减率通过"。该形式保留了 ReLU 的近似线性、非饱和、计算高效的优点，同时把"零梯度区"变成"小梯度区"。

### 3. 数学定义

逐元素地，对输入张量 $X$ 与斜率 $\alpha$：

$$Y_{ij} = \begin{cases} X_{ij} & X_{ij} \ge 0 \\ \alpha\, X_{ij} & X_{ij} < 0 \end{cases}$$

梯度：

$$\frac{\partial Y_{ij}}{\partial X_{ij}} = \begin{cases} 1 & X_{ij} > 0 \\ \alpha & X_{ij} < 0 \end{cases}$$

在 $X = 0$ 处导数取约定值（常用 $1$ 或 $\alpha$，框架实现略有不同，对训练结果几乎无影响）。复杂度为 $O(BSD)$ 的逐元素操作。

### 4. 关键设计

**(1) 斜率 $\alpha$ 的选取。**

经验值 $0.01$ 来自原论文，足以让梯度不为零又不至于让负值压倒正值。GAN 判别器中常取 $\alpha = 0.2$，目的是让生成器在判别器的负梯度通道上获得更强信号；自动语音识别中也有用 $0.3$ 的工程实践。一般规律：$\alpha$ 越大，激活越接近线性，正则化作用越弱。

**(2) 固定 vs 可学习。**

PReLU（Parametric ReLU）将 $\alpha$ 作为每通道可学习参数：

$$\alpha_c \leftarrow \alpha_c - \eta\, \frac{\partial \mathcal{L}}{\partial \alpha_c}$$

由 [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) 提出，参数量仅增加 $C$ 个，但在 ImageNet 上取得显著增益。RReLU（Randomized）则在训练阶段从均匀分布 $\text{U}(a, b)$ 采样 $\alpha$，推理时取均值，作为一种正则化手段。

**(3) 与初始化匹配。**

He 初始化在推导方差时基于 ReLU 假设：

$$\text{Var}(W) = \frac{2}{d_\text{in}}$$

对 LeakyReLU 应使用调整后的方差：

$$\text{Var}(W) = \frac{2}{(1 + \alpha^2)\, d_\text{in}}$$

PyTorch 的 `kaiming_normal_(a=0.01)` 已内置此修正，手写初始化时不应忽略。

### 5. 参数与复杂度

LeakyReLU 自身不含可学习参数（PReLU 例外），计算开销为一次比较与一次乘法。对 $X \in \mathbb{R}^{B \times C \times H \times W}$，FLOPs 为 $2 B C H W$，与 ReLU 同阶。其优势在于不增加任何显存与延迟代价就能消除 dead ReLU 风险。

### 6. 与相关激活的对比

| 激活 | 公式 | 负半轴梯度 | 可学习参数 |
|---|---|---|---|
| ReLU | $\max(0, x)$ | $0$ | 无 |
| LeakyReLU | $\max(\alpha x, x)$ | $\alpha$（固定） | 无 |
| PReLU | $\max(\alpha_c x, x)$ | $\alpha_c$（可学习） | 每通道 $1$ 个 |
| RReLU | $\max(\alpha_i x, x)$ | $\alpha_i \sim \mathcal{U}$ | 无 |
| ELU | $x\,\mathbf{1}[x \ge 0] + \alpha(e^x-1)\,\mathbf{1}[x<0]$ | $\alpha e^x$ | 无 |

### 7. 实现要点

(1) 使用 `torch.where(x >= 0, x, alpha * x)` 实现，比 `torch.maximum(x, alpha * x)` 在 $\alpha > 1$ 时语义更明确；当 $\alpha < 1$ 二者等价。

(2) 反向传播时需要保存输入的符号（一个 bool 张量即可），相比 GELU 节省一份激活显存。框架实现通常用 in-place 版本 `leaky_relu_` 进一步节省。

(3) GAN 训练中判别器普遍采用 LeakyReLU($\alpha = 0.2$)；若误用 ReLU，判别器会在生成器输出位置长期梯度为零，训练崩溃。

(4) 与 BatchNorm 联用时，可考虑将 $\gamma$ 初始化为 $\sqrt{(1+\alpha^2)/2}$ 以对齐方差，但实践中默认初始化已足够稳定。

### 8. 主要扩展方向

- [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)：提出 PReLU 与 He 初始化，将 ImageNet top-5 误差首次降至人类水平以下。
- [Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)](https://arxiv.org/abs/1511.07289)：用指数形式替换线性泄漏，使负半轴平滑且向下有界。
- [Self-Normalizing Neural Networks](https://arxiv.org/abs/1706.02515)：SELU 通过特定的 $\alpha, \lambda$ 让网络具备自归一化性质，不再依赖 BatchNorm。
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)：通过架构搜索得到 Swish，其在大规模网络上常优于 LeakyReLU。


---

## 47. Implement LayerNorm

- 难度：MEDIUM
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/layernorm

### 题目描述

实现层归一化。

LayerNorm 对每个样本沿特征维度进行归一化，不依赖批大小即可稳定训练。

**签名:** `my_layer_norm(x, gamma, beta, eps=1e-5) -> Tensor`

**参数:**
- `x` — 输入张量 (..., D)
- `gamma` — 缩放参数 (D,)
- `beta` — 偏移参数 (D,)
- `eps` — 数值稳定性的 epsilon

**返回:** 归一化后的张量，形状与 x 相同

**约束:**
- 沿最后一个维度归一化
- 方差使用 `unbiased=False`
- 必须与 `F.layer_norm` 一致

**示例:**

```python
import torch
x = torch.randn(2, 3, 8)
gamma = torch.ones(8)
beta = torch.zeros(8)
out = my_layer_norm(x, gamma, beta)
# result shape: torch.Size([2, 3, 8])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
gamma | torch.Tensor | 缩放参数 gamma
beta | torch.Tensor | beta 参数
```

```output-schema
out | torch.Tensor | LayerNorm 输出，形状同输入；在最后一维归一化
```

### 知识解析

## LayerNorm 层归一化

### 1. 提出背景

BatchNorm 沿 batch 维度统计，需要 batch 内样本分布相似且大小足够；在循环网络、序列模型中，不同样本的序列长度不一致，同一个时间步的 batch 统计量噪声极大，BN 难以稳定工作。该方法由 [Layer Normalization](https://arxiv.org/abs/1607.06450) 提出，把归一化范围从"跨样本同特征"改为"同样本跨特征"，彻底解耦 batch 大小。

设 Transformer 隐藏维度 $d = 4096$、$B = 8$、$S = 2048$。LayerNorm 对每个 $(b, s)$ token 独立地在 $d$ 维特征上归一化：

$$\mu_{b,s} = \frac{1}{d}\sum_{i=1}^d X_{b,s,i},\quad \sigma_{b,s}^2 = \frac{1}{d}\sum_{i=1}^d (X_{b,s,i} - \mu_{b,s})^2$$

无论 batch 大小、序列长度如何变化，归一化行为始终一致，这一性质使 LayerNorm 成为 Transformer 默认的归一化方式。

### 2. 核心思想

对张量 $X \in \mathbb{R}^{\dots \times d}$，沿最后一维（特征维）做归一化，再施加可学习的逐元素仿射：

$$\text{LN}(X) = \gamma \odot \frac{X - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$$

其中 $\mu, \sigma^2$ 在最后一维上计算，$\gamma, \beta \in \mathbb{R}^d$。归一化保证每个 token 的特征分布稳定，仿射参数允许网络恢复任意均值方差，避免过度约束。

### 3. 数学定义

形式化地，对 $X \in \mathbb{R}^{B \times S \times d}$：

$$\mu_{b,s} = \frac{1}{d}\sum_{i=1}^d X_{b,s,i}$$

$$\sigma_{b,s}^2 = \frac{1}{d}\sum_{i=1}^d (X_{b,s,i} - \mu_{b,s})^2$$

$$Y_{b,s,i} = \gamma_i\, \frac{X_{b,s,i} - \mu_{b,s}}{\sqrt{\sigma_{b,s}^2 + \varepsilon}} + \beta_i$$

参数量为 $2d$，复杂度为 $O(BSd)$。归约维度仅最后一维，因此前缀维度全部独立，可天然支持任意 $(B, S, ..., d)$ 张量。

### 4. 关键设计

**(1) 训练与推理一致。**

LayerNorm 的统计量来自当前样本本身，与其他样本无关，因此训练与推理流程完全一致，无需维护运行均值方差，也无需切换模式。这一性质让 LayerNorm 在序列模型、变长 batch、动态推理场景下表现稳健。

**(2) Pre-LN vs Post-LN。**

原始 Transformer（[Attention Is All You Need](https://arxiv.org/abs/1706.03762)）采用 Post-LN：

$$Y = \text{LN}(X + \text{SubLayer}(X))$$

GPT-2 及后续主流模型改用 Pre-LN：

$$Y = X + \text{SubLayer}(\text{LN}(X))$$

Pre-LN 在残差流中保留无归一化的恒等通道，深层堆叠时梯度幅值有界，无需 warmup 即可收敛；Post-LN 在深层会出现激活范数指数放大，必须配合精心调节的 warmup 学习率。现代 LLM 几乎全部使用 Pre-LN 或更简化的 RMSNorm 变体。

**(3) 方差用有偏估计。**

与 BatchNorm 相同，$\sigma^2$ 使用 $\text{unbiased}=\text{False}$ 的有偏估计（分母为 $d$ 而非 $d-1$），与 `F.layer_norm` 行为一致。手写实现时这是最常见的差错来源。

**(4) $\varepsilon$ 放在开方内部。**

$\sqrt{\sigma^2 + \varepsilon}$ 保证当 $\sigma^2 = 0$（输入完全相同）时分母仍为正、梯度有定义。$\varepsilon = 10^{-5}$ 为默认值，fp16 训练中常增大至 $10^{-4}$ 以避免溢出。

### 5. 参数与复杂度

设 Transformer 隐藏维度 $d = 4096$，每个 LayerNorm 层有 $2d = 8192$ 个参数。一个 32 层模型共 $2 \cdot 32 \cdot 2 \cdot 4096 = 5.24 \times 10^5$ 个 LN 参数，相对模型总参数（$\sim 7 \times 10^9$）可忽略。

计算量：

$$\text{FLOPs}_\text{LN} \approx 8 B S d$$

包括一次求均值（$2BSd$）、一次求方差（$3BSd$）、一次归一化与仿射（$3BSd$）。对 $B = 8, S = 2048, d = 4096$，单层 $\text{FLOPs} \approx 5.4 \times 10^8$，相对一次注意力或 FFN（$\sim 10^{11}$ 量级）占比约 $0.5\%$；但因其内存带宽密集，常成为推理优化（fused LayerNorm、FlashLayerNorm）的目标。

### 6. 推理与硬件优化

LayerNorm 是典型的 "memory-bound" 算子：FLOPs 较低但需要两遍扫描数据（一次求均值、一次求方差或直接 Welford 在线算法）。NVIDIA Apex 提供 `FusedLayerNorm`，将三步操作融合成单 kernel，吞吐提升 $2 \sim 3$ 倍。在 fp16/bf16 训练中，统计量计算通常 upcast 到 fp32 以保证数值精度。

### 7. 与其他归一化的对比

| 方法 | 归约维度 | 是否减均值 | 典型应用 |
|---|---|---|---|
| BatchNorm | $(B, H, W)$ | 是 | CNN |
| LayerNorm | 最后一维 $(d,)$ | 是 | Transformer（原始） |
| RMSNorm | 最后一维 $(d,)$ | 否 | LLaMA、Mistral |
| GroupNorm | $(C/G, H, W)$ | 是 | 小 batch CNN |
| InstanceNorm | $(H, W)$ | 是 | 风格迁移 |

### 8. 实现要点

(1) 使用 `x.mean(dim=-1, keepdim=True)` 与 `x.var(dim=-1, unbiased=False, keepdim=True)`，`keepdim` 必须为真以支持广播。

(2) $\gamma, \beta$ 形状为 $(d,)$，在 $(B, S, d)$ 上自动广播；若 LayerNorm 作用于更高维（如 $(B, C, H, W)$ 沿 $C$ 归一化），需要手动 reshape 仿射参数。

(3) 不维护 running stats，因此 `model.eval()` 不改变 LayerNorm 行为；这对部署是优点，对实验复现是关键性质。

(4) fp16 训练中应将统计量计算保持 fp32：`x.float().mean(...)`、`x.float().var(...)`，再 cast 回 fp16 做仿射，避免 $\sigma^2$ 下溢。

(5) 在某些实现（如 T5）中，LayerNorm 去除偏置 $\beta$ 与均值减法，等价于 RMSNorm。识别这一变体可避免在权重转换时引入偏移。

### 9. 主要扩展方向

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)：去除均值减法仅保留 RMS 缩放，得到 RMSNorm，已成为 LLaMA 系列默认归一化。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：理论分析 Pre-LN 与 Post-LN 的梯度稳定性差异。
- [PowerNorm: Rethinking Batch Normalization in Transformers](https://arxiv.org/abs/2003.07845)：在 Transformer 中复活批统计量并加入跨步平滑，避免 LayerNorm 的单样本噪声。
- [DeepNorm: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)：通过调整 LayerNorm 的残差缩放系数，将 Transformer 深度推至千层级别。


---

## 48. Label Smoothing Loss

- 难度：EASY
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/label-smoothing

### 题目描述

实现标签平滑交叉熵损失。

标签平滑通过将 one-hot 目标分布与均匀分布混合来防止过度自信，在 Transformer 训练中被广泛使用。

**签名:** `label_smoothing(logits, targets, smoothing=0.1) -> Tensor`

**参数:**
- `logits` — 模型原始输出，形状 `(N, C)`
- `targets` — 整数类别索引，形状 `(N,)`
- `smoothing` — 平滑系数 ε ∈ [0, 1)

**返回:** 标量损失

**公式:** 正确类别的软目标 = `1 - ε`，其他类别 = `ε / (C - 1)`

**示例:**

```python
import torch
logits = torch.randn(4, 10)
targets = torch.tensor([0, 3, 7, 9])
loss = label_smoothing(logits, targets)
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
targets | torch.Tensor | 目标 id 张量
```

```output-schema
loss | torch.Tensor | 标量 label smoothing 交叉熵损失
```

### 知识解析

## Label Smoothing

### 1. 提出背景

标准分类任务用 one-hot 标签 $y \in \{0, 1\}^C$ 训练，损失 $-\log p_{y^\star}$ 鼓励模型对正确类输出概率 $1$、对其他类输出概率 $0$。在 logits 视角下，这要求正确类 logit 与其余类的差 $\to \infty$：

$$z_{y^\star} - \max_{c \ne y^\star} z_c \to \infty$$

这种"无界自信"导致两个问题：(1) 模型对训练样本过拟合，泛化能力下降；(2) 模型校准（calibration）变差——预测的概率值不能反映真实置信度，例如声称 $99\%$ 置信但实际错误率远高于 $1\%$。

Label Smoothing 通过修改目标分布，给非正确类分配一个小的均匀概率，抑制 logits 发散，并改善校准。

### 2. 核心思想

Label Smoothing 由 [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567) 提出，思想是将 one-hot 目标 $y$ 替换为平滑分布 $\tilde{y}$：

$$\tilde{y}_c = \begin{cases} 1 - \varepsilon & c = y^\star \\ \varepsilon / (C - 1) & c \ne y^\star \end{cases}$$

其中 $\varepsilon \in [0, 1)$ 为平滑系数，常取 $0.1$。等价表述：

$$\tilde{y} = (1 - \varepsilon) \cdot y + \varepsilon \cdot u,\quad u_c = 1/(C-1)\, \text{ for } c \ne y^\star,\, u_{y^\star} = 0$$

（Inception 原论文版本是混入均匀分布 $u_c = 1/C$；Transformer 用法多采用上述"非目标类均分"形式。）

模型不再被要求把正确类概率推到 $1$，而是推到 $1 - \varepsilon$，logit 差被隐式约束为有限值。

### 3. 数学定义

logits $z \in \mathbb{R}^{N \times C}$，目标 $y \in \{0, \dots, C-1\}^N$。设 $\tilde{y}^{(i)}$ 为样本 $i$ 的平滑目标分布，损失：

$$\mathcal{L}_\text{LS} = -\frac{1}{N}\sum_{i=1}^{N} \sum_{c=0}^{C-1} \tilde{y}^{(i)}_c\, \log p_{i,c}$$

代入定义：

$$\mathcal{L}_\text{LS} = \frac{1}{N}\sum_{i=1}^{N}\Big[-(1-\varepsilon)\log p_{i, y_i} - \frac{\varepsilon}{C-1}\sum_{c \ne y_i} \log p_{i,c}\Big]$$

等价于"标准 CE 在 $(1-\varepsilon)$ 权重下" + "对非目标类的均匀蒸馏项"。

### 4. 关键设计

**(1) Logit 差被隐式约束。** 设无平滑时最优解满足 $z_{y^\star} \to \infty$，平滑后最优解 $z^\star$ 应使 softmax 输出 $p^\star = (1-\varepsilon, \varepsilon/(C-1), \dots)$。由 softmax 反推：

$$z^\star_{y^\star} - z^\star_c = \log\frac{(1-\varepsilon)(C-1)}{\varepsilon},\quad c \ne y^\star$$

取 $\varepsilon = 0.1$、$C = 1000$，差值为 $\log(9000) \approx 9.1$，是一个有限可达数值，避免 logits 发散。

**(2) KL 视角下的等价。** Label smoothing 损失可改写为：

$$\mathcal{L}_\text{LS} = H(\tilde{y}, p) = H(\tilde{y}) + D_\text{KL}(\tilde{y} \| p)$$

$H(\tilde{y})$ 与模型无关，最小化 $\mathcal{L}_\text{LS}$ 等价于最小化 $D_\text{KL}(\tilde{y} \| p)$，即让 $p$ 贴近平滑目标。这一形式提示其与知识蒸馏 / KL 正则化的连续过渡。

**(3) 校准改善。** 标签平滑会让模型对所有样本输出更低的最大概率，但与真实正确率的对应关系更准确。[When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629) 在视觉与翻译任务上验证：使用 LS 后，预测置信度直方图与实际正确率的偏差（ECE）显著下降。

**(4) 与温度缩放、focal loss 的区别。** 三者都用于抑制过自信：温度缩放在推理时除以 $T$，是事后校准；focal loss 调制困难样本权重；label smoothing 改造目标分布，在训练时即生效，且不依赖样本难度。

### 5. 适用场景

- 大规模分类任务（ImageNet、COCO）：典型增益 0.2 ～ 0.5 个百分点。
- 神经机器翻译（[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 的 Transformer 用 $\varepsilon = 0.1$）：BLEU 提升约 $1.0$。
- 语言模型预训练：部分配方使用，部分不使用，争议在于"是否压制有用的高置信预测"。

不适用：(1) 知识蒸馏时教师已给出软目标，再叠加 LS 会过度平滑；(2) 类别数极小（$C = 2$）时 LS 的平滑量级被压缩，效果有限。

### 6. 实现要点

(1) 构造平滑标签时使用 `torch.full_like(log_probs, smoothing/(C-1))` 加 `scatter_(1, targets.unsqueeze(1), 1 - smoothing)`，避免显式构造 $C \times N$ 的 one-hot 矩阵。

(2) PyTorch 1.10+ 原生支持：`F.cross_entropy(logits, targets, label_smoothing=0.1)`，等价于上述实现且更高效。

(3) 与 `ignore_index` 联用时需注意：被忽略位置的损失应严格为 $0$，平滑目标也应屏蔽。

(4) $\varepsilon$ 通常固定，不需 schedule；过大的 $\varepsilon$（$> 0.3$）会使训练欠拟合。

(5) 评估指标计算（accuracy、F1）仍按 argmax 处理，LS 只影响训练损失。

### 7. 与相关方法对比

| 方法 | 修改对象 | 训练 / 推理 | 数学形式 |
|---|---|---|---|
| Label Smoothing | 目标分布 | 训练 | $(1-\varepsilon) y + \varepsilon/(C-1)$ |
| Temperature Scaling | softmax 温度 | 推理 | $p_c = \text{softmax}(z/T)$ |
| Focal Loss | 损失项权重 | 训练 | $(1-p_t)^\gamma$ |
| Mixup | 输入与目标共同 | 训练 | $\lambda x_i + (1-\lambda) x_j$ |

### 8. 主要扩展方向

- [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629)：分析 LS 在不同任务下的效果，证明其改善校准但损害教师-学生蒸馏。
- [Confidence Penalty](https://arxiv.org/abs/1701.06548)：从最大熵正则化角度推导，加入 $-\beta H(p)$ 项，与 LS 在小 $\varepsilon$ 下近似等价。
- [Mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)：在输入与目标空间同时做线性插值，提供更强的样本级平滑。
- [Online Label Smoothing](https://arxiv.org/abs/2011.12562)：用模型自身在训练中的预测分布作为平滑分布，自适应调节。


---

## 49. KV Cache Attention

- 难度：HARD
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/kv-cache

### 题目描述

实现带 KV 缓存的多头注意力，用于高效自回归解码。

KV 缓存存储之前计算的键和值，使每个解码步骤只需处理新 token 而非完整序列。

**签名:** `KVCacheAttention(d_model, num_heads)`（nn.Module）

**前向传播:** `forward(x, cache=None) -> (Tensor, tuple)`
- `x` — 输入张量 (B, S_new, d_model)
- `cache` — 可选的前序步骤 (K, V) 元组

**返回:** (输出, (K_all, V_all))，缓存逐步增长

**约束:**
- 将新 K/V 与缓存沿序列维度拼接
- 预填充时（S_new > 1）应用因果掩码
- 增量解码必须与完整前向传播数值一致

**示例:**

```python
import torch, torch.nn as nn
attn = KVCacheAttention(d_model=64, num_heads=4)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
num_heads | int | head 数
```

```output-schema
out | torch.Tensor | 注意力输出，形状 (B, S, d_model)
kv_cache | tuple | (K, V) 张量元组，用于增量解码
@expected 验证 | str | Case 1 显示模型结构标识（如 d_model=64,num_heads=4）；Case 2 显示前向输出的均值
```

### 知识解析

## KV Cache：自回归解码中的键值缓存

### 1. 提出背景

Transformer 解码器在自回归生成时，第 $t$ 步需要计算 $q_t$ 与所有历史键 $K_{1:t}$、值 $V_{1:t}$ 之间的注意力。如果每步都对完整序列重新前向，第 $t$ 步的复杂度为 $O(t \cdot d_\text{model})$，生成长度为 $S$ 的序列总复杂度为：

$$\sum_{t=1}^{S} O(t \cdot d_\text{model}) = O(S^2 \cdot d_\text{model})$$

对 $S = 2048$、$d_\text{model} = 4096$ 的模型，单层注意力的浮点运算量已达 $1.72 \times 10^{10}$，且其中 $S - 1$ 个历史 token 的 K、V 在每一步都被重复计算。

KV cache 的设计目标是把这部分重复计算消除：把每一层、每一个历史 token 的 $K$、$V$ 张量保留下来，使第 $t$ 步只需要为新 token 计算一份 $k_t,v_t$，与缓存拼接后立即用于注意力打分。

### 2. 核心思想

注意力前向 $\text{Attn}(Q,K,V) = \text{softmax}(QK^\top / \sqrt{d_k}) V$ 中，$K$、$V$ 仅由各 token 自身的输入与权重 $W_K,W_V$ 决定，与解码时刻无关。因果掩码（causal mask）进一步保证位置 $t$ 不会影响位置 $t' < t$ 的 K、V 取值。该性质使 KV 缓存得以成立：一旦某个位置的 $k_i,v_i$ 被算出，便永远不变，可以一次写入、多次复用。

形式化地，记缓存为：

$$\mathcal{C}^{(\ell)} = (K^{(\ell)}_{1:t-1}, V^{(\ell)}_{1:t-1}), \quad \ell = 1,\ldots,L$$

第 $t$ 步只需要计算 $q_t^{(\ell)}, k_t^{(\ell)}, v_t^{(\ell)}$，拼接为 $K^{(\ell)}_{1:t},V^{(\ell)}_{1:t}$，与 $q_t$ 做注意力即可。

### 3. 数学定义与维度

记批大小为 $B$、头数为 $h$、每头维度为 $d_k = d_\text{model}/h$、当前已缓存长度为 $S_\text{prev}$、新增 token 数为 $S_\text{new}$。前向流程：

$$Q,K,V = X W_{QKV},\quad X \in \mathbb{R}^{B \times S_\text{new} \times d_\text{model}}$$

reshape 为 $(B,h,S_\text{new},d_k)$ 后，与缓存沿序列维度拼接：

$$K_\text{all} = \text{concat}(K_\text{prev}, K_\text{new}),\quad V_\text{all} = \text{concat}(V_\text{prev}, V_\text{new})$$

注意力打分：

$$S = \frac{Q K_\text{all}^\top}{\sqrt{d_k}} \in \mathbb{R}^{B \times h \times S_\text{new} \times (S_\text{prev}+S_\text{new})}$$

因果掩码要求 query 在绝对位置 $i_q = S_\text{prev} + i$ 时，只能关注 key 索引 $j \le i_q$。在增量解码阶段 $S_\text{new} = 1$ 时，所有键都可见，掩码退化为全 1；在预填充（prefill）阶段 $S_\text{new} > 1$ 时仍需构造 $(S_\text{new}, S_\text{prev}+S_\text{new})$ 的下三角掩码。

### 4. 关键设计

(1) 缓存张量布局通常为 $(B, h, S_\text{max}, d_k)$，提前分配最大容量并以一个 `cache_len` 指针跟踪有效长度，避免每步 `torch.cat` 引起的内存分配。

(2) 拼接维度选 head 之后的序列维度（即 $\text{dim}=2$），与注意力打分中 $K^\top$ 的最后两轴契合，可直接走 fused GEMM kernel。

(3) 因果掩码必须使用绝对位置：query 第 $i$ 个 token 的绝对位置为 $S_\text{prev}+i$，key 的绝对位置为 $0\ldots S_\text{prev}+S_\text{new}-1$。在仅缓存最后一个 token 的增量解码下，构造掩码时不能假设 $i_q = i$，否则会错误地屏蔽全部历史 token。

(4) prefill 阶段一次性计算完整 prompt 的 K、V 并写入缓存；解码阶段每步只追加一个位置。两阶段共用同一份 attention 模块，但需要根据 `cache is None` 区分行为。

### 5. 显存开销

每一层 KV cache 的大小为：

$$M_\text{kv}^{(\ell)} = 2 \cdot B \cdot S \cdot h \cdot d_k \cdot b = 2 \cdot B \cdot S \cdot d_\text{model} \cdot b$$

其中 $b$ 为单元素字节数。代入 $B = 1$、$S = 4096$、$d_\text{model} = 4096$、$L = 32$、FP16（$b = 2\,\text{B}$）：

$$M_\text{kv} = 2 \cdot 1 \cdot 4096 \cdot 4096 \cdot 2 \cdot 32 \approx 2.15 \times 10^9\,\text{B} \approx 2.0\,\text{GB}$$

将 $B$ 扩大到 16，KV cache 上升至约 $32\,\text{GB}$，在 70B 规模模型上常常超过模型权重本身，是推理服务吞吐量的主要约束。

### 6. 推理工程化

(1) PagedAttention（vLLM）将 KV cache 划分为固定大小的 block，由块表（block table）做逻辑到物理地址的映射，使变长批次的显存碎片显著降低；论文为 [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)。

(2) Multi-Query Attention 与 Grouped-Query Attention 通过让多个 query head 共享同一组 K、V head，将缓存里 $h$ 直接缩减为 1 或 $h/g$，显存按比例下降。

(3) KV cache 量化把缓存以 INT8 甚至 INT4 形式存储，再在打分时反量化，可把 $b$ 从 2 降到 1 或 0.5。

### 7. 与相关推理优化的对比

| 技术 | 减少的开销 | 主要副作用 |
|---|---|---|
| KV cache | 重复前向计算 | 显存随 $S$ 线性增长 |
| MQA / GQA | KV cache、KV 投影 | 表达力略降 |
| Speculative Decoding | 串行 token 数 | 需要额外草稿模型 |
| Flash Attention | 注意力中间显存 | 不直接减少 KV cache |
| PagedAttention | 显存碎片 | 实现复杂度上升 |

### 8. 实现要点

(1) 在 prefill 阶段必须返回完整的 $(K, V)$ 而不是仅最后一步，否则后续增量解码会丢失前缀键值。

(2) 注意 query 与 key 序列长度不一致：score 维度为 $(B,h,S_\text{new}, S_\text{prev}+S_\text{new})$，调用 `softmax` 时应作用在最后一维，而不是 $S_\text{new}$ 维。

(3) 数值一致性测试应保证「一次性 prefill 整段」与「逐 token 增量解码」得到相同的 logits；若不一致，多半是掩码绝对位置错位或 RoPE 位置编码未使用全局偏移。

(4) 引入 dropout 时，KV cache 仅在训练阶段失效；推理时建议确保 dropout 概率为 0，否则会破坏缓存的数值复用。

### 9. 主要扩展方向

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) 在已有多头权重上将 $h$ 个 K、V 头聚合为 $g$ 组，可零成本迁移自旧 checkpoint。
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) 提出按页管理 KV cache 的服务侧框架。
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/abs/2306.14048) 在解码过程中动态淘汰对未来贡献最小的历史 token，使有效缓存长度受限。
- [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) 保留少量起始 token 作为 attention sink，再加滚动窗口，使生成长度近似无限制。

KV cache 是当前 LLM 推理框架的基石；后续大多数推理优化（PagedAttention、speculative decoding、量化 KV）都建立在它之上。

---

## 50. KL 惩罚（RLHF）

- 难度：EASY
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/kl-penalty

### 题目描述

实现 RLHF 中的 KL 惩罚奖励修正。

在 RLHF 训练中，需要在奖励信号中减去策略模型与参考模型之间的 KL 散度惩罚，防止策略偏离参考模型太远。

**签名:** `kl_penalized_reward(rewards, logprobs, ref_logprobs, kl_coef=0.1) -> Tensor`

**参数:**
- `rewards` — 原始奖励 (B,)
- `logprobs` — 策略模型的 log 概率 (B,)
- `ref_logprobs` — 参考模型的 log 概率 (B,)
- `kl_coef` — KL 惩罚系数

**返回:** 修正后的奖励 (B,)

**约束:**
- `kl = logprobs - ref_logprobs`（per-token KL 近似）
- `penalized_reward = reward - kl_coef * kl`

**示例:**

```python
import torch

rewards = torch.tensor([1.0, 2.0, 0.5])
logprobs = torch.tensor([-1.0, -2.0, -1.5])
ref_logprobs = torch.tensor([-1.2, -1.8, -1.5])
result = kl_penalized_reward(rewards, logprobs, ref_logprobs, kl_coef=0.1)
# kl = [0.2, -0.2, 0.0]
# result = [1.0 - 0.02, 2.0 + 0.02, 0.5 - 0.0] = [0.98, 2.02, 0.5]
```

**测试样例格式：**

```input-schema
rewards | torch.Tensor | 原始奖励
logprobs | torch.Tensor | 当前 policy 的 log-prob
ref_logprobs | torch.Tensor | reference 模型的 log-prob
```

```output-schema
adjusted_rewards | torch.Tensor | 形状同 rewards；rewards - kl_coef·KL
```

### 知识解析

## KL 惩罚（KL Penalty）在 RLHF 中的作用

### 1. 提出背景

RLHF 训练中，策略模型 $\pi_\theta$ 通过 PPO 等算法最大化奖励 $r_\phi(x, y)$。但奖励模型 $r_\phi$ 由有限的偏好数据训练得到，存在「分布外失效」与「reward hacking」两大风险：策略可能学会输出某些利用奖励模型缺陷的回答（无意义重复、特定 token 模式）以骗取高分，而这类输出在人类视角下显然劣质。

[Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593) 首次在 RLHF 框架内引入 KL penalty：将策略模型与参考模型 $\pi_\text{ref}$（通常为 SFT 后模型）之间的 KL 散度作为正则项，强制策略不偏离 $\pi_\text{ref}$ 太远。这一思想后来成为 RLHF 的标准组件。

形式化目标：

$$\max_\theta \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta}\!\left[r_\phi(x, y) - \beta\cdot \text{KL}(\pi_\theta(\cdot|x)\|\pi_\text{ref}(\cdot|x))\right]$$

### 2. 核心思想

KL 散度衡量策略相对参考策略的「漂移」：

$$\text{KL}(\pi_\theta\|\pi_\text{ref}) = \mathbb{E}_{y\sim\pi_\theta}\!\left[\log\pi_\theta(y|x) - \log\pi_\text{ref}(y|x)\right]$$

KL penalty 的作用相当于一个「锚」——奖励模型把策略往「高分区」拉，KL 项把策略往参考区拉，二者平衡决定最终策略。当 $\beta \to \infty$ 时策略完全等同于 $\pi_\text{ref}$（无更新）；当 $\beta \to 0$ 时退化为纯奖励最大化（容易 reward hacking）。

### 3. 数学定义与逐 token 近似

完整 KL penalty 需对策略 $\pi_\theta$ 输出分布做完整期望，但在自回归语言模型中实现成本高。实际工程使用 **per-token KL 近似**：在采样轨迹的每个 token 位置上，将差值 $\log\pi_\theta(y_t|s_t) - \log\pi_\text{ref}(y_t|s_t)$ 直接作为 KL 的样本估计。

参考实现的接口处理「轨迹级奖励 + 逐 token KL」的简化：

$$\text{kl}_i = \text{logprob}_i - \text{ref\_logprob}_i$$

$$r^\text{pen}_i = r_i - \beta\cdot \text{kl}_i$$

返回修正后的奖励向量 $(B,)$。在 RLHF pipeline 中，该 $r^\text{pen}$ 取代原始奖励送入 PPO 的 advantage 计算。

注：上式给出的是 $\text{KL}$ 的「样本估计」而非真值。OpenAI 等工程实现采用 $k_3 = (\pi_\text{ref}/\pi_\theta - 1) - \log(\pi_\text{ref}/\pi_\theta)$ 这一无偏低方差估计；最简单的 $\log\pi_\theta - \log\pi_\text{ref}$ 估计仍是当前主流实现。

### 4. 关键设计

**(1) 系数 $\beta$ 的选择。** $\beta$ 直接控制策略漂移幅度。InstructGPT 使用 $\beta = 0.02$；多数开源 RLHF 实现取 $\beta \in [0.01, 0.2]$。$\beta$ 过小时策略会被奖励模型主导（reward hacking）；$\beta$ 过大时策略几乎不动（无对齐效果）。可视化指标：训练过程中 $\mathbb{E}[\text{KL}]$ 通常稳定在 $1$–$10$ 之间。

**(2) Adaptive KL Control。** [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593) 提出动态调整 $\beta$：

$$\beta_{t+1} = \beta_t\cdot \left(1 + K\cdot \frac{\text{KL}_t - \text{KL}^\star}{\text{KL}^\star}\right)$$

当实际 KL 超过目标 $\text{KL}^\star$ 时增大 $\beta$，反之减小。该机制让训练稳定地保持在某一漂移幅度。

**(3) 参考模型的选择。** $\pi_\text{ref}$ 通常取 SFT 后的模型而非纯预训练模型，因为 SFT 已让模型具备基础指令跟随能力，KL 锚定 SFT 模型可以避免「丢失指令格式」。冻结参考模型，仅作为 logp 提供者。

**(4) KL 在奖励层 vs 损失层。** 两种实现路径：
- **在奖励中扣减**（本题给出的形式）：$r^\text{pen} = r - \beta\cdot \text{kl}$，再走标准 PPO；
- **作为损失的额外项**：$\mathcal{L} = \mathcal{L}_\text{PPO} + \beta\cdot \text{kl}$。

第一种实现更通用，可与任何 RL 算法解耦；第二种实现简单，但梯度信号路径不同。

### 5. 与 DPO 隐式 KL 的对比

DPO 推导显示，最优策略形式为 $\pi^\star(y|x) \propto \pi_\text{ref}(y|x)\exp(r/\beta)$，等价于「奖励最大化 + KL penalty」的解。DPO 的损失隐式包含 KL 项（通过 $\log(\pi/\pi_\text{ref})$ 形式），无需显式实现。换言之：**PPO 显式扣 KL，DPO 隐式扣 KL**。

| 形式 | KL 实现 | 是否需 reference model |
|---|---|---|
| PPO + KL penalty | 显式 | 是 |
| DPO | 隐式（损失中包含） | 是 |
| ORPO | 完全省略 | 否 |
| SimPO | 长度归一化替代 | 否 |

### 6. 复杂度与显存

引入 KL penalty 需要在每次前向同时跑 $\pi_\theta$ 与 $\pi_\text{ref}$。以 7B fp16 计算：

$$M_\text{KL} = 2 \times 7 \times 10^9 \times 2\,\text{B} = 28\,\text{GB}$$

显存外，参考模型每个 batch 多一次前向，FLOPs 翻倍。工程优化常见做法：
1. 参考模型量化到 8-bit；
2. 离线计算 $\log\pi_\text{ref}$ 并缓存（适用于固定 prompt 集合）；
3. 在小批量上抽样估计 KL 而非每个 token 都算。

### 7. 与替代正则的对比

| 正则形式 | 性质 |
|---|---|
| KL penalty $\text{KL}(\pi\|\pi_\text{ref})$ | 对策略「拉远 $\pi_\text{ref}$」严惩，对「靠近 $\pi_\text{ref}$」无惩罚 |
| Reverse KL $\text{KL}(\pi_\text{ref}\|\pi)$ | mode covering，鼓励策略覆盖参考分布所有 mode |
| L2 权重正则 | 对参数空间，不直接对应分布距离 |
| Hinge KL | 仅当 KL > 阈值时罚，否则零 |

RLHF 默认使用 forward KL（即 $\text{KL}(\pi\|\pi_\text{ref})$），因为它具备 mode seeking 特性，与「策略学一个好回答」的目标契合。

### 8. 实现要点

(1) `logprobs` 与 `ref_logprobs` 须在同一 token 位置、同一 prompt 上对齐，padding token 必须 mask 掉，否则 KL 会被噪声主导。

(2) 数值稳定性：$\log\pi - \log\pi_\text{ref}$ 在极端情况下（一方接近 0 概率）数值可能很大，建议 clip 到 $\pm 20$ 之间。

(3) Per-token KL 是有偏估计，但工程上足够好；如需无偏估计，使用 $k_3$ 形式：$k_3 = \exp(\Delta) - 1 - \Delta$，$\Delta = \log\pi_\text{ref} - \log\pi$。

(4) KL penalty 与 advantage 不应叠加 detach。参考实现里 $\text{kl}$ 通过 logprobs 流回策略梯度，是希望策略学到「降低 KL」的方向。

(5) 当 KL 值长期偏大（如 $> 50$）通常表示训练崩塌，应立即降低学习率或增大 $\beta$；KL 长期为 $0$ 则表示策略未更新，可能是奖励信号过弱。

### 9. 主要扩展方向

- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)：KL penalty 在语言模型对齐中的首次系统使用，提出 adaptive KL。
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)：InstructGPT 的标准 KL penalty 配置。
- [Constrained Policy Optimization](https://arxiv.org/abs/1705.10528)：将 KL penalty 推广为更一般的安全约束。
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)：消除参考模型，从而消除 KL 项。
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691)：用 odds ratio 替代 KL，简化训练。

KL penalty 是 RLHF 工程化的「安全锁」，理解它的设计、估计与超参数控制是构建可控对齐 pipeline 的前提。


---

## 51. KL 散度

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/kl-divergence

### 题目描述

实现 KL 散度损失。

**签名:** `kl_divergence(p_logits, q_logits) -> Tensor`

**参数:**
- `p_logits` — 目标分布 logits (B, C)
- `q_logits` — 预测分布 logits (B, C)

**返回:** 批次平均 KL 散度

**约束:**
- KL(P||Q) = sum(P * log(P/Q))
- 输入为 logits，需先转为概率

**示例:**

```python
import torch

p_logits = torch.tensor([[2.0, 1.0, 0.0]])
q_logits = torch.tensor([[2.0, 1.0, 0.0]])

kl = kl_divergence(p_logits, q_logits)
# kl ≈ 0.0（相同分布 KL 散度为 0）
```

**测试样例格式：**

```input-schema
p_logits | torch.Tensor | 参数 p_logits
q_logits | torch.Tensor | 参数 q_logits
```

```output-schema
kl | torch.Tensor | 标量 KL 散度；KL(p ‖ q)
```

### 知识解析

## KL 散度

### 1. 提出背景

衡量两个概率分布 $P$、$Q$ 的差异是机器学习中的基础问题。常见场景：

- **知识蒸馏：** 学生模型输出 $Q$ 应贴近教师模型输出 $P$。
- **变分推断 / VAE：** 后验近似 $Q(z|x)$ 应贴近先验 $P(z)$。
- **RLHF：** policy $\pi$ 应贴近参考模型 $\pi_\text{ref}$，避免过度偏离基础分布。
- **校准评估：** 模型预测分布与真实经验分布的距离。

KL 散度（Kullback-Leibler divergence）为这类问题提供了一个具有信息论基础的度量，定义在所有"绝对连续"的分布对上。

### 2. 核心思想

KL 散度衡量"用 $Q$ 编码来自 $P$ 的样本"相对"用 $P$ 自身编码"所多付出的平均位数：

$$D_\text{KL}(P \| Q) = \mathbb{E}_{x \sim P}\Big[\log\frac{P(x)}{Q(x)}\Big] = \sum_x P(x)\log\frac{P(x)}{Q(x)}$$

核心性质：

- **非负性：** $D_\text{KL}(P \| Q) \ge 0$，由 Jensen 不等式可证；当且仅当 $P = Q$ 时取 $0$。
- **非对称：** $D_\text{KL}(P \| Q) \ne D_\text{KL}(Q \| P)$，因此不是严格意义上的距离。
- **支撑要求：** 若存在 $x$ 使 $P(x) > 0$ 但 $Q(x) = 0$，$D_\text{KL}(P \| Q) = \infty$。

### 3. 数学定义

离散分布形式：

$$D_\text{KL}(P \| Q) = \sum_x P(x)\big(\log P(x) - \log Q(x)\big)$$

连续分布形式：

$$D_\text{KL}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$$

给定两个 logits $z^P, z^Q \in \mathbb{R}^{B \times C}$，对应分布：

$$P_{i,c} = \frac{\exp(z^P_{i,c})}{\sum_{c'}\exp(z^P_{i,c'})},\quad Q_{i,c} = \frac{\exp(z^Q_{i,c})}{\sum_{c'}\exp(z^Q_{i,c'})}$$

batch 平均 KL：

$$\mathcal{L}_\text{KL} = \frac{1}{B}\sum_{i=1}^{B}\sum_{c=0}^{C-1} P_{i,c}\big(\log P_{i,c} - \log Q_{i,c}\big)$$

复杂度 $O(BC)$（两次 log-softmax + 一次乘加）。

### 4. 关键设计

**(1) 与交叉熵的关系。**

$$D_\text{KL}(P \| Q) = H(P, Q) - H(P)$$

其中 $H(P, Q) = -\sum_x P(x)\log Q(x)$ 为交叉熵，$H(P) = -\sum_x P(x)\log P(x)$ 为 $P$ 的熵。当 $P$ 固定时（如 one-hot 标签），最小化 $D_\text{KL}$ 等价于最小化交叉熵。这一关系解释了为何分类训练使用 CE 而非 KL：二者只差一个常数 $H(P)$。

**(2) 非对称性的工程意义。**

- $D_\text{KL}(P \| Q)$（forward KL）：penalize $Q$ 在 $P$ 高概率区域的低估，倾向"mode-covering"。
- $D_\text{KL}(Q \| P)$（reverse KL）：penalize $Q$ 在 $P$ 低概率区域的高估，倾向"mode-seeking"。

VAE 使用 reverse KL（$D_\text{KL}(q_\phi(z|x) \| p(z))$），鼓励近似后验聚焦于先验的某个模式；RLHF 使用 reverse KL（$D_\text{KL}(\pi \| \pi_\text{ref})$），避免 policy 探索 reference 不支持的区域。

**(3) 数值稳定实现。** 不要先 softmax 再 log，应直接 log-softmax：

$$\log P_{i,c} = z^P_{i,c} - \text{LSE}(z^P_i),\quad \log Q_{i,c} = z^Q_{i,c} - \text{LSE}(z^Q_i)$$

然后

$$\sum_c P_{i,c}(\log P_{i,c} - \log Q_{i,c}) = \sum_c \exp(\log P_{i,c}) \cdot (\log P_{i,c} - \log Q_{i,c})$$

避免 softmax 的中间精度损失。

**(4) 散度族中的位置。** KL 是 $\alpha$-散度家族在 $\alpha = 1$ 时的特殊形式；Jensen-Shannon 散度 $D_\text{JS}(P, Q) = \frac{1}{2}D_\text{KL}(P \| M) + \frac{1}{2}D_\text{KL}(Q \| M)$（$M = (P+Q)/2$）是其对称化版本，常用于 GAN 训练。

### 5. 应用场景

**(1) 知识蒸馏。** [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) 用温度软化教师 softmax，学生最小化与教师的 KL：

$$\mathcal{L}_\text{KD} = T^2 \cdot D_\text{KL}(\text{softmax}(z^T / T) \| \text{softmax}(z^S / T))$$

$T^2$ 用于补偿温度对梯度的影响。

**(2) VAE 的 ELBO。** $\log p(x) \ge \mathbb{E}_{q(z|x)}[\log p(x|z)] - D_\text{KL}(q(z|x) \| p(z))$，KL 项强制后验近似贴近先验，避免 $z$ 携带过多信息。

**(3) RLHF / DPO。** 由 [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（InstructGPT）引入，PPO 的奖励中加入 $-\beta D_\text{KL}(\pi \| \pi_\text{ref})$ 项，防止 policy 偏离过远导致语言能力退化。DPO 通过对数比将 KL 隐式编码到分类损失中。

### 6. 实现要点

(1) `torch.log_softmax` 与 `torch.softmax` 在前向数值上独立计算（PyTorch 内部各自优化），不要写 `softmax(...).log()`。

(2) PyTorch `F.kl_div(log_q, p, reduction='batchmean')` 计算 $D_\text{KL}(P \| Q)$，第一个参数是 $\log Q$（注意是 $Q$ 不是 $P$），第二个参数是 $P$ 的概率。这一签名易混淆，建议手写以避免方向错误。

(3) `reduction='batchmean'` 才与数学定义一致；默认 `mean` 在 PyTorch 0.x 中错误地按元素数取均值，已废弃。

(4) RLHF 中常用 sample-based KL 估计：$\hat{D}_\text{KL} = \mathbb{E}_{x \sim Q}[\log Q(x) - \log P(x)]$，方差较大；改进版 $\hat{D}_\text{KL} = \mathbb{E}_{x \sim Q}[r - 1 - \log r]$（$r = P(x)/Q(x)$）方差更低（[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) 给出）。

(5) 当 $Q$ 是模型输出、$P$ 是教师或参考分布时，$P$ 通常被 detach 以避免梯度回流。

### 7. 与相关度量对比

| 度量 | 对称 | 度量公理 | 典型应用 |
|---|---|---|---|
| KL Divergence | 否 | 不满足三角不等式 | 蒸馏、VAE、RLHF |
| Jensen-Shannon | 是 | $\sqrt{D_\text{JS}}$ 是度量 | GAN |
| Wasserstein | 是 | 是真度量 | WGAN |
| Cross-Entropy | 否 | 非度量 | 分类训练 |

### 8. 主要扩展方向

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)：温度软化蒸馏的原始工作。
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)：VAE 的 KL 正则化项。
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)：把 KL 约束隐式编码到偏好分类损失，绕过 PPO。
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization](https://arxiv.org/abs/1606.00709)：把 KL 推广至 $f$-divergence 家族用于生成建模。


---

## 52. INT8 Quantized Linear

- 难度：HARD
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/int8-quantization

### 题目描述

实现 INT8 逐通道权重量化线性层。

量化将 float32 权重转换为 int8 并使用逐通道缩放，将模型大小减少 4 倍同时保持精度。

**签名:** `Int8Linear(weight, bias=None)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (*, in_features)

**返回:** 使用反量化权重的线性输出

**约束:**
- 逐通道缩放：`abs(weight).max(dim=1) / 127`
- 量化：`round(weight/scale).clamp(-128, 127).to(int8)`
- weight_int8 和 scale 存储为 buffer 而非 parameter

**示例:**

```python
import torch, torch.nn as nn
w = torch.randn(32, 16)
q = Int8Linear(w)
```

**测试样例格式：**

```input-schema
w | torch.Tensor | 待量化的权重张量
```

```output-schema
quantized | nn.Module | Int8Linear 层（含 int8 weight + scale），forward 时反量化
```

### 知识解析

## INT8 权重量化：从 FP16 到 8 位整数

### 1. 提出背景

LLM 推理瓶颈通常不在算力而在显存带宽。一个 70B 模型以 FP16 存储需要：

$$M_\text{fp16} = 7 \times 10^{10} \cdot 2\,\text{B} = 140\,\text{GB}$$

单张 80 GB 显卡难以承载完整权重。即使分卡部署，每次 GEMM 都需要把 FP16 权重从显存搬到 SM，带宽占用极高。INT8 量化的目标是把权重精度从 16 位压到 8 位，把存储与带宽减半，同时保持模型在零样本任务上的准确率几乎不下降。

形式化地，对权重 $W \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$，希望找到量化函数 $Q$ 与反量化函数 $D$：

$$\hat W = D(Q(W)),\qquad \|W - \hat W\|_F \;\text{尽可能小}$$

并使下游任务损失 $\mathcal{L}(\hat W) - \mathcal{L}(W)$ 控制在可接受范围。

### 2. 核心思想

均匀对称量化将一段连续区间 $[-\Delta, \Delta]$ 等分为 $256$ 个桶，每个桶用一个 INT8 值代表。对每个权重行（per-channel）单独计算缩放因子：

$$\text{scale}_i = \frac{\max_j |W_{ij}|}{127}$$

量化与反量化定义为：

$$Q(W_{ij}) = \text{round}\!\left(\frac{W_{ij}}{\text{scale}_i}\right) \in [-127,127],\qquad D(W^\text{int8}_{ij}) = W^\text{int8}_{ij} \cdot \text{scale}_i$$

[LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) 指出 LLM 激活中存在「异常值（outlier features）」，少数列上的激活幅度可达常态的 $10^2$ 倍。这些列若强行量化将引入巨大误差，于是混合精度方案在 LLM.int8() 中保留这些列以 FP16 计算，其余列走 INT8，从而在 OPT-175B 上获得无损量化结果。

### 3. 数学定义

INT8 线性层的前向：

$$y = D(Q(W)) \cdot x + b = (W^\text{int8} \cdot \text{scale}^\top) x + b$$

在硬件实现上，更高效的写法是把 scale 与 $x$ 解耦：

$$y_i = \text{scale}_i \cdot \sum_j W^\text{int8}_{ij} \, x_j + b_i$$

INT8 累加器以 INT32 形式累计内积，最后再乘上 FP16 的 $\text{scale}_i$ 转回浮点。复杂度仍为 $O(d_\text{out} d_\text{in})$，但显存带宽与权重存储均下降 $50\%$。

### 4. 关键设计

(1) **per-channel vs per-tensor**。若整张权重共享一个 scale，$\max|W|$ 由少数极端值主导，量化分辨率会被浪费在大数值上。按输出通道（行）分别取 $\text{scale}_i$ 后，每个通道的动态范围被独立利用，重构误差显著降低。

(2) **对称 vs 非对称**。LLM 权重分布大致以零为中心，对称量化（零点为 0）与非对称量化（含 zero point）精度差异小，但前者避免了在每次矩阵乘中加 zero point 偏置项，硬件实现更简单。

(3) **激活量化策略**。仅量化权重的方案称为 weight-only quantization，激活仍按 FP16 计算，主要收益来自显存带宽；激活也量化（W8A8）则能复用 INT8 Tensor Core，吞吐进一步翻倍，但对激活分布敏感，需要校准集。

(4) **buffer 而非 parameter**。INT8 权重不需要梯度，应以 `register_buffer` 形式持久化，避免被优化器误认为可训练张量。scale 同理。

### 5. 显存与带宽收益

以单个 $d_\text{out} = d_\text{in} = 4096$ 的线性层为例：

$$M_\text{fp16} = 4096^2 \cdot 2 = 3.36 \times 10^7\,\text{B} \approx 32\,\text{MB}$$

$$M_\text{int8} = 4096^2 \cdot 1 + 4096 \cdot 2 \approx 1.68 \times 10^7\,\text{B} \approx 16\,\text{MB}$$

压缩比约为 $\times 2.0$。在 70B 规模模型上，全部权重从 $140\,\text{GB}$ 压至约 $70\,\text{GB}$，使两张 40 GB 显卡或一张 80 GB 显卡即可承载。带宽节省与延迟下降比例接近一致。

### 6. 推理流程

(1) 准备阶段：扫描每个线性层的权重，计算 $\text{scale}_i = \max_j |W_{ij}| / 127$，将 $W$ 量化为 INT8 并连同 scale 写入 buffer。

(2) 前向阶段：把 $W^\text{int8}$ 与 $x$ 喂给 INT8 GEMM kernel，得到 INT32 输出，再乘 $\text{scale}_i$ 转回 FP16/FP32 并加 bias。

(3) 数值一致性检查：相对于 FP16，INT8 的端到端 perplexity 提升通常 $< 0.1$，可作为部署前的回归指标。

### 7. 与其它量化方案的对比

| 方案 | 权重精度 | 激活精度 | 是否需校准 | 典型困惑度损失 |
|---|---|---|---|---|
| FP16 baseline | 16 bit | 16 bit | — | 0 |
| W8 weight-only | 8 bit | 16 bit | 否 | < 0.05 |
| W8A8 (SmoothQuant) | 8 bit | 8 bit | 是 | < 0.10 |
| W4A16 (GPTQ) | 4 bit | 16 bit | 是 | < 0.30 |
| W4A16 (AWQ) | 4 bit | 16 bit | 是 | < 0.20 |
| NF4 (QLoRA) | 4 bit | 16 bit | 否 | < 0.40 |

### 8. 实现要点

(1) `round` 后必须 `clamp(-127, 127)`：在浮点边界附近，`round(127.5) = 128` 会越界 INT8 表示范围。

(2) scale 应使用 `weight.abs().amax(dim=1, keepdim=True)` 按行求最大，而非整张张量；否则退化为 per-tensor 量化。

(3) 反量化乘 scale 时应保持广播维度正确，scale 维度应能与 `(d_out, d_in)` 的第 0 维对齐。

(4) bias 不量化：bias 维度为 $d_\text{out}$，体量微小，量化引入误差远大于收益。

(5) 推理时若需 fused kernel（如 bitsandbytes、Marlin），应直接使用框架提供的 `Int8Params`、`Linear8bitLt`，不要自行重组数据布局。

### 9. 主要扩展方向

- [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) 通过把激活的异常值幅度迁移到权重上，使 W8A8 成为可能。
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) 基于二阶信息逐列求解最优量化，将权重压至 3 bit 至 4 bit。
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) 仅保护激活幅度大的权重通道，使 4-bit 模型困惑度逼近 FP16。
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) 在 NF4 量化的基座上挂 LoRA，实现 65B 模型单卡训练。

INT8 量化是 LLM 推理量化的入门方案，也是 SmoothQuant、GPTQ、AWQ 等更激进方案的基础。

---

## 53. 图文匹配打分

- 难度：EASY
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/image-text-matching

### 题目描述

实现图文匹配打分函数。

给定图像和文本的嵌入向量，计算它们之间的匹配分数。

**签名:** `itm_score(image_embeds, text_embeds) -> Tensor`

**参数:**
- `image_embeds` — 图像嵌入 (B, D)
- `text_embeds` — 文本嵌入 (B, D)

**返回:** 匹配分数 (B,)，范围 [0, 1]

**约束:**
- 先 L2 归一化再计算余弦相似度
- 使用 sigmoid 映射到 [0, 1]

**示例:**

```python
import torch

img = torch.randn(4, 256)
txt = torch.randn(4, 256)
scores = itm_score(img, txt)
# scores.shape = (4,), 值在 [0, 1] 之间
```

**测试样例格式：**

```input-schema
image_embeds | torch.Tensor | 图像 embedding
text_embeds | torch.Tensor | 文本 embedding
```

```output-schema
scores | torch.Tensor | 配对得分，形状 (B,)；sigmoid(cosine_sim)
```

### 知识解析

## 图文匹配打分（Image-Text Matching, ITM）

### 1. 提出背景

视觉-语言任务通常需要判断一对「图像 + 文本」是否在语义上对应，例如：图文检索系统的相关性排序、训练数据清洗中的图文对齐过滤、生成式模型的输出质量评估。形式化目标：给定图像嵌入 $\mathbf{v} \in \mathbb{R}^D$ 与文本嵌入 $\mathbf{t} \in \mathbb{R}^D$，输出一个标量分数 $s(\mathbf{v}, \mathbf{t}) \in [0, 1]$，越高表示越匹配。

最早的多模态预训练模型（VisualBERT、UNITER、ViLBERT 等）将 ITM 作为一个二分类预训练任务：对每个正样本对 $(\mathbf{v}, \mathbf{t})$ 随机替换文本（或图像）构造负样本，训练一个分类头预测「是否匹配」。CLIP 时代后，ITM 演化为「在共享空间内计算相似度」的简洁形式，本节讨论的便是后者。

### 2. 核心思想

假设图像编码器 $f_v$ 与文本编码器 $f_t$ 已将两种模态映射到同一向量空间 $\mathbb{R}^D$。匹配分数定义为：

$$s(\mathbf{v}, \mathbf{t}) = \sigma\!\left(\cos\theta(\mathbf{v}, \mathbf{t})\right)$$

其中 $\cos\theta$ 为余弦相似度，$\sigma$ 为 sigmoid。该形式的关键设计：

1. **L2 归一化**：消除模长差异，让分数只反映方向（语义）相似性；
2. **余弦相似度**：自然落在 $[-1, 1]$；
3. **sigmoid 映射**：将得分压缩到 $[0, 1]$，便于做阈值判断与概率解读。

[ALBEF: Align Before Fuse](https://arxiv.org/abs/2107.07651) 等工作在更复杂的设定下使用多阶段 ITM（先用 contrastive 粗对齐，再用 cross-attention + 分类头精细判别），但「sigmoid(cosine)」这一形式在轻量推理、检索打分中最为通用。

### 3. 数学定义

记输入张量 $V, T \in \mathbb{R}^{B \times D}$。逐元素归一化：

$$\hat V = \frac{V}{\|V\|_2},\quad \hat T = \frac{T}{\|T\|_2}$$

逐对余弦相似度（沿最后一维内积）：

$$\cos_i = \sum_{d=1}^{D}\hat V_{i,d}\,\hat T_{i,d} \in [-1, 1]$$

最终分数：

$$s_i = \sigma(\cos_i) = \frac{1}{1 + e^{-\cos_i}} \in [\sigma(-1), \sigma(1)] = [0.269, 0.731]$$

注意：sigmoid 的输入是 $[-1, 1]$ 而非 $[-\infty, \infty]$，因此输出范围被压在 $[0.269, 0.731]$ 之间；若需要更陡峭的判别，应在 sigmoid 之前乘以温度系数 $1/\tau$，参考实现的接口未引入该项。

### 4. 关键设计

**(1) L2 归一化的必要性。** 不归一化的内积 $\mathbf{v}\cdot \mathbf{t}$ 受 $\|\mathbf{v}\|, \|\mathbf{t}\|$ 影响极大。某些图像编码器（如未微调的 CLIP image tower）输出范数可能差到 10 倍以上，未归一化的相似度便完全由范数支配。归一化后，分数与模态内的「绝对激活强度」无关，只与方向有关。

**(2) sigmoid 选择的语义。** 余弦相似度本身已是有界标量，套 sigmoid 的作用主要是「转化为概率视角」。在二分类训练（pair classification）中可直接配合 BCE 损失；但若用作检索排序，sigmoid 严格单调，并不改变 ranking 顺序，因此可以省略。

**(3) batch 内推断方向。** 参考实现是「逐对打分」（$i$-th 图像与 $i$-th 文本配对），返回形状 $(B,)$。对全 batch 检索打分则需 $\hat V \hat T^\top$，返回形状 $(B, B)$ 的相似度矩阵，对应 CLIP loss 中的 logits 矩阵。

**(4) 温度系数的等价形式。** CLIP 在 logits 上乘 $1/\tau \approx 100$，使 softmax 更尖锐；ITM 二分类打分若需类似效果，可在 sigmoid 前乘 $k$：$\sigma(k\cdot\cos\theta)$。$k$ 通常作为可学习参数初始化为 $1$ 或 $10$。

### 5. 计算复杂度与显存

逐对打分复杂度 $O(B D)$，是多模态推理中最廉价的操作之一。以 $B = 1024$、$D = 768$ 为例：FLOPs $\approx B D = 7.86 \times 10^5$，相比 ViT-B 单次前向 $\sim 10^{10}$ FLOPs 微不足道。

显存方面，归一化操作 inplace 写入即可；中间张量仅 $(B, D)$ 与 $(B,)$，单精度下不超过几 MB。

### 6. 推理与部署考虑

ITM 通常作为多模态系统的最后一个轻量化模块，在以下场景使用：

- **图文检索（zero-shot retrieval）**：先离线计算图像库的 $\hat V$，查询时只算 $\hat T$ 与点积即可，是 milvus、faiss 等向量数据库的典型负载。
- **数据集清洗**：对 LAION 等海量爬虫数据，用 ITM 阈值（如 $s > 0.3$）过滤掉对齐质量差的样本。
- **生成结果评估**：对扩散模型生成图与 prompt 计算 CLIP score，是 FID 之外的标准指标。

### 7. 与变体形式的对比

| 形式 | 输出范围 | 适用 |
|---|---|---|
| 原始内积 $\mathbf{v}\cdot\mathbf{t}$ | $\mathbb{R}$ | 模长信息有意义时 |
| 余弦 $\cos\theta$ | $[-1, 1]$ | 一般排序 |
| sigmoid(cosine) | $[0.27, 0.73]$ | 二分类阈值 |
| sigmoid($k\cos\theta$) | $[0, 1]$ 可调 | 训练分类头 |
| softmax(logits) | $[0, 1]$ 多类 | CLIP 检索 |
| cross-attn + MLP head | $[0, 1]$ | 高精度 ITM（ALBEF） |

### 8. 实现要点

(1) `F.cosine_similarity` 内部已经做 L2 归一化，再次 normalize 是冗余操作但不影响数值；为了清晰，工程代码常显式调用 `F.normalize` 再点积。

(2) 处理零向量：若 $\|\mathbf{v}\| = 0$，cosine 未定义。`F.cosine_similarity` 默认会在分母加 `eps = 1e-8` 防止除零，结果会被推向 $0$。

(3) 半精度下 $\hat V$ 的范数偏差可能达 $10^{-3}$，对最终分数影响 $\sim 10^{-4}$，对单次排序无影响；批量比较时建议在 fp32 下做归一化。

(4) 若图像编码器与文本编码器训练时未对齐到同一空间（例如分别用单模态预训练），「sigmoid(cosine)」会给出几乎所有样本都接近 $0.5$ 的退化分数；必须先做对比学习对齐，再用 ITM 推断。

(5) 在检索系统中，相似度矩阵可保留 top-k 结果。注意 sigmoid 严格单调，对 top-k 排序无影响，因此线上服务通常直接存余弦相似度，无需 sigmoid 后处理。

### 9. 主要扩展方向

- [ALBEF: Align Before Fuse: Vision and Language Representation Learning with Momentum Distillation](https://arxiv.org/abs/2107.07651)：将 ITM 与对比损失联合训练，引入 hard negative mining。
- [VLP Survey](https://arxiv.org/abs/2202.09061)：系统综述视觉-语言预训练目标，ITM 在其中作为标准辅助任务。
- [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)：将 ITM 作为「难例聚焦」的精细对齐任务。
- [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)：直接以 sigmoid + BCE 替代 CLIP 的 softmax，与 ITM 同源。
- [LiT: Locked-image Tuning](https://arxiv.org/abs/2111.07991)：冻结图像编码器仅训练文本端，加速 ITM 对齐。

图文匹配是连接图像理解与语言理解的最小化接口，几乎所有多模态系统都内置此功能的某种变体。


---

## 54. GRPO (Group Relative Policy Optimization) Loss

- 难度：HARD
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/grpo-loss

### 题目描述

实现 GRPO（组相对策略优化）损失。

GRPO 在每个提示组内归一化奖励以计算优势值，然后使用这些组相对优势优化策略。

**签名:** `grpo_loss(logps, rewards, group_ids, eps=1e-5) -> Tensor`

**参数:**
- `logps` — 策略对数概率 (B,)
- `rewards` — 标量奖励 (B,)
- `group_ids` — 整数组标识符 (B,)
- `eps` — 数值稳定性的 epsilon

**返回:** 标量损失

**约束:**
- 组内 z-score 归一化：`A_i = (r_i - mean_g) / (std_g + eps)`
- 优势值必须 detach（梯度仅通过 logps 流动）
- 损失 = `-mean(A_i * logps_i)`

**示例:**

```python
import torch
from torch import Tensor
logps = torch.randn(6, requires_grad=True)
rewards = torch.randn(6)
group_ids = torch.tensor([0, 0, 0, 1, 1, 1])
loss = grpo_loss(logps, rewards, group_ids)
```

**测试样例格式：**

```input-schema
logps | list | 参数 logps
rewards | list | 参数 rewards
group_ids | list | 参数 group_ids
```

```output-schema
loss | torch.Tensor | 标量 GRPO 损失；按组归一化优势
```

### 知识解析

## GRPO（Group Relative Policy Optimization）损失

### 1. 提出背景

PPO 是 RLHF 的标准算法，但在大模型场景下显存压力极大：除策略 $\pi_\theta$、参考 $\pi_\text{ref}$、奖励 $r_\phi$ 外，还需要一个与策略同规模的价值模型 $V_\psi$ 用于估计 advantage。在 70B 量级下，仅四个模型权重在 fp16 就要 $4 \times 70 \times 2 = 560\,\text{GB}$，再叠加优化器状态会超出多卡集群的可承载范围。

更深层的问题在于：价值模型本身需要训练，且与策略相互耦合，容易出现 critic 不准 → advantage 不准 → 策略漂移的恶性循环。能否在不引入 critic 的情况下估计 advantage？

[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) 提出 GRPO，利用「同一 prompt 生成多个回答构成一组」的天然结构，以**组内归一化奖励**替代 critic 估计 advantage，省去了与策略同规模的价值模型，显著降低 RLHF 显存与工程复杂度。

### 2. 核心思想

对每个 prompt $x$，让策略采样 $G$ 个回答 $\{y^{(1)}, \dots, y^{(G)}\}$，每个回答获得奖励 $r^{(g)}$。**组内 baseline** 取均值，**组内方差** 用作标度：

$$\hat A^{(g)} = \frac{r^{(g)} - \mu_g}{\sigma_g + \epsilon}$$

其中 $\mu_g = \frac{1}{G}\sum_{g'} r^{(g')}$、$\sigma_g$ 为组内标准差。这一 z-score 形式的优势函数具有两个性质：（a）每组期望为 $0$，自然实现 baseline 减除；（b）尺度无关，对不同 prompt 的奖励分布漂移鲁棒。

GRPO 损失（去除 PPO 的 clip 部分，保留最简单形式）：

$$\mathcal{L}_\text{GRPO}(\theta) = -\frac{1}{N}\sum_i \hat A_i\cdot \log\pi_\theta(y_i | x_i)$$

完整 GRPO 还会叠加 PPO 风格的 clip 与 KL penalty，参考实现给出的是最核心的策略梯度部分。

### 3. 数学定义

输入张量：策略对数概率 $\text{logps} \in \mathbb{R}^{B}$、奖励 $r \in \mathbb{R}^{B}$、组标识 $\text{gid} \in \mathbb{Z}^{B}$。对每个 group $g$ 收集索引集 $\mathcal{G}_g = \{i : \text{gid}_i = g\}$，计算组内统计：

$$\mu_g = \frac{1}{|\mathcal{G}_g|}\sum_{i \in \mathcal{G}_g} r_i,\quad \sigma_g^2 = \frac{1}{|\mathcal{G}_g|}\sum_{i \in \mathcal{G}_g}(r_i - \mu_g)^2$$

逐样本优势：

$$\hat A_i = \frac{r_i - \mu_{\text{gid}_i}}{\sigma_{\text{gid}_i} + \epsilon}$$

损失：

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \hat A_i\cdot \text{logps}_i$$

参考实现中 `rewards.detach()` 显式阻断梯度从 advantages 回传——advantages 应作为冻结的常量 baseline。

### 4. 关键设计

**(1) 去除 critic。** 标准 PPO 中 $A_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 依赖价值模型 $V$。GRPO 用组内统计直接估计 $A$，结构上节省一个与策略同规模的模型。对 70B 模型而言，省去 critic 等于节省 $\sim 140\,\text{GB}$ 显存（fp16 + Adam）。

**(2) 组内归一化的标度无关性。** 不同 prompt 的奖励尺度可能差异巨大（如数学题正确率为 0/1，开放问答可能为连续 $[0, 10]$）。z-score 归一化让所有组的 advantage 落在 $\mathcal{N}(0, 1)$ 附近，与 PPO 中常用的「batch-wise advantage normalization」效果一致，但作用在更细粒度。

**(3) 组大小 $G$。** $G$ 必须 $\ge 2$ 才能定义方差。实际经验 $G \in [4, 16]$ 最常用；$G$ 越大方差估计越稳定，但每个 prompt 的采样成本线性增加。DeepSeekMath 默认 $G = 16$。

**(4) Detach 边界。** advantage 是 baseline，必须不携带梯度，否则会让策略「绕过损失项」反向影响奖励。参考实现 `rewards.detach()` 是关键的工程正确性细节。

### 5. 完整 GRPO 目标

实际工程中 GRPO 还包括 PPO 风格的 clip 和 KL penalty：

$$\mathcal{L}_\text{GRPO}^\text{full} = -\mathbb{E}\!\left[\min(r_t \hat A, \text{clip}(r_t, 1\pm\epsilon)\hat A)\right] + \beta\cdot \text{KL}(\pi_\theta\|\pi_\text{ref})$$

clip 的作用与 PPO 一致，防止单步更新过大；KL 项与上一节相同，锚定参考模型。参考实现给出的简化版本对应「不 clip、不加 KL」的纯组相对策略梯度。

### 6. 复杂度与显存收益

PPO 训练四个模型：$\pi_\theta, \pi_\text{ref}, r_\phi, V_\psi$，前两者与策略同规模、$r_\phi$ 通常较小、$V_\psi$ 与策略同规模。对 70B 模型 fp16：

$$M_\text{PPO} \ge 2\cdot 70 + 70 + 7 = 217\,\text{GB}$$

（假设奖励模型为 7B）。GRPO 省去 $V_\psi$：

$$M_\text{GRPO} \ge 70 + 70 + 7 = 147\,\text{GB}$$

节省 $\sim 30\%$ 显存，同时去除了 critic 训练的优化器状态（再省 $12 \times 70 = 840\,\text{GB}$ 量级的优化器状态）。这是 DeepSeek-V2、Qwen2-Math 等大型推理模型选择 GRPO 的核心原因。

### 7. 与 PPO 的对比

| 维度 | PPO | GRPO |
|---|---|---|
| Advantage 来源 | Critic $V_\psi$ + GAE | 组内 z-score |
| 训练模型数 | 4（含 critic） | 3 |
| 适用场景 | 任意 RL | 可一对多采样的场景（如推理、对话） |
| 单 prompt 采样数 | 1（轨迹） | $G \ge 2$ |
| Advantage 方差 | 取决于 critic 质量 | 标度无关 |
| 工程复杂度 | 高 | 中 |

GRPO 在「同一 prompt 可廉价生成多个候选」的场景下最有效，尤其适合数学推理（同一道题尝试多个解法）、代码生成（多个候选程序）等任务。

### 8. 实现要点

(1) 组划分必须严格。`group_ids` 应为整数张量，每组至少包含 2 个样本，否则 `std` 退化为 $0$，advantage 全为 NaN（再被 $\epsilon$ 兜底为 $0$）。

(2) `r.std(unbiased=False)` 与 `unbiased=True`（默认）的区别仅在小组（$G < 10$）下显现；GRPO 通常用 biased 版本（除以 $G$ 而非 $G-1$），与 PyTorch 默认行为相反。

(3) 数值稳定 epsilon 取 $\epsilon = 10^{-5}$，覆盖小组方差极小的边界。若 $\epsilon$ 过大，会人为压低 advantage 数值；过小，会放大噪声。

(4) `logps` 是「序列对数概率之和」还是「逐 token 平均」？多数实现取「逐 token 平均」以避免长度偏置——长答案天然有更大 $|\log\pi|$，会被错误地放大梯度。

(5) 若策略更新使用 multiple epochs，GRPO 同样需要把 `old_logps` 缓存为 baseline 并 detach，引入 PPO 风格的 clip 才能稳定多轮更新。

### 9. 主要扩展方向

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)：GRPO 的提出论文，配合 process reward 在数学推理任务上取得显著提升。
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)：将 GRPO 应用于大规模 MoE 模型的 RLHF。
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)：用 GRPO + 规则奖励训练长链思维模型。
- [Reinforce++](https://arxiv.org/abs/2501.03262)：将 token-level baseline 与 PPO clip 结合，在 GRPO 与 PPO 之间提供折中。
- [Process Reward Model](https://arxiv.org/abs/2305.20050)：与 GRPO 配合，给每步推理打分，提升组内 advantage 的细粒度。

GRPO 在 2024 年后成为推理类大模型对齐的主流算法之一，其「省 critic、用组内归一」的思想直接改变了大模型 RLHF 的工程范式。


---

## 55. Group Normalization

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/group-norm

### 题目描述

实现 Group Normalization。

Group Normalization 将通道分成若干组，在每组内进行归一化，不依赖 batch size。

**签名:** `group_norm(x, num_groups, gamma, beta, eps=1e-5) -> Tensor`

**参数:**
- `x` — 输入 (B, C, *)，C 必须能被 num_groups 整除
- `num_groups` — 组数
- `gamma` — 缩放参数 (C,)
- `beta` — 偏移参数 (C,)
- `eps` — 数值稳定项

**返回:** 归一化后的张量，形状与输入相同

**示例:**

```python
import torch

x = torch.randn(2, 8, 4, 4)  # (B, C, H, W)
gamma = torch.ones(8)
beta = torch.zeros(8)
output = group_norm(x, num_groups=4, gamma=gamma, beta=beta)
# output.shape = (2, 8, 4, 4)
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
num_groups | torch.Tensor | group 数
gamma | torch.Tensor | 缩放参数 gamma
```

```output-schema
out | torch.Tensor | GroupNorm 输出，形状同输入；按 group 分组做归一
```

### 知识解析

## GroupNorm 组归一化

### 1. 提出背景

BatchNorm 的有效性强烈依赖于 batch 大小：当 batch 较小（如目标检测、分割任务中常用的 $B = 1 \sim 4$），mini-batch 内的均值方差噪声极大，BN 估计偏差严重，反而损害训练。改用 LayerNorm 会跨所有通道做归一化，破坏了卷积特征图中"不同通道表示不同语义"的结构性先验。该方法由 [Group Normalization](https://arxiv.org/abs/1803.08494) 提出，在通道维度上分组后归一化，既不依赖 batch，又保留通道分组的语义。

设 $C = 256$ 个通道、$G = 32$ 组，每组 $C/G = 8$ 个通道。GroupNorm 在 $(C/G, H, W)$ 这个 $3$ 维子空间内统计均值方差，与 batch 无关。

### 2. 核心思想

将通道维度 $C$ 划分为 $G$ 个不相交组，每组包含 $C/G$ 个通道，对每个样本、每个组独立归一化：

$$\mu_{n,g} = \frac{1}{(C/G) H W}\sum_{c \in g}\sum_{h,w} X_{n,c,h,w}$$

$$\sigma_{n,g}^2 = \frac{1}{(C/G) H W}\sum_{c \in g}\sum_{h,w} (X_{n,c,h,w} - \mu_{n,g})^2$$

$$Y_{n,c,h,w} = \gamma_c\, \frac{X_{n,c,h,w} - \mu_{n,g(c)}}{\sqrt{\sigma_{n,g(c)}^2 + \varepsilon}} + \beta_c$$

其中 $g(c)$ 表示通道 $c$ 所属的组。$\gamma, \beta \in \mathbb{R}^C$ 仍按通道保留，恢复仿射自由度。

### 3. 数学定义与特殊情况

设 $X \in \mathbb{R}^{N \times C \times H \times W}$，重排为 $X \in \mathbb{R}^{N \times G \times (C/G) \times H \times W}$，约简集合为 $\{2, 3, 4\}$。

两个边界情形：

- $G = 1$：所有通道为一组，等价于 [Layer Normalization](https://arxiv.org/abs/1607.06450)（在通道、空间维度共同归一化）；
- $G = C$：每通道独占一组，等价于 [Instance Normalization: The Missing Ingredient for Fast Stylization](https://arxiv.org/abs/1607.08022)。

实际取 $G = 32$ 作为默认值，源于原论文在 ImageNet 上的系统消融。

### 4. 关键设计

**(1) $G$ 的选取。**

$G$ 越大，每组通道越少，归一化越接近 InstanceNorm，丢失跨通道的相关信息；$G$ 越小越接近 LayerNorm，组内通道异质性增加，均值方差代表性下降。原论文在 $G \in \{2, 4, 8, 16, 32, 64\}$ 范围内扫描，$G = 32$ 与 $C/G = 16$（保持每组通道数约 $16$）效果最稳。实践中常用规则：$G = \min(32, C)$。

**(2) 通道分组的对称性。**

GroupNorm 假设同组通道在分布上具有相似性，且分组顺序无关紧要。实践中通道在卷积初始化后没有先验顺序，分组按下标连续切分即可。若上游引入通道置换或卷积分组（如 ShuffleNet），需要确认 GroupNorm 的分组与卷积分组语义一致，避免一组内通道来自完全无关的特征空间。

**(3) 仿射参数按通道而非按组。**

$\gamma, \beta$ 保留 $C$ 个元素，使得同组内不同通道仍可恢复独立的均值方差。这一设计是 GroupNorm 优于 InstanceNorm 的关键：归一化的统计量在组级共享，可学习的仿射在通道级独立，兼顾稳定性与表达力。

### 5. 参数与复杂度

GroupNorm 的可学习参数与 BatchNorm 相同，均为 $2C$。但 GroupNorm 不维护运行统计量，训练与推理行为完全一致，因此显存占用比 BN 少约 $2C$ 个浮点数。计算量与 BN 同阶，$O(NCHW)$，但归约模式不同：BN 跨样本归约，GN 跨通道空间归约，对 GPU 内存访问模式提出不同要求。

以 $C = 256$、$H = W = 56$、$N = 16$ 为例，单个 GN 层 FLOPs 约为 $4 NCHW = 5.13 \times 10^7$，相对一个 $3 \times 3$ 卷积的 $9 \cdot 256^2 \cdot 56^2 \approx 1.85 \times 10^9$ 完全可忽略。

### 6. 训练与推理一致性

GroupNorm 不依赖 batch 统计量，训练与推理使用同一套计算路径，无需切换模式、无需维护 running mean/var。这一性质带来三个工程便利：

- 单样本推理与批量推理结果严格一致；
- 微调阶段不必担心 `model.eval()` 与 `model.train()` 切换导致的精度漂移；
- 分布式训练无需 `SyncBatchNorm`，节省跨卡通信。

### 7. 与其他归一化的对比

| 方法 | 归约范围 | $B$ 依赖 | 适用 |
|---|---|---|---|
| BatchNorm | $(N, H, W)$ 按 $C$ | 强 | 大 batch CNN |
| LayerNorm | $(C, H, W)$ 按 $N$ | 无 | NLP / 序列 |
| InstanceNorm | $(H, W)$ 按 $(N, C)$ | 无 | 风格迁移 |
| GroupNorm | $(C/G, H, W)$ 按 $(N, G)$ | 无 | 小 batch 视觉 |

### 8. 实现要点

(1) 实现时先 reshape 为 $(N, G, C/G, *)$，再在最后若干维上求均值方差，最后 reshape 回原始形状，比直接构造索引列表更简洁。

(2) 方差使用 `unbiased=False`，与官方 `F.group_norm` 一致；否则在小通道数情况下偏差显著。

(3) $\gamma, \beta$ 的形状应为 $(C,)$，参与计算前 reshape 为 $(1, C, 1, 1, ...)$ 以利用广播。

(4) 在量化部署中，GN 的"按样本求均值方差"无法直接折叠进卷积权重，需要保留 GN 算子；这与 BN 的合并部署不同，是工程权衡点。

(5) 在 Transformer 视觉变体（如 [Swin Transformer](https://arxiv.org/abs/2103.14030)）中，常用 LayerNorm 而非 GroupNorm；GroupNorm 更适合纯卷积主干。

### 9. 主要扩展方向

- [Instance Normalization: The Missing Ingredient for Fast Stylization](https://arxiv.org/abs/1607.08022)：GroupNorm 的极端情形 $G = C$，奠定风格迁移的归一化范式。
- [Filter Response Normalization Layer](https://arxiv.org/abs/1911.09737)：FRN 完全去除均值减法，仅做范数归一化，进一步简化。
- [Switchable Normalization](https://arxiv.org/abs/1806.10779)：在 BN、LN、IN 之间学习软切换权重。
- [Batch-Channel Normalization](https://arxiv.org/abs/1903.10520)：将 BN 与 GN 结合，在保留 batch 信息的同时引入通道分组。


---

## 56. Gradient Norm Clipping

- 难度：EASY
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/gradient-clipping

### 题目描述

实现梯度范数裁剪。

梯度裁剪在所有参数梯度的 L2 范数超过阈值时进行缩放，防止梯度爆炸。

**签名:** `clip_grad_norm(parameters, max_norm) -> float`

**参数:**
- `parameters` — 带 `.grad` 属性的张量列表
- `max_norm` — 允许的最大梯度范数

**返回:** 原始总梯度范数（浮点数）

**约束:**
- 总范数 = `sqrt(sum(p.grad.norm()^2))`
- 仅在总范数 > max_norm 时裁剪
- 保持梯度方向不变

**示例:**

```python
import torch
p1 = torch.randn(10, requires_grad=True)
p2 = torch.randn(10, requires_grad=True)
(p1 * 10).sum().backward()
(p2 * 10).sum().backward()
clip_grad_norm([p1, p2], max_norm=1.0)
new_norm = torch.sqrt(p1.grad.norm()**2 + p2.grad.norm()**2).item()
```

**测试样例格式：**

```input-schema
parameters | torch.Tensor | 参数 parameters
max_norm | torch.Tensor | 参数 max_norm
```

```output-schema
total_norm | float | 裁剪前的梯度全局范数（原地裁剪 grad）
```

### 知识解析

## Gradient Clipping：梯度范数裁剪

### 1. 提出背景

深度网络反向传播中，梯度可能因若干因素被放大到极端量级：

1. 循环结构（RNN）的时间维度反向传播导致雅可比矩阵连乘；
2. 残差连接深层堆叠时的梯度累积；
3. 损失曲面上某些尖锐方向上的局部曲率极大；
4. 数据中的离群样本造成单次梯度异常。

极大梯度乘以学习率后会让参数被一步推离当前合理区域，破坏训练。Gradient Clipping 通过对梯度做范数裁剪，强制单步参数变化不超过预设上限。

### 2. 核心思想

该方法由 [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063) 提出，目标是处理 RNN 训练中的梯度爆炸问题。其核心思想可概括为：

> 当梯度范数超过阈值时，**保留方向，缩短长度**。

这与逐元素裁剪（element-wise clip）的区别在于不改变梯度向量的方向，只压缩量级，从而保留优化方向的有效信息。

### 3. 数学定义

记所有可训练参数的梯度向量平铺拼接为 $g \in \mathbb{R}^{P}$，给定阈值 $c > 0$（即 `max_norm`），范数裁剪定义为：

$$g' = g \cdot \min\!\left(1, \frac{c}{\|g\|_2}\right)$$

其中 $\|g\|_2$ 是全局 L2 范数。等价写法：

$$\text{clip\_coef} = \frac{c}{\|g\|_2 + \varepsilon},\qquad g' = \begin{cases} g & \|g\|_2 \le c \\ \text{clip\_coef} \cdot g & \|g\|_2 > c \end{cases}$$

$\varepsilon$ 是防止零除的小常数（如 $10^{-6}$）。

**全局范数 vs. 逐参数范数**：PyTorch 的 `clip_grad_norm_` 默认对所有参数的梯度拼接成一个向量计算全局范数；存在 per-parameter 变体，对每个张量独立裁剪。前者保留了不同张量之间的相对幅度关系，是 LLM 训练的主流选择。

### 4. 关键设计

**(1) 范数选择。**

常用 L2 范数；也存在 L1、L∞ 变体。L2 在数值上等价于把梯度投影到一个半径为 $c$ 的球面上，几何意义清晰。

**(2) 阈值 $c$ 的取值。**

LLM 训练通常取 $c = 1.0$。该值需与学习率匹配：若 lr 较大或 batch size 较小，应使用更小的 $c$ 防止异常步长。

**(3) 与混合精度的交互。**

开启 Loss Scaling 时，反向得到的梯度量级为 $S \cdot \nabla \mathcal{L}$；必须**先反缩放**再裁剪，否则裁剪阈值会被放大 $S$ 倍。PyTorch 的 `GradScaler.unscale_` 必须在 `clip_grad_norm_` 之前调用。

**(4) 单次裁剪 vs. 持续约束。**

本方法只裁剪当前步梯度，不修改优化器内部状态。Adam 的二阶矩 $v$ 仍会受到原始大梯度的影响，因此严重发散时需要更激进的措施（如 SkipStep、AdaFactor 的自动 clip）。

### 5. 数值示例

两个参数张量的梯度量级分别为 $\|g_1\|_2 = 8$、$\|g_2\|_2 = 6$。全局范数：

$$\|g\|_2 = \sqrt{8^2 + 6^2} = 10$$

取 $c = 1.0$，clip_coef $= 0.1$。裁剪后：

$$\|g_1'\|_2 = 0.8,\quad \|g_2'\|_2 = 0.6,\quad \|g'\|_2 = 1.0$$

两张量的相对比例保持 $8 : 6$，方向不变。

### 6. 与相关方法对比

| 方法 | 公式 | 保留方向 | 常用场景 |
|---|---|---|---|
| Value Clipping | $g_i \leftarrow \text{clip}(g_i, -c, c)$ | 否 | 早期 RNN |
| Per-Param Norm Clip | 每张量独立裁剪 | 部分 | 多任务训练 |
| Global Norm Clip | $g \leftarrow g \cdot c/\|g\|_2$ | 是 | LLM、Transformer |
| Adaptive Clip | $c = \text{percentile}(\|g\|_t)$ | 是 | 不稳定训练（GAN） |

### 7. 实现要点

(1) 返回值通常是**原始**总范数（裁剪前的 $\|g\|_2$），而不是裁剪后的范数；上层据此可监控梯度爆炸频率。

(2) 必须在 `optimizer.step()` 之前、`backward()` 之后调用。若在 `step()` 之后调用，参数已用未裁剪的梯度更新过。

(3) 跳过 `p.grad is None` 的参数；未参与计算图的参数没有梯度。

(4) `total_norm + 1e-6` 防止零除；在所有梯度为 0 时仍能安全返回。

(5) `mul_` 原地修改梯度张量；不能用 `g = g * c` 这种重新绑定的写法，否则原 `p.grad` 不变。

### 8. 主要扩展方向

- [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)：原始论文，分析 RNN 的梯度爆炸现象与裁剪策略。
- [Adaptive Gradient Clipping](https://arxiv.org/abs/2102.06171)：NFNets 提出，按每个参数的范数自适应设阈值，去除 BatchNorm 依赖。
- [Why gradient clipping accelerates training](https://arxiv.org/abs/1905.11881)：从理论上分析梯度裁剪如何放宽 Lipschitz 假设。

Gradient Clipping 是大模型训练默认开启的稳定性手段；几乎所有公开 LLM 训练脚本都设置 `max_norm = 1.0`。


---

## 57. Gradient Accumulation

- 难度：EASY
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/gradient-accumulation

### 题目描述

实现微批次梯度累积。

梯度累积通过在多个小批次上累积梯度后执行一次优化器步骤，模拟大批次训练。

**签名:** `accumulated_step(model, optimizer, loss_fn, micro_batches) -> float`

**参数:**
- `model` — nn.Module
- `optimizer` — torch 优化器
- `loss_fn` — 损失函数
- `micro_batches` — (x, y) 元组列表

**返回:** 总损失（浮点数）

**约束:**
- 每个微批次损失在反向传播前除以 `n`
- 必须与单次全批次更新数值一致

**示例:**

```python
import torch, torch.nn as nn
model = nn.Linear(4, 2, bias=False)
model_ref = nn.Linear(4, 2, bias=False)
model_ref.load_state_dict(model.state_dict())
loss_fn = nn.MSELoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.1)
x1, y1 = torch.randn(2, 4), torch.randn(2, 2)
x2, y2 = torch.randn(2, 4), torch.randn(2, 2)
accumulated_step(model, opt, loss_fn, [(x1, y1), (x2, y2)])
opt_ref.zero_grad()
loss_ref = loss_fn(model_ref(torch.cat([x1, x2])), torch.cat([y1, y2]))
loss_ref.backward()
opt_ref.step()
```

**测试样例格式：**

```input-schema
model | torch.Tensor | 参数 model
optimizer | torch.Tensor | 参数 optimizer
micro_batches | torch.Tensor | 参数 micro_batches
```

```output-schema
avg_loss | float | 微批次累积后的平均损失
```

### 知识解析

## Gradient Accumulation：梯度累积

### 1. 提出背景

大批量训练可以减小梯度噪声、稳定 BatchNorm 等统计量，许多任务的最佳 batch size 在 $1024 \sim 8192$ 量级。但单卡显存受激活内存限制，往往只能放下 $B = 1 \sim 16$ 的微批次。

Gradient Accumulation 的目标：在单步训练中将 $N$ 个微批次的梯度依次累加，使一次 `optimizer.step()` 看到的有效梯度等同于 batch size $= N \cdot B$ 的训练。

### 2. 核心思想

这是一项经典工程技术，没有标志性论文，但与大批量训练的可行性密切相关，可参阅 [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) 对大批量等价学习率的分析。

核心思想基于一个数学事实：损失对参数的梯度运算是线性算子。设大批量 loss 为：

$$\mathcal{L}_\text{big}(\theta) = \frac{1}{N B} \sum_{i=1}^{N} \sum_{j=1}^{B} \ell(f(x_{ij}; \theta), y_{ij})$$

则：

$$\nabla \mathcal{L}_\text{big} = \frac{1}{N} \sum_{i=1}^{N} \nabla \mathcal{L}_i,\quad \mathcal{L}_i = \frac{1}{B}\sum_j \ell(f(x_{ij};\theta), y_{ij})$$

意味着可以分 $N$ 次反向传播，每次得到 $\nabla \mathcal{L}_i$，累加后再除以 $N$，结果与一次大批量反向完全等价。

### 3. 数学定义

记累积步数 $N$，第 $i$ 个微批次损失 $\mathcal{L}_i$。训练步骤为：

1. `optimizer.zero_grad()` 清空所有 `p.grad`；
2. 对 $i = 1, \dots, N$：
   - 前向 $\mathcal{L}_i = \ell(f(x_i;\theta), y_i)$；
   - 反向 `(L_i / N).backward()`，PyTorch 自动累加到 `p.grad`；
3. `optimizer.step()`：使用累积后的 `p.grad` 更新参数。

步骤 2 中的 `/N` 必须在 backward 前完成，否则 `p.grad` 会等于 $\sum_i \nabla \mathcal{L}_i$ 而非 $\frac{1}{N}\sum_i \nabla \mathcal{L}_i$，等价于使用了 $\times N$ 的学习率。

### 4. 关键设计

**(1) 缩放位置的选择。**

等价地，可以选择不缩放 loss 而把 lr 改为 $\eta / N$。但前者更直观、与 Adam 等自适应优化器的二阶矩估计兼容，因此是主流做法。

**(2) 与 BatchNorm 的兼容性。**

BatchNorm 在每个微批次内独立计算均值方差，因此 $N$ 步累积**不等价**于真正的大 batch BN。需要大批量 BN 时应使用 SyncBN 或换成 LayerNorm / GroupNorm。Transformer 类模型默认使用 LayerNorm，不受影响。

**(3) 与 DDP 的协作。**

DDP 默认在每次 `backward()` 时同步梯度，开启梯度累积时前 $N-1$ 步应使用 `model.no_sync()` 上下文跳过同步，仅在第 $N$ 步同步一次，可省去 $N-1$ 次 AllReduce。

### 5. 显存与时间收益

以参数量 $P$、激活内存 $A(B)$ 为例：

- 直接大 batch：激活 $A(NB) \approx N \cdot A(B)$，可能超显存；
- 累积：激活峰值 $A(B)$，但训练时间约为 $N \times$ 原时间。

梯度累积**不省时间，只省显存**。其价值在于让显存受限的硬件依然能复现大批量训练的收敛行为。

### 6. 与相关方法对比

| 方法 | 显存峰值 | 训练时间 | 是否等价大 batch |
|---|---|---|---|
| 大 batch 直训 | $A(NB)$ | $1\times$ | — |
| Gradient Accumulation | $A(B)$ | $N\times$ | 等价（无 BN） |
| Data Parallel（多卡） | $A(B)$ 每卡 | $\approx 1\times$ | 等价 |
| Microbatching + 流水并行 | $A(B)$ 每段 | 接近 $1\times$ | 等价 |

### 7. 实现要点

(1) Loss 在 backward 前除以 $N$ 是关键步骤；忘记缩放会让有效学习率被放大 $N$ 倍，常表现为训练发散。

(2) `zero_grad()` 只在累积周期开始时调用一次，中间步骤不能清零，否则梯度永远只剩最后一个微批次。

(3) 与梯度裁剪联用时，裁剪应在累积完成后、`step()` 之前执行，对累加好的完整梯度做范数裁剪。

(4) 与 LR scheduler 联用时，`scheduler.step()` 按「优化器步数」推进而非微批次步数，否则学习率衰减速度被错误放大 $N$ 倍。

### 8. 主要扩展方向

- [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677)：大批量训练的线性 scaling rule 与 warmup 必要性。
- [Don't Decay the Learning Rate, Increase the Batch Size](https://arxiv.org/abs/1711.00489)：批量大小与学习率的对偶关系。
- [PipeDream: Generalized Pipeline Parallelism for DNN Training](https://arxiv.org/abs/1806.03377)：流水并行下的 microbatch 调度，可视为梯度累积的多卡推广。

梯度累积是几乎所有大模型训练框架默认开启的能力，是把单卡训练规律推广到大批量场景的最基础工具。


---

## 58. Grouped Query Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/gqa

### 题目描述

实现分组查询注意力（GQA）。

GQA 使用比查询头更少的 KV 头，每个 KV 头在一组查询头之间共享，在保持质量的同时减少 KV 缓存大小。

**签名:** `GroupQueryAttention(d_model, num_heads, num_kv_heads)`

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (B, S, d_model)

**返回:** 注意力输出 (B, S, d_model)

**约束:**
- W_k/W_v 投影到 `num_kv_heads * d_k` 维
- 使用 `repeat_interleave` 扩展 KV 头以匹配查询头数
- 当 `num_kv_heads == num_heads` 时退化为标准 MHA

**示例:**

```python
import torch
gqa = GroupQueryAttention(d_model=32, num_heads=8, num_kv_heads=2)
out = gqa.forward(torch.randn(2, 6, 32))
# result shape: torch.Size([2, 6, 32])
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
x | torch.Tensor | 输入张量 x
num_heads | int | head 数
num_kv_heads | int | KV head 数
```

```output-schema
out | torch.Tensor | 分组查询注意力输出，形状 (B, S, d_model)
```

### 知识解析

## Grouped Query Attention：分组查询注意力

### 1. 提出背景

decoder-only 大模型推理速度的核心瓶颈不在 FLOPs 而在显存带宽：每生成一个 token，要把全部 $L$ 层、$h$ 头的 KV cache 从 HBM 读入计算单元，再写回更新后的 cache：

$$M_\text{KV} = 2 \cdot L \cdot S \cdot h \cdot d_k \cdot \text{dtype}$$

代入 LLaMA-2 70B（$L = 80, h = 64, d_k = 128, \text{dtype} = 2\,\text{B}, S = 4096$）：$M_\text{KV} \approx 10.7\,\text{GB}$。每生成一个 token 都要把这 $10.7\,\text{GB}$ 全部读出，把单卡 A100 80GB 的 2 TB/s 带宽压缩成约 200 token/s。MQA 把所有 $h$ 个 query head 共享一对 K/V 把 cache 缩到 $1/h$，但表达能力下降明显。

[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) 提出折中方案：把 $h$ 个 query head 分成 $g$ 组，每组共享一对 K/V，并给出从 MHA checkpoint 转 GQA 的 uptraining 方案，LLaMA-2 70B / Mistral / Qwen2 等主流模型都采用 GQA。

### 2. 数学定义

记 query head 数 $h$、KV head 数 $g$（要求 $g \mid h$），分组大小 $r = h / g$。投影矩阵：

$$W^Q \in \mathbb{R}^{d \times h d_k},\quad W^K, W^V \in \mathbb{R}^{d \times g d_k},\quad W^O \in \mathbb{R}^{h d_k \times d}$$

前向：投影 reshape 得 $Q \in \mathbb{R}^{B \times h \times S \times d_k}, K, V \in \mathbb{R}^{B \times g \times S \times d_k}$；把每个 K/V head 复制 $r$ 份对齐 $h$ 个 query head：

$$K_\text{rep} = \text{repeat\_interleave}(K, r, \text{dim}=1)$$

随后标准多头缩放点积注意力，最后拼接经 $W^O$。$g = h$ 退化为 MHA；$g = 1$ 退化为 MQA。

### 3. 关键设计

**(1) 复制 vs. 共享：等价但实现不同。**

`repeat_interleave` 在张量上做实物拷贝，便于直接用 batched matmul，但浪费显存。生产实现（PagedAttention、Flash-Decoding）会在注意力 kernel 内直接索引同一份 K/V，避免实际复制。

**(2) KV cache 缩减比例。**

cache 体积线性正比于 $h_{kv}$。GQA 把 $h_{kv}$ 从 $h$ 降到 $g$，缩减比为 $h/g$。LLaMA-2 70B 取 $h = 64, g = 8$，KV cache 从 $10.7\,\text{GB}$ 降到 $\approx 1.34\,\text{GB}$。

**(3) 表达能力的平滑过渡。**

MQA 把所有 head 共享同一对 K/V，注意力多样性主要由 query 投影承担，实证在某些任务上下降明显。GQA 让组内共享、组间独立，保留多组 K/V 子空间，质量回到接近 MHA 的水平。论文中 $g = 8$ 与 $g = h$ 在大多数任务上差距 $< 0.5$ pp。

**(4) Uptraining：从 MHA checkpoint 启动。**

把已训练好的 MHA 模型转 GQA：

$$K_g^\text{GQA} = \frac{1}{r} \sum_{i \in g} K_i^\text{MHA}$$

再用约 $5\%$ 的原始预训练算力继续训练，质量持平。

### 4. 参数与显存

参数对比（$d = 4096, h = 32, d_k = 128, r = h/g$）：

| 方案 | $W^Q$ | $W^K + W^V$ | $W^O$ | 合计 |
|---|---|---|---|---|
| MHA | $d^2$ | $2 d^2$ | $d^2$ | $\approx 6.71 \times 10^7$ |
| GQA $g=8$ | $d^2$ | $2 d^2 / r$ | $d^2$ | $\approx 4.19 \times 10^7$ |
| MQA | $d^2$ | $2 d d_k$ | $d^2$ | $\approx 2 d^2$ |

GQA 自身参数节省有限，主要收益在推理 KV cache 与显存带宽。

### 5. 推理收益

decoder 步 $t$ 的内存带宽消耗：

$$\text{BW per step} = L \cdot (2 h_{kv} d_k t + 2 h d_k) \cdot \text{dtype}$$

读出 KV cache + 新写入。$h_{kv}$ 从 $h$ 降到 $g$，长上下文场景下整体带宽近似缩减 $h/g$ 倍，对应吞吐线性提升。

### 6. 实现要点

(1) `repeat_interleave` 与手动 `expand` 等价；后者不分配新内存，配合自定义 kernel 完成"虚拟复制 + 实际共享读"。

(2) 多 GPU TP 下 $g$ 应能整除 TP 维度，否则需 padding。

(3) Flash Attention 2/3 原生支持 GQA：传入 $h_{kv} < h$ 即可。

(4) 主流取值 $g \in \{1, 4, 8, h\}$；$g = 8$ 是 LLaMA-2 70B、Mistral 7B、Qwen 2 的共同选择。

(5) RoPE 应用于 Q/K 时 K 只在 $g$ 个 head 上做旋转再展开，不要在展开后才旋转。

### 7. 与相关方法对比

| 方案 | $h_q$ | $h_{kv}$ | KV cache 缩减 | 质量损失 |
|---|---|---|---|---|
| MHA | $h$ | $h$ | $1$ | 基线 |
| GQA | $h$ | $g$ | $h/g$ | $\le 0.5$ pp |
| MQA | $h$ | $1$ | $h$ | $1\sim2$ pp |
| MLA | $h$ | 低秩 $r$ | $h d_k / r$ | $\sim$ MHA |

### 8. 主要扩展方向

- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)：MQA 的早期提出。
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)：MLA 用低秩潜在向量替代 KV。
- [Flash-Decoding: Faster LLM Inference for Long Contexts](https://arxiv.org/abs/2311.05908)：长上下文解码阶段的高效 GQA kernel。
- [LLaMA-2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)：率先在 70B 规模上用 GQA $g=8$。

GQA 是当前 7B–70B 范围内最常见的注意力配置，在吞吐与质量之间提供了最实用的平衡。


---

## 59. GPT-2 Transformer Block

- 难度：HARD
- 分类：模型架构
- 链接：https://llmforge.cn/problems/gpt2-block

### 题目描述

实现 GPT-2 Transformer 块（nn.Module）。

GPT-2 块使用 pre-norm 架构：在因果自注意力和 MLP 之前进行 LayerNorm，两者都有残差连接。

**签名:** `GPT2Block(d_model, num_heads)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 输入张量 (B, S, d_model)

**返回:** 输出张量 (B, S, d_model)

**约束:**
- Pre-norm：`x = x + attn(ln1(x))`，`x = x + mlp(ln2(x))`
- MLP：Linear(d, 4d) -> GELU -> Linear(4d, d)
- 注意力必须是因果的（未来 token 不能影响过去）

**示例:**

```python
import torch, torch.nn as nn
block = GPT2Block(d_model=64, num_heads=4)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
num_heads | int | head 数
```

```output-schema
out | torch.Tensor | GPT-2 block 输出，形状 (B, S, d_model)
```

### 知识解析

## GPT-2 Transformer Block：Pre-LN 因果块的结构与设计动机

### 1. 提出背景

原始 Transformer 在 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 中采用 Post-LN 结构，即先做残差再 LayerNorm：$x' = \text{LN}(x + \text{sublayer}(x))$。当层数从 6 扩展到 12、24、48 时，Post-LN 的损失曲面在初始阶段变得高度病态，必须借助 warmup 与极小学习率才能稳定训练。设残差路径在第 $\ell$ 层引入扰动 $\Delta_\ell$，Post-LN 会立刻通过 LayerNorm 把 $x$ 的范数压回 $\sqrt{d_\text{model}}$，使梯度回传时无法保留恒等通道，深层梯度方差呈指数衰减。

[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 中的 GPT-2 改用 Pre-LN，把 LayerNorm 移到子层输入端，使得残差路径成为纯粹的恒等映射。配合 $d_\text{model} = 1600$、$L = 48$ 的 GPT-2 XL，可在不调整 warmup 步数的前提下稳定优化 1.5 × 10^9 参数的模型。

### 2. 核心思想

Pre-LN 的核心在于保持恒等残差通道。形式化地，每个块定义为：

$$x_{\ell+1} = x_\ell + F_\ell(\text{LN}(x_\ell))$$

其中 $F_\ell$ 表示该子层的计算（注意力或 FFN）。展开 $L$ 层后：

$$x_L = x_0 + \sum_{\ell=0}^{L-1} F_\ell(\text{LN}(x_\ell))$$

反向传播时，$\partial x_L / \partial x_0$ 中包含恒等项 $I$，确保梯度可无衰减回传至嵌入层。这一性质是堆叠数十甚至上百个 Transformer 块的结构性前提。

### 3. 数学定义

设输入 $X \in \mathbb{R}^{B \times S \times d_\text{model}}$，记 $d = d_\text{model}$、$h$ 为头数、$d_h = d / h$。一个 GPT-2 块的前向计算为：

$$Z = X + \text{CausalMHA}(\text{LN}_1(X))$$

$$Y = Z + \text{FFN}(\text{LN}_2(Z))$$

其中 CausalMHA 由 QKV 投影、缩放点积、因果 mask、softmax 与输出投影组成：

$$Q, K, V = \text{split}(X W_\text{qkv}),\quad W_\text{qkv} \in \mathbb{R}^{d \times 3d}$$

$$A = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V$$

$M \in \mathbb{R}^{S \times S}$ 为因果 mask，$M_{ij} = 0$ 当 $j \le i$，否则 $M_{ij} = -\infty$。FFN 为两层线性 + GELU：

$$\text{FFN}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2,\quad W_1 \in \mathbb{R}^{d \times 4d},\, W_2 \in \mathbb{R}^{4d \times d}$$

注意力复杂度为 $O(B \cdot h \cdot S^2 \cdot d_h) = O(B S^2 d)$，FFN 复杂度为 $O(B S \cdot 4 d^2)$。

### 4. 关键设计

**(1) Pre-LN 而非 Post-LN。** Pre-LN 保留恒等残差通道，深层模型无需 warmup 也能稳定优化；Post-LN 的代价是必须为残差和重新归一化，破坏了梯度的几何对称性。代价在于最终层输出的尺度会随层数累积，因此 GPT-2 在最后一个块之后追加一次 LayerNorm，将输出标准化到与嵌入尺度可比的范围。

**(2) 因果 mask 与训练并行。** 自回归语言模型的目标是 $p(x_t \mid x_{<t})$，要求位置 $t$ 的表示只能依赖 $x_{\le t}$。在矩阵形式下用 $M$ 把上三角部分置为 $-\infty$，softmax 后这些位置权重为 0。该 mask 在训练阶段允许并行处理所有时间步，将 RNN 形式的 $O(S)$ 顺序计算转为单次矩阵乘法。

**(3) FFN 隐藏维度 4 倍扩张。** Transformer 块的表达能力主要来自 FFN，注意力提供 token 间通信，FFN 提供逐 token 的非线性变换。$4d$ 是经验最优点：进一步加宽到 $8d$ 收益递减，缩到 $2d$ 又会显著降低模型容量。GELU 相对 ReLU 的平滑性使梯度在零附近更稳定，与 LayerNorm 配合良好。

**(4) 参数共享与初始化。** GPT-2 使权重矩阵的输出投影按 $1 / \sqrt{2L}$ 缩放初始化，避免 $L$ 层累积后激活的方差爆炸。嵌入层与输出 softmax 的 $W$ 通常共享（weight tying），节省约 $V \cdot d$ 个参数。

### 5. 参数与显存量级

以 GPT-2 Medium 为例：$d = 1024$、$h = 16$、$L = 24$。单块参数：

- 注意力：$4 d^2 = 4 \cdot 1024^2 = 4.19 \times 10^6$
- FFN：$8 d^2 = 8.39 \times 10^6$
- LayerNorm：$4 d = 4096$

单块合计约 $12 d^2 = 1.26 \times 10^7$，整个模型约 $L \cdot 12 d^2 = 3.02 \times 10^8$，与公开数字 345 M 一致。激活显存在序列长度 $S = 1024$、batch $B = 8$ 时主要由注意力矩阵 $B \cdot h \cdot S^2$ 主导，约为 $8 \cdot 16 \cdot 1024^2 \cdot 4\,\text{B} \approx 537\,\text{MB}$，与权重显存相当。

### 6. 与 ViT Block 的对比

| 维度 | GPT-2 Block | ViT Block |
|---|---|---|
| 归一化位置 | Pre-LN | Pre-LN |
| 注意力 mask | 因果三角 mask | 无 mask（全连接） |
| 序列来源 | 文本 token | 图像 patch + CLS |
| 位置编码 | 可学习绝对位置 | 可学习绝对位置 |
| FFN 激活 | GELU | GELU |
| 输出层 LN | 有（堆叠尾部） | 有 |

### 7. 实现要点

(1) 因果 mask 应在 softmax 之前以加法形式注入 logits，使用 $-\infty$ 或一个很大的负数（如 $-10^4$）；不要在 softmax 之后乘以 0-1 mask，否则归一化常数错位。

(2) QKV 投影合并为一个 $d \times 3d$ 矩阵后再 chunk，比三次独立 matmul 在 GPU 上更高效，对 batched_gemm 友好。

(3) LayerNorm 必须为每个块各持有独立的 $\gamma, \beta$；共享参数会显著降低表达能力。

(4) FFN 中 $W_1, W_2$ 的偏置 $b_1, b_2$ 通常保留，部分开源实现（如 LLaMA）已将偏置移除并搭配 RMSNorm。

(5) GPT-2 的最后一层之后还有一次 LayerNorm 与 lm_head 投影，应在模型整体结构中显式包含。

### 8. 主要扩展方向

- [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)：保持 GPT-2 块结构，将参数量推至 1.75 × 10^11。
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)：使用 RMSNorm 替换 LayerNorm、SwiGLU 替换 GELU、RoPE 替换可学习位置编码，构成现代 LLM 的标准块。
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：系统比较 Pre-LN 与 Post-LN 的训练动力学，给出 Pre-LN 可去 warmup 的理论解释。
- [GPT-NeoX-20B: An Open-Source Autoregressive Language Model](https://arxiv.org/abs/2204.06745)：把 GPT-2 块扩展到 20 B 参数规模，并应用并行残差结构以提升吞吐。


---

## 60. GLU 门控线性单元

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/glu

### 题目描述

实现 GLU（Gated Linear Unit）激活函数。

GLU 将输入沿最后一维分成两半，一半作为值，另一半通过 sigmoid 作为门控。

**签名:** `glu(x, dim=-1) -> Tensor`

**参数:**
- `x` — 输入张量，`dim` 维度大小必须为偶数
- `dim` — 分割维度

**返回:** `a * sigmoid(b)`，其中 `[a, b] = split(x, dim)`

**示例:**

```python
import torch

x = torch.randn(2, 10)
output = glu(x, dim=-1)
# output.shape = (2, 5)
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | GLU 输出，最后一维减半为输入的一半；a · sigmoid(b)；Case 1 列出完整数值，Case 2 显示输出张量的均值
```

### 知识解析

## GLU 门控线性单元

### 1. 提出背景

经典前馈网络的非线性环节通常采用 ReLU 或 tanh 等逐元素函数：

$$y = \phi(W x + b)$$

这种结构对每个位置的特征施加相同的非线性曲线，缺乏对"信息是否应该通过"的显式建模。在语言建模与序列卷积场景中，期望同一层既能保留线性投影的表达力，又能根据内容学到一个"开关"，让网络对不同位置或通道独立决定信息流强度。该方法由 [Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083) 在带门控的卷积语言模型中提出，记作 GLU。

考虑一个长度 $D = 1024$ 的特征向量，若希望网络在某些通道上"关掉"输出，使用单纯的 ReLU 只能将负数截断为零，无法对正值做软衰减；GLU 通过乘以一个 Sigmoid 门，将这两种能力统一在一次前向中。

### 2. 核心思想

记输入向量 $x \in \mathbb{R}^{2D}$，将其沿指定维度等分为两个子向量 $a, b \in \mathbb{R}^D$：

$$[a, b] = \text{split}(x, \text{dim})$$

GLU 的输出为：

$$\text{GLU}(x) = a \odot \sigma(b)$$

其中 $\sigma(\cdot)$ 为 Sigmoid，$\odot$ 表示逐元素相乘。$a$ 承担线性"值"通道，$b$ 经 Sigmoid 压缩为 $(0, 1)$ 的门控信号。该门控信号可视为一个软二值掩码，连续可微，因此可以与反向传播无缝结合。

相对于硬截断激活，GLU 的两条优势在数学上是明确的：其一，$\partial \text{GLU}/\partial a = \sigma(b)$ 是非零正数，门控为零时线性通道的梯度仅被缩小而非清零；其二，$\partial \text{GLU}/\partial b = a \cdot \sigma(b)(1-\sigma(b))$ 会随 $a$ 的符号与幅值变化，保留了"门控是否需要更新"的信息。

### 3. 数学定义

形式化地，设输入张量 $X \in \mathbb{R}^{B \times S \times 2D}$，分割维度记作 $\text{dim} = -1$：

$$A = X[..., :D],\quad B = X[..., D:2D]$$

$$Y = A \odot \sigma(B) \in \mathbb{R}^{B \times S \times D}$$

输出最后一维减半，前缀维度保持不变。前向计算的浮点运算数为 $O(B S D)$，与一次逐元素乘法、一次 Sigmoid 同阶。若 GLU 来源于一次线性投影 $X = W u$，其中 $u \in \mathbb{R}^{d_\text{in}}$、$W \in \mathbb{R}^{2D \times d_\text{in}}$，则总复杂度为 $O(B S d_\text{in} \cdot 2D)$，比标准前馈网络多出一倍的投影参数。

### 4. 关键设计

**(1) 通道二等分而非交错。**

实现时一律取 `chunk(2, dim=-1)`，前半作为值、后半作为门。这一约定让线性层的权重可以视为两个独立的 $D \times d_\text{in}$ 子矩阵的拼接，工程上等价于两次独立投影 $W_v u$ 与 $W_g u$，便于按需启用张量并行或低秩分解。若改为交错排列（偶数位为值、奇数位为门），矩阵布局对硬件不友好，且与现有实现库不一致。

**(2) 门控函数选取 Sigmoid。**

Sigmoid 输出严格在 $(0, 1)$，符合"百分比通过率"的物理直觉。换成 $\tanh$ 会让门控取负，破坏"开关"语义；换成 Swish 则导致 GLU 退化为 SwiGLU 的形式。原始 GLU 的设计目标是保留线性通道的尺度，因此门函数必须有界且非负。

**(3) 与残差连接配合。**

GLU 常作为残差块的内层激活：

$$h = u + \text{GLU}(W u)$$

由于 Sigmoid 在初始化时期望值为 $0.5$，输出 $a \odot \sigma(b)$ 的方差大约为 $a$ 方差的 $1/4$，相当于在残差路径中天然引入了一次幅值衰减，可减小训练初期的梯度爆炸风险。

### 5. 参数与复杂度

以 Transformer 前馈层为例，设 $d_\text{model} = 4096$、$d_\text{ff} = 11008$。若采用 GLU 风格的"扩展—门控—收缩"三投影结构：

$$\text{up}: W_1 \in \mathbb{R}^{d_\text{model} \times d_\text{ff}},\quad \text{gate}: W_g \in \mathbb{R}^{d_\text{model} \times d_\text{ff}},\quad \text{down}: W_2 \in \mathbb{R}^{d_\text{ff} \times d_\text{model}}$$

参数总量为 $3 d_\text{model} d_\text{ff} \approx 1.35 \times 10^8$；相比标准 FFN 的 $2 d_\text{model} d_\text{ff}$ 增加 $50\%$。为保持总量一致，工程实现通常将 $d_\text{ff}$ 缩放为原来的 $2/3$，即 $d_\text{ff}^{\text{GLU}} \approx 7338$，使得三投影结构与传统两投影 FFN 占用相同的显存与计算预算。

### 6. 与相关激活的对比

| 方法 | 公式 | 是否带门控 | 参数膨胀 |
|---|---|---|---|
| ReLU | $\max(0, x)$ | 否 | $\times 1$ |
| GLU | $a \odot \sigma(b)$ | 是（Sigmoid） | $\times 2$ |
| GeGLU | $a \odot \text{GELU}(b)$ | 是（GELU） | $\times 2$ |
| SwiGLU | $a \odot \text{SiLU}(b)$ | 是（Swish） | $\times 2$ |
| ReGLU | $a \odot \text{ReLU}(b)$ | 是（ReLU） | $\times 2$ |

### 7. 实现要点

(1) 调用 `x.chunk(2, dim=dim)` 而非手写切片，便于在任意维度上工作并保留 stride 信息，避免因为非连续张量导致后续 kernel 退化。

(2) Sigmoid 在大正值处梯度饱和、大负值处接近零，应避免在 GLU 前接 LayerNorm 之外的剧烈缩放，否则门控会长期处于 $\sigma(b) \approx 1$ 的恒通状态，退化为线性层。

(3) 若与 dropout 联用，dropout 应作用在 $a \odot \sigma(b)$ 之后，而非分别作用于 $a$ 和 $b$；分通道 dropout 会破坏门控与值的相关性。

(4) 反向传播时 PyTorch 自动求导会同时反传到 $a$ 与 $b$，无需手写梯度。若手写 CUDA kernel，需注意 $\partial / \partial b$ 项需要保留 $a$ 与 $\sigma(b)$ 两个中间量。

### 8. 主要扩展方向

- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：系统比较 ReGLU、GeGLU、SwiGLU 等门函数替换，给出在 T5 上的实验证据。
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)：在 540B 参数规模上采用 SwiGLU FFN，作为 GLU 家族的标志性工程实践。
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)：全面切换到 SwiGLU + RMSNorm 的组合，推动该结构在开源生态中的普及。
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)：将 GLU 思想推广到 MoE 的门控路由，把"逐通道软开关"升级为"逐 token 选择专家"。


---

## 61. GELU Activation

- 难度：EASY
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/gelu

### 题目描述

实现 GELU 激活函数。

GELU（高斯误差线性单元）根据输入值平滑地进行门控，广泛用于 BERT 和 GPT 等 Transformer。

**签名:** `my_gelu(x) -> Tensor`

**参数:**
- `x` — 任意形状的输入张量

**返回:** 逐元素 GELU 激活，形状与输入相同

**约束:**
- 精确公式：`x * 0.5 * (1 + erf(x / sqrt(2)))`
- 必须与 `F.gelu` 误差在 1e-4 以内
- `gelu(0) = 0`

**示例:**

```python
import torch
x = torch.randn(4, 8)
out = my_gelu(x)
ref = torch.nn.functional.gelu(x)
# result shape: torch.Size([4, 8])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | GELU 输出，形状同输入；x · Φ(x)；Case 1 列出完整数值，Case 2 显示输出张量的均值
```

### 知识解析

## GELU 高斯误差线性单元

### 1. 提出背景

ReLU 在零点不可微、负半轴梯度恒为零，导致部分神经元"死亡"且分布右偏。dropout 则通过 Bernoulli 随机变量按概率屏蔽神经元，提供正则化但与激活解耦。该方法由 [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) 提出，将"按概率丢弃"与"激活"这两件事统一：用一个依赖输入幅值的概率决定"是否保留该神经元"，对大输入几乎确定保留、对小输入概率性丢弃，从而得到一条处处光滑的曲线。

考虑标准正态变量 $Z \sim \mathcal{N}(0, 1)$，则 $\Pr[Z \le x] = \Phi(x)$ 为标准正态 CDF。把这个概率作用到激活上，得到 GELU 的定义。

### 2. 核心思想

记 $\Phi$ 为标准正态 CDF：

$$\Phi(x) = \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

GELU 的精确形式：

$$\text{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

直觉上，每个神经元以概率 $\Phi(x)$ "保留自身值 $x$"、以概率 $1 - \Phi(x)$ "输出零"，最终取期望即得 $x \Phi(x)$。这一构造既继承了 ReLU 的"近似稀疏"特性（当 $x \ll 0$ 时 $\Phi(x) \to 0$），又通过光滑过渡避免了硬截断，处处可微。

### 3. 数学定义与近似

精确公式依赖误差函数 $\text{erf}$，在部分硬件上不便实现。原论文同时给出两种近似：

$$\text{GELU}_\text{tanh}(x) \approx 0.5\, x \left(1 + \tanh\left[\sqrt{\tfrac{2}{\pi}}\,(x + 0.044715\, x^3)\right]\right)$$

$$\text{GELU}_\text{sigmoid}(x) \approx x \cdot \sigma(1.702\, x)$$

常数 $\sqrt{2/\pi} \approx 0.7978845608$。三种形式在数值上相对误差小于 $10^{-4}$，PyTorch 的 `F.gelu` 默认使用精确 $\text{erf}$，`approximate='tanh'` 时切换到 tanh 形式。

求导可得：

$$\frac{d}{dx}\text{GELU}(x) = \Phi(x) + x\, \phi(x)$$

其中 $\phi(x) = \frac{1}{\sqrt{2\pi}}\exp(-x^2/2)$ 为标准正态 PDF。该导数在 $x = 0$ 处为 $0.5$，在 $x \to +\infty$ 时趋近 $1$，在 $x \to -\infty$ 时趋近 $0$，整体单调有界。

### 4. 关键设计

**(1) 用 CDF 作门控而非常数概率。**

dropout 用 Bernoulli($p$) 独立于输入，对所有神经元一视同仁；GELU 让保留概率依赖于 $x$，相当于"自适应 dropout"，正向激活强的神经元更可能被保留。这一性质让模型在不调度 dropout 的前提下，仍获得一定的正则化效果。

**(2) 全程光滑、最小值为负。**

GELU 在 $x \approx -0.75$ 处取得最小值约 $-0.17$，对应该曲线允许微弱的负输出。这使得损失曲面在零点附近更平滑，二阶导数有界，对 Adam 类自适应优化器友好。

**(3) tanh 近似与精确实现的权衡。**

精确 $\text{erf}$ 在 GPU 上由专用函数实现，速度通常与 $\tanh$ 相当；TPU 早期版本不支持 $\text{erf}$，因而 BERT/GPT-2 实现选择了 tanh 近似。换言之，"精确 vs 近似"主要由硬件兼容性决定，而非性能本身。

### 5. 数值与参数预算

GELU 是逐元素函数，不引入额外可学习参数，因此参数预算与 ReLU 完全一致。其计算开销主要来自 $\text{erf}$ 或 $\tanh$，相对于 ReLU 的纯比较运算多出大约 $4 \sim 6$ FLOPs/元素。对一个 $B = 32$、$S = 2048$、$d_\text{ff} = 11008$ 的 FFN 层，激活的 FLOPs 增量约为：

$$\Delta = 5 \cdot B S d_\text{ff} = 5 \cdot 32 \cdot 2048 \cdot 11008 \approx 3.6 \times 10^9$$

相对该层矩阵乘法 $2 \cdot B S d_\text{model} d_\text{ff}$ 项可忽略，因此在 Transformer 中切换激活函数几乎不影响整体训练吞吐。

### 6. 与其他激活的对比

| 激活 | 光滑性 | 负半轴 | 输出下界 | 关键模型 |
|---|---|---|---|---|
| ReLU | $C^0$（零点不可微） | 0 | $0$ | ResNet |
| LeakyReLU | $C^0$ | $\alpha x$ | $-\infty$ | YOLO |
| GELU | $C^\infty$ | 渐近至 0 | $\approx -0.17$ | BERT、GPT-2 |
| Swish | $C^\infty$ | 渐近至 0 | $\approx -0.28$ | EfficientNet |
| ELU | $C^1$ | $\alpha(e^x-1)$ | $-\alpha$ | 部分图像模型 |

### 7. 实现要点

(1) 直接调用 `torch.special.erf` 或 `math.erf` 即可获得数值稳定的实现，避免自行展开泰勒级数。

(2) 当使用 `approximate='tanh'` 时，应保留全部常数位数（$0.044715$ 与 $\sqrt{2/\pi}$），切勿四舍五入到 $0.0447$，否则在大批量训练后会与参考实现出现可观漂移。

(3) GELU 输出包含小幅负值，因此其后接 RMSNorm 与接 LayerNorm 在初始化方差上略有不同；现代 LLM 通常将 GELU 替换为 SwiGLU，搭配 RMSNorm 形成统一管线。

(4) GELU 在反向传播中需要保留输入 $x$ 以计算梯度，无法做 in-place 节省显存；若需极端节省可采用 `torch.utils.checkpoint` 重算。

### 8. 主要扩展方向

- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)：通过神经架构搜索发现 Swish $x \cdot \sigma(\beta x)$，与 GELU 形式高度相似。
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：将 GELU 嵌入 GLU 框架得到 GeGLU，并与 SwiGLU 一起被现代 LLM 大量采用。
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)：BERT 在 FFN 中默认使用 GELU，是该激活进入主流的标志性工作。
- [Mish: A Self Regularized Non-Monotonic Activation Function](https://arxiv.org/abs/1908.08681)：与 GELU 类似的光滑激活，用 $x \cdot \tanh(\text{softplus}(x))$ 替换。


---

## 62. FSDP Training Step

- 难度：HARD
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/fsdp-step

### 题目描述

实现简化版 FSDP（全分片数据并行）训练步骤。

FSDP 将模型参数分片到各 worker 以减少单设备内存。前向传播前，每个 worker all-gather 完整参数。反向传播后，梯度 reduce-scatter，每个 worker 只保留自己分片的梯度。

**签名:** `fsdp_step(param_shards, grad_fn, world_size) -> list[Tensor]`

**参数:**
- `param_shards` — `world_size` 个参数分片的列表（每个是扁平 1D 张量）
- `grad_fn` — 接收完整（未分片）参数张量，返回对应梯度的可调用对象
- `world_size` — 虚拟 worker 数量

**返回:** 更新后的参数分片列表（一步梯度更新，lr=0.01）

**步骤:**
1. All-gather：拼接分片得到完整参数
2. 通过 grad_fn(full_param) 计算梯度
3. Reduce-scatter：将梯度分成 world_size 块，每个 worker 保留自己的块
4. 更新每个分片：shard -= 0.01 * grad_shard

**示例:**

```python
import torch
world_size = 4
shard_size = 8
param_shards = [torch.randn(shard_size) for _ in range(world_size)]
def grad_fn(p):
    return torch.ones_like(p)
new_shards = fsdp_step(param_shards, grad_fn, world_size)
```

**测试样例格式：**

```input-schema
shard_size | int | 每个 shard 的元素数
param_shards | list | 每个 rank 的参数 shard 列表
full_param_ref | torch.Tensor | 完整参数参考（验证用）
grad_fn | callable | 计算 full param 的梯度
```

```output-schema
new_shards | torch.Tensor[] | 更新后的参数 shard 列表；每个 rank 持有 1/world_size 切片
```

### 知识解析

## FSDP：全分片数据并行的训练步

### 1. 提出背景

传统的数据并行（DDP）在每张 GPU 上保存一份完整的模型参数、梯度与优化器状态。以 Adam 类优化器为例，参数量为 $P$ 的模型需要：

$$M_\text{state} = (4 + 4 + 4 + 4)\,P = 16P\,\text{B}$$

即权重 4 字节、梯度 4 字节、一阶矩 4 字节、二阶矩 4 字节。当 $P = 7 \times 10^{10}$ 时 $M_\text{state} \approx 1.12\,\text{TB}$，单张 80 GB 显卡无法承载。即便采用 Mixed Precision，仍需保留 fp32 主权重，单卡显存依然不足以承载训练。

FSDP 的目标是把这份 $16P$ 的内存按 $N$ 张 GPU 均匀切分，使单卡显存占用降至 $16P / N$ 量级，让单卡有效容纳更大模型。

### 2. 核心思想

该方法的概念来自 [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)，PyTorch 实现细节由 [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) 给出。

核心思想：参数、梯度与优化器状态在 $N$ 个 worker 之间**分片**而非复制；只有在进行计算时才临时通过 all-gather 拼装出完整张量，计算完成立即释放；反向传播得到完整梯度后用 reduce-scatter 重新切回各 worker 自己负责的那一片。

形式化地，记 worker 数为 $N$，第 $i$ 个 worker 持有参数切片 $\theta^{(i)} \in \mathbb{R}^{P/N}$，则全局参数 $\theta = \text{concat}(\theta^{(0)}, \dots, \theta^{(N-1)})$。

### 3. 数学定义

以一步训练为例，FSDP 的逻辑步骤如下：

1. All-gather：$\theta \leftarrow \text{AllGather}(\theta^{(0)}, \dots, \theta^{(N-1)})$，每个 worker 临时持有完整的 $\theta$。
2. 前向：$y = f(\theta, x)$，损失 $\mathcal{L}(y)$。
3. 反向：得到全局梯度 $g = \partial \mathcal{L} / \partial \theta$。
4. Reduce-scatter：$g^{(i)} = \text{ReduceScatter}(g)$，每个 worker 仅保留对应切片的梯度。
5. 优化器更新：$\theta^{(i)} \leftarrow \theta^{(i)} - \eta \cdot g^{(i)}$。

在简化的单进程模拟中，将参数切片列表拼起来即可获得完整参数：

$$\theta_\text{full} = \text{cat}(\theta^{(0)}, \theta^{(1)}, \dots, \theta^{(N-1)})$$

更新后再用 `chunk(N)` 切回 $N$ 个切片。这与真实 FSDP 的语义一致，区别只在于是否走 NCCL 通信。

### 4. 关键设计

**(1) 通信与计算的重叠。**

All-gather 与 reduce-scatter 各自的通信量为 $P/N$，总通信量与 DDP 的 AllReduce（$2P/N$）相同，并未引入额外带宽开销。FSDP 通过 prefetch 在前一层计算时预取下一层的参数，使通信被计算掩盖。

**(2) Sharding 粒度。**

FSDP 以「unit」为单位进行分片，常见选择是把每个 Transformer block 作为一个 unit。粒度过细会导致通信频繁、调度开销增大；粒度过粗会让单次 all-gather 显存占用过高。

**(3) 与 Mixed Precision 的协同。**

参数分片在 bf16 上完成，可让通信量进一步减半；优化器状态保留 fp32 以保证数值稳定。

### 5. 显存收益

以 7B 模型、$N = 4$ 卡为例：

$$M_\text{DDP} = 16P = 16 \times 7 \times 10^9\,\text{B} = 112\,\text{GB（每卡）}$$

$$M_\text{FSDP} = 16P / N = 28\,\text{GB（每卡）}$$

再叠加 activation checkpointing，单卡显存可以装下激活与一些临时缓存。$N$ 越大，FSDP 的内存优势越显著，是当前 70B 量级以上模型训练的标准选择。

### 6. 与相关方法对比

| 方法 | 参数 | 梯度 | 优化器状态 | 通信量 |
|---|---|---|---|---|
| DDP | 复制 | 复制 | 复制 | $2P/N$ |
| ZeRO-1 | 复制 | 复制 | 分片 | $2P/N$ |
| ZeRO-2 | 复制 | 分片 | 分片 | $2P/N$ |
| FSDP / ZeRO-3 | 分片 | 分片 | 分片 | $3P/N$ |

ZeRO-3 与 FSDP 在概念上一致，差别在工程实现：DeepSpeed 提供 ZeRO，PyTorch 提供 FSDP。

### 7. 实现要点

(1) 每个 unit 的参数在 all-gather 之后必须及时释放，否则峰值显存等同于 DDP。

(2) Reduce-scatter 前需要对梯度做 `1/N` 缩放，等价于 DDP 的平均梯度语义；本题示例直接对完整梯度做 SGD 更新后再 chunk，效果等价。

(3) Checkpoint 保存时需先将分片拼回完整参数（或保存分片状态字典），加载时按相同切分恢复。

(4) 与 Activation Checkpointing 联用时，前向期间释放的中间激活会在反向重新计算，而此时所需的参数恰好已经被 all-gather 出来，时机吻合。

### 8. 主要扩展方向

- [ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)：把优化器状态卸载到 CPU，进一步节省 GPU 显存。
- [ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857)：将参数与激活卸载到 NVMe，单机训练万亿参数模型。
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)：FSDP 在 PyTorch 中的工程实现细节、与 TP/PP 的组合。

FSDP 已成为 LLM 训练显存优化的事实标准，与 Tensor Parallel、Pipeline Parallel 一起构成 3D 并行的基础。


---

## 63. Focal Loss

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/focal-loss

### 题目描述

实现用于处理分类任务中类别不平衡问题的 Focal Loss。

Focal Loss 降低简单样本的权重，使模型专注于困难样本。它由 RetinaNet 在密集目标检测中提出。

**签名:** `focal_loss(logits, targets, alpha=0.25, gamma=2.0) -> Tensor`

**参数:**
- `logits` — 原始类别分数，形状 (N, C)
- `targets` — 整数类别索引，形状 (N,)
- `alpha` — 加权因子（标量）
- `gamma` — 聚焦参数；值越大，对简单样本的降权越强

**返回:** 标量均值损失

**公式:**
```
FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
```
其中 `p_t = softmax(logits)[i, targets[i]]`

**约束:**
- 手动计算 softmax（不得使用 `F.*`）
- 使用数值稳定的 softmax（exp 前减去最大值）
- 返回批次上的均值

**示例:**

```python
import torch
logits = torch.randn(8, 5)
targets = torch.randint(0, 5, (8,))
loss = focal_loss(logits, targets)
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits，形状 (N, C)
targets | torch.Tensor | 目标 id，形状 (N,)
alpha | float | 类别权重
```

```output-schema
loss | torch.Tensor | 标量 Focal 损失；α·(1-p)^γ·-log(p)
```

### 知识解析

## Focal Loss

### 1. 提出背景

密集目标检测（如 RetinaNet 的 $10^5$ 个 anchor）中，每张图像绝大多数 anchor 属于背景类，前景与背景的样本比例可达 $1:1000$ 量级。在标准交叉熵下，背景样本数虽多但单个损失数值较小（因为容易被正确分类），但其总和仍主导梯度方向，导致模型偏向预测背景，前景检测能力不足。

考虑一个简化场景：前景样本 $100$ 个，预测概率 $p = 0.3$，单样本交叉熵 $-\log 0.3 \approx 1.20$；背景样本 $10^5$ 个，预测概率 $p = 0.95$，单样本交叉熵 $-\log 0.95 \approx 0.051$。前景总损失 $120$，背景总损失 $5100$，背景损失占比 $97.7\%$，前景的优化信号被淹没。

常规缓解手段包括 hard negative mining、OHEM（Online Hard Example Mining），但这些需要离线/在线挑选样本，破坏了端到端训练流。Focal Loss 提供了一种全微分、无超参挑样本的替代方案。

### 2. 核心思想

Focal Loss 由 [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) 提出，核心思想是在交叉熵前乘上一个调制因子 $(1 - p_t)^\gamma$，其中 $p_t$ 是模型对正确类别的预测概率：

$$\text{FL}(p_t) = -\alpha_t\, (1 - p_t)^\gamma\, \log(p_t)$$

该因子在 $p_t \to 1$（容易样本）时趋于 $0$，对损失做强抑制；在 $p_t \to 0$（困难样本）时趋于 $1$，保留完整损失。$\gamma$ 控制抑制强度，论文默认 $\gamma = 2$。

这一形式让 Focal Loss 自适应地把梯度预算分配给困难样本，不需要显式挑选 hard examples。

### 3. 数学定义

给定 logits $z \in \mathbb{R}^{N \times C}$ 与目标类别 $y \in \{0, \dots, C-1\}^N$。先做 softmax：

$$p_{i,c} = \frac{\exp(z_{i,c})}{\sum_{c'} \exp(z_{i,c'})}$$

记 $p_t^{(i)} = p_{i, y_i}$ 为样本 $i$ 对正确类别的预测概率。Focal Loss 定义为：

$$\mathcal{L}_\text{FL} = -\frac{1}{N}\sum_{i=1}^{N} \alpha\, (1 - p_t^{(i)})^\gamma\, \log(p_t^{(i)})$$

其中 $\alpha \in [0, 1]$ 为类别加权因子，$\gamma \ge 0$ 为聚焦参数。当 $\alpha = 1$、$\gamma = 0$ 时退化为标准交叉熵。

二分类形式（原论文实际使用）：以 sigmoid 概率 $p = \sigma(z)$ 表示，定义 $p_t = p$（若 $y = 1$）或 $1 - p$（若 $y = 0$），$\alpha_t = \alpha$ 或 $1 - \alpha$，公式形式一致。

### 4. 关键设计

**(1) 调制因子 $(1 - p_t)^\gamma$ 的衰减率。** 取 $\gamma = 2$，对比 $p_t = 0.9$ 与 $p_t = 0.5$：

$$\frac{(1 - 0.9)^2}{(1 - 0.5)^2} = \frac{0.01}{0.25} = 0.04$$

即容易样本（$p_t = 0.9$）的损失被压缩到困难样本（$p_t = 0.5$）的 $4\%$，相对权重提升 $25\times$。

**(2) $\gamma$ 的选择。** 论文实验 $\gamma \in \{0, 0.5, 1, 2, 5\}$，发现 $\gamma = 2$ 在 COCO 上最优。$\gamma$ 过大会过度抑制中等难度样本；$\gamma$ 过小退化为普通 CE。

**(3) $\alpha$ 与 $\gamma$ 的耦合。** 单独使用 $\alpha$ 加权正样本可缓解类别不均衡但无法解决"易难样本不均衡"。原论文给出 $\alpha = 0.25$、$\gamma = 2$ 的组合：使用较小的 $\alpha$ 反而是因为 $\gamma = 2$ 已经偏向了少数难例（多为正样本），需要小 $\alpha$ 抑制过度倾斜。

**(4) 数值稳定性。** 直接计算 $(1 - p_t)^\gamma$ 与 $\log p_t$ 在 $p_t \to 0$ 时 log 项发散，但 $(1 - p_t)^\gamma \to 1$ 保留发散信号；$p_t \to 1$ 时 log 项为 $0$、调制因子为 $0$，整体为 $0$。实现时应使用 log-softmax 直接得到 $\log p_t$，避免 `softmax → log` 的精度损失。

### 5. 复杂度

相对交叉熵，Focal Loss 仅多了一次 `(1 - pt).pow(gamma)` 的元素运算，复杂度增量为 $O(N)$，相对 softmax 的 $O(NC)$ 可忽略。

### 6. 实现要点

(1) 先计算 `log_probs = F.log_softmax(logits, dim=-1)`，再 `log_pt = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)`，最后通过 `pt = log_pt.exp()` 恢复概率，避免对概率取 log 的精度损失。

(2) `(1 - pt) ** gamma` 中 `pt` 必须保留梯度（不要 detach），否则调制因子退化为静态权重，失去聚焦效果。

(3) 多分类下 $\alpha$ 可为标量或每类向量；后者写作 $\alpha[y_i]$ 实现类别相关的加权。

(4) 训练初期由于模型未收敛，$p_t$ 普遍较低，所有样本的调制因子都接近 $1$，Focal Loss 与交叉熵接近；随训练进行，简单样本 $p_t$ 升高后调制因子下降，差异显现。

(5) 偏置初始化：原论文建议 RetinaNet 最后一层 bias 初始化为 $b_0 = -\log((1-\pi)/\pi)$、$\pi = 0.01$，使训练初期前景类输出概率为 $0.01$，避免大量负样本主导早期损失。

### 7. 与相关方法对比

| 方法 | 思路 | 端到端可微 | 超参数 |
|---|---|---|---|
| CE | 无加权 | 是 | 无 |
| Weighted CE | 类别静态权重 $\alpha$ | 是 | $\alpha$ |
| OHEM | 选取损失最大的 $K$ 个样本 | 否（硬挑选） | $K$ |
| Focal Loss | 调制因子 $(1-p_t)^\gamma$ | 是 | $\alpha, \gamma$ |

### 8. 主要扩展方向

- [Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection](https://arxiv.org/abs/2006.04388)：把分类质量与定位质量统一为连续 IoU-aware 标签，扩展 Focal Loss 至连续标签场景。
- [Varifocal Loss](https://arxiv.org/abs/2008.13367)：非对称 focal，正样本使用连续 IoU 作为权重，负样本沿用 focal 调制。
- [Class-Balanced Loss Based on Effective Number of Samples](https://arxiv.org/abs/1901.05555)：从样本有效数角度推导类别权重，可与 Focal Loss 组合用于长尾分类。


---

## 64. Flow Matching Loss

- 难度：EASY
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/flow-matching

### 题目描述

实现流匹配训练损失——Stable Diffusion 3、Flux 和 Sora 背后的生成建模范式。

流匹配训练神经网络预测速度场，将噪声沿直线路径传输到数据。在任意插值点处，目标速度就是从噪声指向数据的方向。

**签名:** `flow_matching_loss(model_output, x0, x1, t) -> Tensor`

**参数:**
- `model_output` — 预测速度 v_θ(x_t, t)，形状 (B, D)
- `x0` — 噪声样本，形状 (B, D)
- `x1` — 数据样本，形状 (B, D)
- `t` — [0, 1] 内的时间步，形状 (B,)

**返回:** 标量 MSE 损失

**公式:**
- 目标速度：`u_t = x1 - x0`（从噪声到数据的直线方向）
- 损失：`mean(||model_output - u_t||²)`

注意：插值点 `x_t = t * x1 + (1 - t) * x0` 在调用模型前已在外部计算；`t` 在此仅为接口完整性而传入。

**示例:**

```python
import torch
B, D = 4, 32
model_output = torch.randn(B, D)
x0 = torch.randn(B, D)
x1 = torch.randn(B, D)
t = torch.rand(B)
loss = flow_matching_loss(model_output, x0, x1, t)
```

**测试样例格式：**

```input-schema
model_output | torch.Tensor | 参数 model_output
x0 | torch.Tensor | 参数 x0
x1 | torch.Tensor | 参数 x1
t | torch.Tensor | 参数 t
```

```output-schema
loss | torch.Tensor | 标量 MSE 损失；‖v_pred - (x1 - x0)‖²
```

### 知识解析

## Flow Matching 损失

### 1. 提出背景

扩散模型通过随机微分方程（SDE）描述「数据 → 噪声」与「噪声 → 数据」两个方向，反向采样依赖学到的 score function。其训练目标 score matching 隐含一个噪声层级的复杂期望，调度（noise schedule）设计敏感，且生成轨迹是弯曲的，需要数十到数百步去噪。

[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) 提出另一种生成建模思路：将「噪声 → 数据」视为连续时间的常微分方程（ODE），

$$\frac{d x_t}{dt} = v(x_t, t),\qquad t \in [0, 1]$$

学习目标变为「速度场 $v$」而非「噪声 $\epsilon$」或「score $\nabla \log p$」。配合 **rectified / linear path**（直线插值路径），生成轨迹被强行拉直，少数 ODE 求解步即可达到 DDIM 数十步的效果。Stable Diffusion 3、Flux、Sora 等模型均采用 Flow Matching 作为训练目标。

### 2. 核心思想

设噪声分布 $p_0 = \mathcal{N}(0, I)$、数据分布 $p_1$。选择一族连接 $p_0$ 与 $p_1$ 的概率路径 $\{p_t\}_{t \in [0,1]}$，使其在端点处满足 $p_{t=0} = p_0$、$p_{t=1} = p_1$。每条路径对应一个生成速度场 $u_t$，满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t u_t) = 0$。

最简单的构造为**条件最优传输路径**：在给定 $x_0, x_1$ 时，路径取直线，速度恒为 $x_1 - x_0$。

$$x_t = (1-t)\,x_0 + t\,x_1,\qquad u_t(x_t | x_0, x_1) = x_1 - x_0$$

训练目标是回归条件速度场：

$$\mathcal{L}_\text{FM}(\theta) = \mathbb{E}_{t, x_0, x_1}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right]$$

其中 $t \sim U(0, 1)$、$x_0 \sim p_0$、$x_1 \sim p_1$。该期望具有无偏性：尽管模型只看到条件路径，最终学到的 $v_\theta$ 在期望意义下匹配边缘速度场 $u_t(x)$。

### 3. 数学定义

输入张量 $x_0, x_1 \in \mathbb{R}^{B \times D}$（数据维度 $D$ 可为图像 latent 的 $C \times H \times W$ 展平），时间步 $t \in [0, 1]^B$。先按外部计算的插值点

$$x_t = (1 - t)\cdot x_0 + t\cdot x_1$$

调用模型得 $v_\theta(x_t, t) \in \mathbb{R}^{B \times D}$。目标速度：

$$u_t = x_1 - x_0$$

损失：

$$\mathcal{L} = \frac{1}{B D}\sum_{i, d}(v_\theta - u_t)^2_{i, d}$$

参考实现接口仅接受 `model_output, x0, x1, t`（不在函数内做插值），直接对差值取 MSE。

### 4. 关键设计

**(1) 直线路径与「rectified」性质。** 选择 $x_t = (1-t)x_0 + t x_1$ 是 Flow Matching 最常见的具体化，[Rectified Flow](https://arxiv.org/abs/2209.03003) 单独提出此构造。直线路径意味着 ODE 解曲线在「最优条件下」就是直线，求解所需步数极少。注意：**学到的边缘速度场** 并不严格让所有起点沿直线到达终点，因此 reflow（反复用模型自身重新生成 $(x_0, x_1)$ 对训练）可以进一步把路径拉直。

**(2) MSE 形式的简洁性。** Flow Matching 损失没有时间步相关的权重系数（不像 SNR-weighted DDPM）。在直线路径下，$\|x_1 - x_0\|^2$ 的尺度本身近似常数（约 $D$，因为 $x_0$ 是单位正态），损失对 $t$ 的方差较小，训练稳定。

**(3) 与扩散损失的关系。** 在高斯路径与 DDPM 调度下，Flow Matching 损失与 $\epsilon$-prediction 的 score matching 等价（可通过变量替换证明）。Flow Matching 的优势在于「目标更明确、路径可设计」，而非数学上的新东西。

**(4) Classifier-free guidance。** 与扩散模型类似，通过在训练时以一定概率丢弃条件信号、推理时融合有条件与无条件预测：

$$\hat v = (1 + w)\,v_\theta(x_t, t, c) - w\,v_\theta(x_t, t, \emptyset)$$

guidance scale $w$ 通常取 $3$–$7.5$。

### 5. 采样与复杂度

训练完毕的 $v_\theta$ 可用任意 ODE 求解器采样。最简单的 Euler：

$$x_{t + \Delta t} = x_t + \Delta t\cdot v_\theta(x_t, t)$$

直线路径下 $N = 4$–$16$ 步即可生成高质量图像，相比 DDIM 的 50 步、DDPM 的 1000 步进一步加速。理论上 reflow 一次后单步采样也能给出可观结果，这也是 Stable Diffusion 3 Turbo 等单步生成模型的训练基础。

总采样 FLOPs 为 $N \cdot C_\text{model}$，对 SD3 / Flux 量级模型而言，$N = 4$ 的单图生成约在 200 ms。

### 6. 与扩散损失的对比

| 维度 | DDPM ($\epsilon$-pred) | Flow Matching (linear) |
|---|---|---|
| 目标 | 预测噪声 $\epsilon$ | 预测速度 $x_1 - x_0$ |
| 路径 | 由 $\bar\alpha_t$ 决定，弯曲 | 直线 |
| 调度 | 必须设计 (linear/cosine) | 隐含于 $t$ 采样分布 |
| 损失权重 | 需要 SNR weighting | 几乎不需要 |
| 采样步数 | 50–1000 | 4–25 |
| 代表模型 | SD1.5、SDXL | SD3、Flux、Sora |

### 7. 在多模态生成中的应用

Stable Diffusion 3（[Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206)）将 Flow Matching 与 DiT 架构结合，使用 logit-normal 时间分布替代均匀采样，在大模型规模下显著优于扩散基线。Sora、Flux 等视频/图像基础模型均沿用同一思路。Flow Matching 也被推广到非欧几里得空间（Riemannian Flow Matching）与离散数据（Discrete Flow Matching）。

### 8. 实现要点

(1) 时间 $t$ 的采样分布对最终质量影响显著。[Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206) 提出 logit-normal 采样 $t = \sigma(\xi)$、$\xi \sim \mathcal{N}(0, 1)$，让训练更聚焦于中段时间步。

(2) 参考实现接口中的 `t` 仅为接口完整性，函数体不使用；实际的 $x_t = (1-t)x_0 + t x_1$ 在调用前已经计算好。注意训练循环里 $t$ 必须为每个样本独立采样，不是 batch 共享标量。

(3) `MSE` 默认对所有元素求平均（reduction='mean'），与 `||·||²` 的 batch 平均一致。如果使用 `reduction='sum'` 须额外除以 $B \cdot D$ 保持尺度可比。

(4) `x0` 通常 detach（不需要梯度），但在 reflow 训练时 $x_0$ 来自上一轮模型生成，要确保其无梯度，否则会形成训练环路。

(5) 大 batch 训练时建议把 $x_0, x_1$ 与 $t$ 转为相同 dtype（fp16/bf16），避免混合精度下的隐式上转损耗。

### 9. 主要扩展方向

- [Rectified Flow: A Marginal Preserving Approach to Optimal Transport](https://arxiv.org/abs/2209.14577)：reflow 操作，把弯曲的边缘速度场逐步拉直，单步生成可行。
- [Stochastic Interpolants: A Unifying Framework for Flows and Diffusions](https://arxiv.org/abs/2303.08797)：把 Flow Matching 与 score-based 方法统一为更一般的概率路径。
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206)：SD3 的训练论文，提出 logit-normal 时间采样与多模态 DiT。
- [Riemannian Flow Matching on General Geometries](https://arxiv.org/abs/2302.03660)：在球面、SO(3) 等流形上构造 Flow Matching。
- [Consistency Flow Matching](https://arxiv.org/abs/2407.02398)：在 Flow Matching 中引入一致性损失，进一步压缩采样步数。

Flow Matching 已成为新一代生成式基础模型的默认训练目标，是从「扩散模型」过渡到「连续归一化流」的关键工程化路径。


---

## 65. Flash Attention (Tiled)

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/flash-attention

### 题目描述

实现分块（Flash）注意力与在线 softmax。

Flash 注意力将 Q/K/V 分块处理以减少内存使用，利用在线 softmax 技巧在分块间保持数值正确性。

**签名:** `flash_attention(Q, K, V, block_size=32) -> Tensor`

**参数:**
- `Q`, `K`, `V` — 输入张量 (B, S, D)
- `block_size` — 分块大小

**返回:** 注意力输出 (B, S, D)，与标准注意力数值一致

**约束:**
- 必须与标准 softmax 注意力数值匹配
- 处理非对齐序列长度（S 不能被 block_size 整除）
- 结果不受 block_size 选择影响

**示例:**

```python
import torch, math
B, S, D = 2, 16, 8
Q = torch.randn(B, S, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
out = flash_attention(Q, K, V, block_size=4)
scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(D)
ref = torch.bmm(torch.softmax(scores, dim=-1), V)
# result shape: torch.Size([2, 16, 8])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | FlashAttention 输出，形状 (B, S, D)；分块在线 softmax，与标准 attention 数值一致
out.mean() | float | @expected 中以输出张量的均值作为可核实的代表数值
```

### 知识解析

## Flash Attention：分块在线 softmax

### 1. 提出背景

标准注意力的算力开销是 $O(S^2 d)$，看起来只比序列长度差一个二次方因子；但真正卡住训练吞吐的是**显存与带宽**：

$$M_\text{attn} = B \cdot h \cdot S^2 \cdot \text{dtype}$$

$B=1, h=16, S=8192, \text{dtype}=2\,\text{B}$ 时 $M_\text{attn} \approx 2.15\,\text{GB}$。这块矩阵需写到 HBM、被 softmax 读回、写回、再被 $AV$ 读取——三次往返 HBM 的带宽占比远超实际 FLOPs。

[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) 的核心观察：注意力的瓶颈是 IO 而非算力。把 Q/K/V 切块进 SRAM、在 SRAM 中完成 $QK^\top$、softmax、$AV$ 整条流水线，永远不向 HBM 写出完整的 $S \times S$ 注意力矩阵，就能把显存复杂度从 $O(S^2)$ 降到 $O(S)$，速度提升 2–4 倍。输出与朴素实现**逐元素数值一致**，不是近似。

### 2. 在线 softmax 数学

K/V 沿序列维切大小 $B_c$ 的块，Q 切大小 $B_r$ 的块。对固定 Q 块 $Q_i$ 遍历 K/V 块 $j$，维护累计最大值 $m^{(j)}$、配分函数 $\ell^{(j)}$、输出 $O^{(j)}$。第 $j$ 步：

$$S_{ij} = Q_i K_j^\top / \sqrt{d_k},\quad m^{(j)} = \max(m^{(j-1)}, \max_\text{col} S_{ij})$$
$$P_{ij} = \exp(S_{ij} - m^{(j)}),\quad \ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \sum_\text{col} P_{ij}$$
$$O^{(j)} = e^{m^{(j-1)} - m^{(j)}} O^{(j-1)} + P_{ij} V_j$$

遍历完所有 K/V 块后归一化 $O = O^{(T_c)} / \ell^{(T_c)}$。整个过程只在 SRAM 内累加 $m, \ell, O$，永远不分配 $S \times S$ 矩阵。数学合法性来自 softmax 的平移不变 $e^{x_i}/\sum e^{x_j} = e^{x_i - c}/\sum e^{x_j - c}$：每次更新最大值相当于把历史中间结果按新基准重缩放，等价于一次性算完再 softmax。

### 3. 关键设计

**(1) 选块大小匹配 SRAM。**

A100 的 L1/共享内存约 192 kB/SM，bf16 每元素 2 B。常见 $B_r = B_c = 64$ 或 $128$，让 $Q_i, K_j, V_j$ 加中间张量能放进单 SM 的 SRAM。

**(2) 反向传播走分块重计算。**

保存正向得到的 $m, \ell, O$，反向时再次分块重做 $QK^\top$ 与 softmax，用约 1.5 倍正向算力换 0 注意力矩阵显存。

**(3) 与因果掩码的协同。**

Flash Attention 2/3 在内核中跳过因果掩码下整块屏蔽的右上三角（$j > i$ 的块），既省 IO 又省 FLOPs。

**(4) 数值一致性。**

在线 softmax 每次重缩放，浮点误差与一次性计算差异 $\le 10^{-6}$（fp32 累加），实际可视为完全一致。

### 4. 复杂度对比

| 项目 | 朴素 | Flash Attention |
|---|---|---|
| FLOPs | $O(S^2 d)$ | $O(S^2 d)$ |
| HBM 读写 | $O(S^2 + S d)$ | $O(S d)$ |
| 中间显存 | $O(S^2)$ | $O(S)$ |
| Wall-clock | IO bound | 快 2–4x |

FLOPs 没减少，但 HBM 带宽消耗减少一个量级。

### 5. 参考实现要点

```python
out = torch.zeros_like(Q); m = torch.full((B, S, 1), -inf); l = torch.zeros(B, S, 1)
for j in range(0, S, block_size):
    Kj, Vj = K[:, j:j+block_size], V[:, j:j+block_size]
    Sij = (Q @ Kj.transpose(-2, -1)) * scale
    m_new = torch.maximum(m, Sij.max(-1, keepdim=True).values)
    Pij = torch.exp(Sij - m_new); alpha = torch.exp(m - m_new)
    l = alpha * l + Pij.sum(-1, keepdim=True)
    out = alpha * out + Pij @ Vj
    m = m_new
return out / l
```

(1) `m` 初始 $-\infty$，`l` 初始 0；首块 `alpha = 0`，旧累计被丢弃。

(2) `block_size` 不整除 $S$ 时尾块自动短一些，不影响正确性。

(3) 教学实现仍显式分配 $Q$ 等张量；真正显存收益靠 CUDA kernel 在 SRAM 内闭合循环。

### 6. 实现层面注意点

(1) PyTorch 2.0 起 `F.scaled_dot_product_attention` 内置 Flash 后端。

(2) 训练 7B+ 模型时 Flash Attention 几乎必备；关闭它会让 $S \ge 4096$ 训练 OOM。

(3) Flash 2 优化 work partition；Flash 3 针对 Hopper 利用 TMA 与 warp-specialization。

(4) 兼容 GQA：传 $h_{kv} < h$，内核内部自动 head 复制。

(5) bf16/fp16 训练时累加器仍应是 fp32。

### 7. 与相关方法对比

| 方法 | 思想 | 显存 | 是否近似 |
|---|---|---|---|
| 标准 Attention | 全矩阵 | $O(S^2)$ | 否 |
| Flash Attention 1/2/3 | 分块 + 在线 softmax | $O(S)$ | 否 |
| Linear Attention | 核特征映射 | $O(S d^2)$ | 是 |
| Sliding Window | 稀疏 mask | $O(S w)$ | 是（截断长程） |

### 8. 主要扩展方向

- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)：work partition 优化。
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)：面向 H100 的异步执行与 fp8。
- [Flash-Decoding for Long-Context Inference](https://arxiv.org/abs/2311.05908)：长上下文推理的 KV 分片并行。
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)：在线 softmax 扩到跨设备并行。

Flash Attention 把算注意力从带宽受限拉回算力受限，是 2022 年后长上下文训练的事实标准。


---

## 66. Encoder-Decoder 交叉注意力

- 难度：MEDIUM
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/encoder-decoder-attention

### 题目描述

实现 Encoder-Decoder 交叉注意力层。

在 Seq2Seq 模型中，Decoder 通过交叉注意力关注 Encoder 的输出。

**签名:** `encoder_decoder_attention(decoder_hidden, encoder_output, d_model, num_heads) -> Tensor`

**参数:**
- `decoder_hidden` — Decoder 隐藏状态 (B, T, D)，Q 的来源
- `encoder_output` — Encoder 输出 (B, S, D)，K/V 的来源
- `d_model` — 模型维度
- `num_heads` — 注意力头数

**返回:** 注意力输出 (B, T, D)

**约束:**
- Q 来自 decoder_hidden，K/V 来自 encoder_output
- 多头缩放点积注意力
- 无因果掩码（decoder 可以看到 encoder 所有位置）

**示例:**

```python
import torch

B, T, S, D = 2, 8, 20, 64
dec = torch.randn(B, T, D)
enc = torch.randn(B, S, D)
output = encoder_decoder_attention(dec, enc, D, num_heads=8)
# output.shape = (2, 8, 64)
```

**测试样例格式：**

```input-schema
decoder_hidden | torch.Tensor | 参数 decoder_hidden
encoder_output | torch.Tensor | 参数 encoder_output
```

```output-schema
out | torch.Tensor | encoder-decoder 注意力输出，形状 (B, S_dec, D)
out.mean() | float | @expected 中以输出张量的均值作为可核实的代表数值
```

### 知识解析

## Encoder-Decoder 交叉注意力

### 1. 提出背景

机器翻译、摘要、语音识别等任务的本质是 Seq2Seq：把一个源序列映射为另一个目标序列。早期 RNN encoder–decoder 用一个固定向量传递所有源端信息，长句翻译时严重失真；[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) 用加性注意力首次让 decoder 每一步都去看 encoder 全部隐状态。[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 沿用这一思想并以缩放点积形式实现，decoder 每一层包含 masked self-attention、encoder–decoder cross-attention、前馈 FFN 三个子层，本文聚焦第二段。

### 2. 数学定义

设 encoder 输出 $H_\text{enc} \in \mathbb{R}^{B \times S \times d}$，decoder 当前层输入 $H_\text{dec} \in \mathbb{R}^{B \times T \times d}$：

$$Q = H_\text{dec} W^Q,\quad K = H_\text{enc} W^K,\quad V = H_\text{enc} W^V$$

reshape 到 $(B, h, *, d_k)$ 后做缩放点积注意力：

$$O = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_\text{pad}\right) V$$

$M_\text{pad}$ 屏蔽 encoder 输入中的 padding；通常不施加因果掩码——decoder 任意位置都能看到 encoder 任意位置。最后经 $W^O$ 输出 $(B, T, d)$。

### 3. 关键设计

**(1) 信息流的不对称性。**

decoder 内部 self-attention 必须因果以保证训练与推理等价；cross-attention 是一次"信息瓶颈到信息池"的查询，decoder 的第 $t$ 个 query 不需要遵守"只看 encoder 第 $t$ 个之前"的限制——目标序列与源序列的位置一般不存在对齐顺序。翻译中尤为明显：英语 "blue car" 对应法语 "voiture bleue"，词序相反。

**(2) K/V 在每一层都重新投影但跨步只算一次。**

不同 decoder 层关注源端的不同语义层级（句法层关注词形对齐、深层关注同指/角色），$W^K, W^V$ 不在层间共享。但同一层内的 $W^K H_\text{enc}, W^V H_\text{enc}$ 在解码 $T$ 步时只随 batch 改变，可在第一步缓存。

**(3) Q 头数与 K/V 头数相等。**

cross-attention 通常采用标准 MHA，没有 GQA/MQA 的必要——encoder 在每步推理中只占常量计算量，KV cache 不随 decoder 步数增长，瓶颈在 decoder 自注意力侧。

**(4) 残差与归一化的位置。**

与 self-attention 一致，cross-attention 子层用残差 + LayerNorm。decoder 单层伪代码：

```python
h = h + self_attn(LN(h))           # 因果
h = h + cross_attn(LN(h), enc_out) # Q=dec, K/V=enc
h = h + ffn(LN(h))
```

### 4. 推理优化

(1) **encoder 一次前向**：encoder 在解码过程中输入不变，单独执行一次得到 $H_\text{enc}$，整个 decoder 循环复用。

(2) **K/V 预计算**：每个 decoder 层的 $K, V$ 缓存为 `enc_kv_cache[layer]`。

(3) **decoder self-attn 仍需 KV cache 增量**：每步把新 token 的 $k_t, v_t$ 追加到本层 self-attn 的 KV cache。

(4) **总 KV cache 体积**：

$$M_\text{kv} = L \cdot 2 S d \cdot \text{dtype} + L \cdot 2 T d \cdot \text{dtype}$$

encoder 侧占用与 $S$ 成正比的常量显存，不随 $T$ 增长。

### 5. 复杂度

每生成一个 decoder token 调用一次 cross-attention：

$$\text{Cost per step} = O(d^2) + O(S d)$$

$O(d^2)$ 是 query 投影，$O(S d)$ 是与 $S$ 个 K/V 做点积。整轮生成 $T$ 步总开销 $O(T (d^2 + S d))$，与 decoder self-attn 的 $O(T^2 d)$ 互补——前者主导短目标+长源（长文档摘要），后者主导长目标（长篇生成）。

### 6. 与其他多模态连接方式对比

| 连接方式 | 描述 | 典型模型 |
|---|---|---|
| Encoder–decoder cross-attention | decoder Q-encoder K/V | T5、BART、Whisper |
| Q-Former | 少量 latent query 跨模态做 cross-attention | BLIP-2 |
| Gated cross-attention | 冻结 LM 中插入门控交叉注意力 | Flamingo |

### 7. 实现要点

(1) encoder padding mask 形状 `(B, S)` 需广播到 `(B, 1, 1, S)` 才能与 `(B, h, T, S)` 的 scores 相加。

(2) 跨模态时若 $d_\text{enc} \ne d_\text{model}$，在入口处加 `Linear(d_\text{enc}, d_\text{model})`。

(3) dropout 放在 attention weights 之后、$AV$ 之前。

(4) 所有 decoder 层共享同一份 $H_\text{enc}$，但每层有独立的 $W^K, W^V$。

(5) beam search 时 encoder 输出需 `repeat_interleave(num_beams, dim=0)`。

### 8. 主要扩展方向

- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)：T5 把所有 NLP 任务统一为 text-to-text，cross-attention 是核心连接结构。
- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)：Whisper 以 encoder–decoder 结构处理音频到文本。
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)：gated cross-attention 让冻结 LM 接收视觉编码。
- [BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461)：与 T5 类似的 encoder–decoder 预训练范式。

encoder–decoder cross-attention 是把"理解"与"生成"衔接起来的标准接口，至今仍是 Seq2Seq 与多模态系统中最直接、最稳定的桥接方式。


---

## 67. Embedding Layer

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/embedding

### 题目描述

实现嵌入查找层（nn.Module）。

嵌入层通过可学习的权重矩阵将整数索引映射为稠密向量，是 NLP 模型的第一层。

**签名:** `MyEmbedding(num_embeddings, embedding_dim)`（nn.Module）

**前向传播:** `forward(indices) -> Tensor`
- `indices` — 任意形状的整数张量

**返回:** 嵌入向量，末尾增加 embedding_dim 维度

**约束:**
- 权重存储为 `nn.Parameter`，形状 (num_embeddings, embedding_dim)
- 前向传播即 `weight[indices]`

**示例:**

```python
import torch, torch.nn as nn
emb = MyEmbedding(100, 32)
```

**测试样例格式：**

```input-schema
num_embeddings | torch.Tensor | 参数 num_embeddings
idx | torch.Tensor | 参数 idx
embedding_dim | torch.Tensor | 参数 embedding_dim
```

```output-schema
out | torch.Tensor | 取出的 embedding，形状 (*input_shape, embed_dim)
```

### 知识解析

## Embedding Layer：嵌入层

### 1. 提出背景

NLP 模型的输入是离散符号序列 $t \in \{0, 1, \ldots, V-1\}^S$，其中 $V$ 为词表大小（典型 LLaMA tokenizer $V = 32000$，GPT-4 tokenizer $V \approx 10^5$）。神经网络只能处理连续张量，需要把离散索引映射为稠密向量。最直接的方式是 one-hot 编码：$o \in \{0, 1\}^V$，再乘以矩阵 $W \in \mathbb{R}^{V \times d}$。但 $V$ 通常达到 $10^4$ 到 $10^5$ 量级，显式构造 one-hot 张量在内存与算力上均无意义。Embedding 层把这一过程实现为查表操作：

$$\text{Embedding}(i) = W[i, :]$$

### 2. 核心思想

该方法在 [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)（word2vec）与 [GloVe: Global Vectors for Word Representation](https://arxiv.org/abs/1406.1078) 等工作中被系统化。核心观点是：词的语义由其在上下文中的分布决定，可以学到稠密向量，使语义相近的词在向量空间中距离较近。

形式化地，嵌入层等价于在 one-hot 空间上的线性变换：

$$y = o W,\qquad o \in \{0,1\}^V,\quad W \in \mathbb{R}^{V \times d}$$

由于 $o$ 仅有一个非零位，乘积退化为索引取行：$y = W[i, :]$，时间复杂度从 $O(Vd)$ 降为 $O(d)$。

### 3. 数学定义与维度

权重张量 $W \in \mathbb{R}^{V \times d}$，$V$ 为 `num_embeddings`，$d$ 为 `embedding_dim`。输入索引张量 $I \in \mathbb{Z}^{\cdots}$，输出张量在末尾追加 $d$ 维：

$$Y = W[I] \in \mathbb{R}^{\cdots \times d}$$

例如 $I \in \mathbb{Z}^{B \times S}$ 时 $Y \in \mathbb{R}^{B \times S \times d}$。

反向传播只更新被索引到的行：

$$\frac{\partial \mathcal{L}}{\partial W[i, :]} = \sum_{(b, s): I_{b,s} = i} \frac{\partial \mathcal{L}}{\partial Y_{b, s, :}}$$

其它行梯度为零，对应稀疏梯度优化器（如 `SparseAdam`）可显著节省内存。

### 4. 关键设计

**(1) 权重作为 `nn.Parameter`。**

`self.weight = nn.Parameter(torch.randn(V, d))` 使 `nn.Module` 自动把该张量注册为可训练参数并纳入 `state_dict`。若直接使用 `torch.randn(...)` 而不包 `Parameter`，将不会出现在 `model.parameters()` 中，优化器无法获得引用。

**(2) 权重共享（weight tying）。**

Transformer 的输入嵌入与输出 logits 投影通常共享同一张量，由 [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) 提出。共享后参数量从 $2Vd$ 降为 $Vd$，且语义对齐显著改善。LLaMA 在大型规模下解除了这一绑定以提高表达力，但小模型仍普遍保留。

**(3) 初始化。**

PyTorch 默认 $\mathcal{N}(0, 1)$，Transformer 论文采用 $\mathcal{N}(0, 1/\sqrt{d})$ 并在前向乘以 $\sqrt{d}$ 以平衡与位置嵌入相加时的尺度。

### 5. 参数量

以 LLaMA-7B 为例，$V = 32000, d = 4096$：

$$P_\text{embed} = V \cdot d = 32000 \times 4096 = 1.31 \times 10^8$$

占总参数 $6.7 \times 10^9$ 的 $\sim 2\%$；fp16 下显存占用 $262\,\text{MB}$。GPT-2 small（$V = 50257, d = 768$）的嵌入层参数量 $3.86 \times 10^7$ 在总参 $1.24 \times 10^8$ 中占比约 31%，可见小模型嵌入层占比更高。

### 6. 与 one-hot 矩阵乘法的对比

| 实现方式 | 时间复杂度 | 空间复杂度 | 是否可微 | 反向梯度 |
|---|---|---|---|---|
| one-hot × W | $O(Vd)$ | $O(V)$ | 是 | 稠密 $V \times d$ |
| 索引取行 | $O(d)$ | $O(1)$ | 是 | 稀疏（按索引） |
| 哈希嵌入 | $O(d)$ | $O(V_h d), V_h \ll V$ | 是 | 稀疏 |

### 7. 实现要点

(1) `weight[indices]` 自动广播到任意形状的整数张量，索引必须为 `torch.long` 或 `torch.int64`，否则会触发类型转换或报错。

(2) padding token 通常对应索引 0 或专门保留位；若该 token 不应贡献梯度，可在前向后用掩码屏蔽，或使用 `nn.Embedding(padding_idx=0)`。

(3) 大规模词表（$V > 10^5$）启用 `sparse=True` 与 `SparseAdam`，仅对被访问的行做一次更新，CPU/GPU 内存均显著缓解。

(4) 嵌入层应放在模型的最前端，输出后立刻加上位置编码、缩放或 LayerNorm。

(5) 保存 checkpoint 时嵌入层体积可能是最大的单一权重，分布式训练中常成为 ZeRO 切分的优先对象。

### 8. 主要扩展方向

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)：CBOW 与 Skip-gram 的提出，确立词嵌入预训练范式。
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)：weight tying 在语言建模上的系统验证。
- [Adaptive Input Representations for Neural Language Modeling](https://arxiv.org/abs/1809.10853)：按词频分桶分配不同嵌入维度，节省低频词参数。
- [BPE: Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)：以子词单元构造词表，缓解 OOV 与嵌入层膨胀。

---

## 68. EMA 指数移动平均

- 难度：EASY
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/ema-update

### 题目描述

实现模型参数的指数移动平均（EMA）更新。

EMA 在训练过程中维护模型参数的滑动平均，常用于稳定训练和提升推理性能。

**签名:** `ema_update(ema_params, model_params, decay=0.999) -> list[Tensor]`

**参数:**
- `ema_params` — EMA 参数列表
- `model_params` — 当前模型参数列表
- `decay` — 衰减率

**返回:** 更新后的 EMA 参数列表

**约束:**
- `ema_param = decay * ema_param + (1 - decay) * model_param`
- 不能原地修改输入

**示例:**

```python
import torch

ema = [torch.zeros(3), torch.zeros(2)]
model = [torch.ones(3), torch.ones(2)]
new_ema = ema_update(ema, model, decay=0.9)
# new_ema[0] ≈ tensor([0.1, 0.1, 0.1])
```

**测试样例格式：**

```input-schema
ema_params | torch.Tensor | 参数 ema_params
model_params | torch.Tensor | 参数 model_params
```

```output-schema
new_ema | torch.Tensor[] | 更新后的 EMA 参数列表；decay·ema + (1-decay)·model
```

### 知识解析

## EMA：指数移动平均

### 1. 提出背景

SGD / Adam 在每一步对参数 $\theta_t$ 施加更新，受 mini-batch 噪声影响，$\theta_t$ 会在最优区域内震荡。直接取末步 $\theta_T$ 作为部署权重未必是最优选择：

- 验证集指标在最后若干步往往波动；
- 扩散模型、半监督学习等场景对参数的稳定性要求极高。

EMA 通过对训练轨迹做指数加权平均，得到一份「平滑后的」权重副本，常常在评测与推理时获得更稳的指标。

### 2. 核心思想

EMA 是经典信号处理与统计中的工具，机器学习领域的应用没有标志性单篇论文；扩散模型 [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)、半监督方法 Mean Teacher 等都把 EMA 作为标准做法。

核心思想：维护一份与训练模型同结构的「影子」参数 $\theta^\text{EMA}$，每步根据当前训练参数 $\theta_t$ 做指数衰减更新：

$$\theta^\text{EMA}_t = \beta\, \theta^\text{EMA}_{t-1} + (1 - \beta)\, \theta_t$$

$\beta$ 越接近 1，EMA 对历史的记忆越长。该递推等价于无穷加权和：

$$\theta^\text{EMA}_t = (1 - \beta) \sum_{k=0}^{t} \beta^{t-k} \theta_k$$

权重之和为 $1 - \beta^{t+1}$，在大 $t$ 时趋近 1，因此可视为对历史参数的概率分布加权平均。

### 3. 数学定义

给定衰减率 $\beta \in [0, 1)$（常取 $0.999$ 或 $0.9999$），每个训练步：

$$\theta^\text{EMA} \leftarrow \beta \cdot \theta^\text{EMA} + (1 - \beta) \cdot \theta$$

等价地写为「向当前参数靠拢一小步」：

$$\theta^\text{EMA} \leftarrow \theta^\text{EMA} + (1 - \beta)(\theta - \theta^\text{EMA})$$

**有效平均窗口**：直观上 EMA 关注最近 $\tau = 1 / (1 - \beta)$ 步：$\beta = 0.999 \Rightarrow \tau \approx 10^3$ 步，$\beta = 0.9999 \Rightarrow \tau \approx 10^4$ 步。

### 4. 关键设计

**(1) 初始化方式。**

EMA 初始化为训练模型的当前参数：$\theta^\text{EMA}_0 = \theta_0$，保证早期 EMA 不被零张量「拖偏」。若初始化为零（如本题示例），$\theta^\text{EMA}$ 在大约 $\tau$ 步之后才接近 $\theta$，初期偏小。

**(2) 偏差校正。**

Adam 的偏差校正同样适用于 EMA：若 $\theta^\text{EMA}_0 = 0$，则未校正的 $\theta^\text{EMA}_t = (1 - \beta) \sum_{k=1}^{t} \beta^{t-k} \theta_k$ 的权重和为 $1 - \beta^t$，应除以该值得到无偏估计。实践中若 $\theta^\text{EMA}_0 = \theta_0$ 则无需校正。

**(3) 不计入计算图。**

EMA 更新公式中 $\theta$ 应使用 `tensor.detach()`，确保不构造反向传播路径；$\theta^\text{EMA}$ 不参与梯度计算，节省内存。

**(4) 与训练参数解耦存储。**

两套参数独立存放，训练时优化 $\theta$，评测 / 推理时切换到 $\theta^\text{EMA}$；这要求模型有 `swap` 机制（如 `copy_to(model)`）。

### 5. 数值示例

取 $\beta = 0.9$、$\theta^\text{EMA}_0 = 0$、$\theta_t = 1$ 恒定：

- $t = 1$：$\theta^\text{EMA} = 0.9 \times 0 + 0.1 \times 1 = 0.1$
- $t = 2$：$0.9 \times 0.1 + 0.1 = 0.19$
- $t = 10$：$1 - 0.9^{10} \approx 0.651$
- $t = 50$：$1 - 0.9^{50} \approx 0.995$

说明零初始化下需约 $50$ 步才能收敛到目标值的 $99.5\%$，与有效窗口 $\tau = 10$ 的预期吻合。

### 6. 应用场景

| 场景 | 典型 $\beta$ | 价值 |
|---|---|---|
| 扩散模型采样 | $0.9999$ | 显著提升生成质量 |
| Mean Teacher 半监督 | $0.999$ | 提供稳定的伪标签信号 |
| 自监督（MoCo, BYOL） | $0.99 \sim 0.999$ | momentum encoder |
| LLM 评测 | $0.999$ | 平滑验证集波动 |
| Polyak Averaging（凸优化） | 算术平均 | 收敛理论保证 |

### 7. 实现要点

(1) `decay` 接近 1 时数值稳定性要求高，更新公式建议用 `out = decay * ema + (1 - decay) * model` 而非 `ema += (1 - decay) * (model - ema)`，后者在 fp16 下可能下溢。

(2) 输入参数列表禁止原地修改：返回新张量而非 `ema.mul_(decay).add_(...)`，避免破坏调用者的状态。

(3) 长训练时建议存 fp32 EMA，即便训练参数为 bf16；EMA 涉及大量小量累加，半精度容易丢失尾数。

(4) 与 BatchNorm 联用时还应对 `running_mean`、`running_var` 也维护 EMA，否则推理统计量不一致。

### 8. 主要扩展方向

- [Mean teachers are better role models](https://arxiv.org/abs/1703.01780)：半监督学习中的 EMA teacher。
- [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722)：MoCo 利用 EMA 维护稳定的 key encoder。
- [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](https://arxiv.org/abs/2006.07733)：BYOL 中目标网络的 EMA 更新。
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)：扩散模型采样使用 EMA 权重已成事实标准。

EMA 是一项广泛使用的「免费午餐」式技术，工程实现简单但对生成质量与训练稳定性常有显著贡献。


---

## 69. DropPath（随机深度）

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/droppath

### 题目描述

实现 DropPath（随机深度）正则化。

DropPath 以一定概率随机丢弃整个残差路径，是 Vision Transformer 中常用的正则化技术。

**签名:** `drop_path(x, drop_prob=0.0, training=True) -> Tensor`

**参数:**
- `x` — 输入张量 (B, ...)
- `drop_prob` — 丢弃概率
- `training` — 是否处于训练模式

**返回:** 应用 DropPath 后的张量

**约束:**
- 丢弃时整个样本被置零
- 保留的样本需除以 (1 - drop_prob)
- 推理时直接返回输入

**示例:**

```python
import torch

x = torch.ones(4, 8)

# 训练模式，50% 丢弃
result = drop_path(x, drop_prob=0.5, training=True)
# 约一半样本被置零，保留的样本乘以 1/(1-0.5)=2

# 推理模式
result = drop_path(x, drop_prob=0.5, training=False)
# 直接返回 x
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
```

```output-schema
out | torch.Tensor | DropPath 输出，形状同输入；按样本随机置零整条残差路径
验证值 | float | @expected 显示输出与输入相关的可核实标量（如 mean 或 scale factor）
```

### 知识解析

## DropPath：随机深度正则化

### 1. 提出背景

深度残差网络的训练在层数超过 100 时面临两类困难：一是更深的网络容易过拟合，二是反向传播链路过长导致单步训练时间线性增长。考虑形如 $x_{l+1} = x_l + f_l(x_l)$ 的残差块，传统 Dropout 在 $f_l(x_l)$ 内部随机置零元素，但每条残差路径仍然完整参与计算。该方法由 [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382) 提出，主张以样本粒度随机丢弃整条残差分支，使得训练时的期望深度小于名义深度。

### 2. 核心思想

训练阶段每个残差块以概率 $p_l$ 直接令 $f_l(x_l) = 0$，等价于把该块短路为恒等映射；保留的样本则把激活按 $1/(1-p_l)$ 放大以维持期望不变：

$$\text{DropPath}(f_l(x_l)) = \begin{cases} 0, & \text{概率 } p_l \\ f_l(x_l) / (1-p_l), & \text{概率 } 1-p_l \end{cases}$$

推理阶段恢复为恒等映射，所有路径完整参与。期望意义下：

$$\mathbb{E}[\text{DropPath}(f_l(x_l))] = f_l(x_l)$$

保证训练与推理输出分布一致。

### 3. 数学定义与维度

输入张量 $X \in \mathbb{R}^{B \times \cdots}$，掩码 $M \in \{0, 1\}^{B \times 1 \times \cdots}$，其中第 $b$ 个样本对应位独立采样：

$$M_b \sim \text{Bernoulli}(1 - p)$$

输出为：

$$Y = \frac{1}{1-p}\, M \odot X$$

掩码形状为 $(B, 1, 1, \ldots, 1)$，与输入张量广播相乘，确保每个样本要么整段保留，要么整段置零。

### 4. 与 Dropout 的本质差异

| 维度 | Dropout | DropPath |
|---|---|---|
| 置零粒度 | 单个元素 | 整个样本路径 |
| 掩码形状 | 与输入同形 | $(B, 1, 1, \ldots, 1)$ |
| 作用对象 | 任意激活 | 残差分支输出 |
| 期望保持手段 | 除以 $1-p$ | 除以 $1-p$ |
| 典型应用 | FFN、Embedding | Residual Block |

Dropout 改变的是层内表征的稀疏程度，DropPath 改变的是网络在样本上的**等效深度**。

### 5. 线性深度衰减策略

Vision Transformer、Swin Transformer 等模型不在所有层使用同一概率，而是采用层数线性递增：

$$p_l = \frac{l}{L - 1}\, p_\text{max},\qquad l = 0, 1, \ldots, L-1$$

靠近输入端的低层 $p_l \approx 0$，靠近输出端的高层 $p_l$ 达到 $p_\text{max}$（常取 $0.1 \sim 0.3$）。靠后的层冗余度更高，丢弃概率更大不易损失关键信息，反之低层负责提取基础特征，应保持稳定。

### 6. 训练 / 推理的差异

训练阶段：

$$x_{l+1} = x_l + \text{DropPath}(f_l(x_l))$$

推理阶段（`training = False`）：

$$x_{l+1} = x_l + f_l(x_l)$$

推理直接走原始残差结构，无需任何额外开销。该性质使 DropPath 成为「训练时正则、推理时零成本」的设计，与 LayerScale、Weight Decay 等其他正则手段相容。

### 7. 实现要点

(1) 掩码形状构造为 `shape = (x.shape[0],) + (1,) * (x.dim() - 1)`，仅在 batch 维独立采样；若误用 `torch.rand_like(x)` 则退化为元素级 Dropout。

(2) `drop_prob == 0` 或 `training == False` 时必须直接返回原张量，避免引入无意义的随机数生成与浮点除法。

(3) 缩放因子写为 `mask / keep_prob` 而非 `mask * (1.0 / keep_prob)`，二者在 fp16 下数值等价，但前者更利于自动混合精度的常量折叠。

(4) 多分支结构（如 Swin 的 W-MSA + MLP）需为每个分支独立采样掩码，不能跨分支共享，否则丢弃概率会被错误放大。

(5) 与梯度累积配合时，每个 micro-batch 各自采样掩码；与分布式数据并行配合时，不同卡上掩码相互独立，无需同步。

### 8. 主要扩展方向

- [Going Deeper with Image Transformers](https://arxiv.org/abs/2103.17239)：在 CaiT 中将 DropPath 与 LayerScale 联用，使 ViT 可稳定训练到 36 层以上。
- [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877)：DeiT 把线性增长的 DropPath 调度作为强正则的关键组件。
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)：层级化窗口注意力网络中默认启用 DropPath。
- [DropBlock: A regularization method for convolutional networks](https://arxiv.org/abs/1810.12890)：把样本粒度的丢弃进一步推广为「空间块粒度」，适合卷积网络。

---

## 70. Implement Dropout

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/dropout

### 题目描述

实现 Dropout（nn.Module）。

Dropout 在训练时以概率 p 随机将元素置零，并将存活元素缩放 `1/(1-p)` 以保持期望值不变。推理时为恒等映射。

**签名:** `MyDropout(p=0.5)`（nn.Module）

**前向传播:** `forward(x) -> Tensor`
- `x` — 任意形状的输入张量

**返回:** 应用 dropout 后的张量（训练）或原始输入（推理）

**约束:**
- 训练模式：以概率 p 置零，缩放 `1/(1-p)`
- 推理模式：返回原始输入

**示例:**

```python
import torch, torch.nn as nn
d = MyDropout(p=0.5)
```

**测试样例格式：**

```input-schema
p | float | dropout 概率
x | torch.Tensor | 输入张量 x
```

```output-schema
out | torch.Tensor | dropout 输出，形状同输入；train 模式下随机置零并放大 1/(1-p)，eval 模式不变
验证值 | float | @expected 显示 mean、keep ratio 或 1/(1-p) 等可核实的标量统计
```

### 知识解析

## Dropout：随机失活正则化

### 1. 提出背景

深层神经网络容易在训练集上过拟合，表现为训练损失持续下降但验证损失反弹。该方法由 [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) 提出，对应论文亦发表于 [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580)。核心观察是：当多个隐含单元强相关时，模型容易依赖某些「特征联合体」拟合训练数据中的噪声；强制随机断开这些单元的协同，可减轻共适应（co-adaptation）。

### 2. 核心思想

训练阶段以独立概率 $p$ 将每个激活元素置零，存活元素按 $1/(1-p)$ 放大以保持期望：

$$\text{Dropout}(x_i) = \begin{cases} 0, & \text{概率 } p \\ x_i / (1-p), & \text{概率 } 1-p \end{cases}$$

推理阶段为恒等映射。期望意义下：

$$\mathbb{E}[\text{Dropout}(x_i)] = (1-p) \cdot \frac{x_i}{1-p} + p \cdot 0 = x_i$$

保证训练与推理输出统计量一致，这就是「inverted dropout」的核心动机；早期实现把缩放放在推理阶段（×$(1-p)$），但每次部署需要修改 forward 路径，已被业界淘汰。

### 3. 集成视角

网络中共有 $N$ 个 Dropout 控制点时，每次前向相当于从 $2^N$ 种子网络中随机抽样一个执行训练。这是一种隐式的模型平均（model averaging），训练完成后推理用「均值网络」可近似贝叶斯模型平均。在 $L$ 层全连接、每层宽度 $d$ 的网络上，$N = Ld$ 达 $10^4$ 量级，子网络空间远大于实际训练步数，集成效应明显。

### 4. 数学定义

令 $M \in \{0, 1\}^{\cdots}$ 为伯努利掩码，元素 $M_i \sim \text{Bernoulli}(1-p)$：

$$Y = \frac{1}{1-p}\, M \odot X$$

反向传播：

$$\frac{\partial \mathcal{L}}{\partial X} = \frac{1}{1-p}\, M \odot \frac{\partial \mathcal{L}}{\partial Y}$$

即被屏蔽位置梯度为零，存活位置梯度按同样系数放大，对应推理时的恒等映射。

### 5. 关键设计

**(1) 训练 / 推理模式的切换。**

`nn.Module` 通过 `self.training` 标志区分两种模式，依赖 `model.train()` 与 `model.eval()` 显式设置。手写实现时必须检查该标志：

```
if not self.training or self.p == 0:
    return x
```

若推理仍执行随机掩码，会导致输出非确定且与训练分布不匹配。

**(2) 掩码生成。**

`(torch.rand_like(x) > self.p).to(x.dtype)` 生成与输入同形的浮点掩码，避免 bool 与浮点之间的隐式转换开销。`torch.rand_like` 会继承设备与精度，无需手动指定。

**(3) 放置位置。**

Transformer 中 Dropout 通常放在：

- 注意力得分 Softmax 之后；
- FFN 第一层激活之后；
- 残差加法之前（pre-LN 架构）。

不在 LayerNorm 之后直接接 Dropout，避免破坏归一化的统计量。

### 6. 与其他正则化方法的对比

| 方法 | 粒度 | 期望保持 | 推理开销 | 主要作用 |
|---|---|---|---|---|
| Dropout | 元素 | $1/(1-p)$ | 0 | 抗过拟合 |
| DropPath | 样本路径 | $1/(1-p)$ | 0 | 缩短期望深度 |
| DropConnect | 权重 | $1/(1-p)$ | 0 | 权重稀疏 |
| Weight Decay | 显式 L2 | 不涉及 | 0 | 限制权重范数 |
| Label Smoothing | 标签平滑 | $-$ | 0 | 防止过自信 |

### 7. 实现要点

(1) `p = 0` 时直接返回输入，避免不必要的随机数生成；`p = 1` 会导致除零，应在初始化时校验。

(2) 与 BatchNorm 共存时需谨慎：Dropout 改变激活方差，BN 统计量受扰动，二者通常不在同一层级使用。LayerNorm 不依赖 batch 统计，与 Dropout 相容。

(3) 推理阶段 `model.eval()` 后 `self.training` 自动置 False，所有 Dropout 模块返回输入；该机制也覆盖梯度累积与分布式训练中的同步。

(4) Monte Carlo Dropout 在推理阶段保留随机性，多次前向取平均，可估计模型不确定度，由 [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://arxiv.org/abs/1506.02142) 提出。

(5) 训练 LLM 时大模型通常关闭 Dropout（$p = 0$），原因是预训练数据规模已大到过拟合不是主要矛盾；微调阶段在 attention 与 FFN 上启用 $p = 0.1$ 仍然常见。

### 8. 主要扩展方向

- [DropConnect: Regularization of Neural Networks using DropConnect](https://proceedings.mlr.press/v28/wan13.html)：在权重而非激活上施加伯努利掩码。
- [Variational Dropout](https://arxiv.org/abs/1506.02557)：把 Dropout 重新解释为变分推断，自适应学习每个单元的失活概率。
- [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382)：把 Dropout 思路推广到整个残差层，催生 DropPath。
- [R-Drop: Regularized Dropout for Neural Networks](https://arxiv.org/abs/2106.14448)：对同一输入两次前向，约束两次 Dropout 子网输出一致以稳定训练。

---

## 71. DPO (Direct Preference Optimization) Loss

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/dpo-loss

### 题目描述

实现 DPO（直接偏好优化）损失。

DPO 无需强化学习即可将语言模型与人类偏好对齐，使用配对的选中/拒绝对数概率。

**签名:** `dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1) -> Tensor`

**参数:**
- `policy_chosen_logps` — 策略模型对选中回复的对数概率 (B,)
- `policy_rejected_logps` — 策略模型对拒绝回复的对数概率 (B,)
- `ref_chosen_logps`, `ref_rejected_logps` — 参考模型的对数概率 (B,)
- `beta` — 温度缩放因子

**返回:** 标量损失

**约束:**
- `L = -log(sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))).mean()`

**示例:**

```python
import torch
chosen = torch.tensor([0.0, 0.0])
rejected = torch.tensor([-10.0, -10.0])
ref_c = torch.tensor([-1.0, -1.0])
ref_r = torch.tensor([-1.0, -1.0])
loss = dpo_loss(chosen, rejected, ref_c, ref_r, beta=0.1)
```

**测试样例格式：**

```input-schema
policy_chosen_logps | torch.Tensor | policy 模型对 chosen 的 log-prob
policy_rejected_logps | torch.Tensor | policy 模型对 rejected 的 log-prob
ref_chosen_logps | torch.Tensor | reference 模型对 chosen 的 log-prob
ref_rejected_logps | torch.Tensor | reference 模型对 rejected 的 log-prob
beta | float | DPO 温度系数
```

```output-schema
loss | torch.Tensor | 标量 DPO 损失；-logσ(β·(Δ_policy - Δ_ref))
```

### 知识解析

## DPO（Direct Preference Optimization）损失

### 1. 提出背景

经典的 RLHF 流程包含三阶段：监督微调（SFT）、奖励模型（reward model）训练、PPO 在线强化学习。第三阶段需要同时在显存中维持四个模型副本——策略模型、参考模型、奖励模型、价值模型，对一个 7B 量级的基座而言显存占用至少为 $4 \times 7 \times 2\,\text{B} = 56\,\text{GB}$（fp16 权重），再加上优化器状态、激活与 KV cache 后单机训练通常需要多张 80 GB 显卡。流程中还存在两个不稳定因素：奖励模型容易被策略 hack（reward hacking），PPO 对超参数（学习率、KL penalty 系数、clip ratio）极度敏感。

DPO 试图回答的问题：能否绕过显式的 reward model 和 RL 阶段，直接在偏好数据 $\mathcal{D} = \{(x, y_w, y_l)\}$ 上用一个监督学习目标完成偏好对齐？其中 $y_w$ 表示人类偏好的回答（chosen），$y_l$ 表示被拒绝的回答（rejected）。

### 2. 核心思想

该方法由 [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) 提出。其关键观察是：在 KL penalty 约束下，RLHF 的最优策略 $\pi^\star$ 与奖励 $r$ 满足闭式关系

$$\pi^\star(y|x) = \frac{1}{Z(x)}\, \pi_\text{ref}(y|x)\exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

对该式取对数即可反解奖励：

$$r(x, y) = \beta \log\frac{\pi^\star(y|x)}{\pi_\text{ref}(y|x)} + \beta \log Z(x)$$

将其代入 Bradley-Terry 偏好模型 $P(y_w \succ y_l \mid x) = \sigma(r(x,y_w) - r(x,y_l))$，配分函数 $Z(x)$ 由于在差值中相消而消失，留下只与策略 $\pi$ 和参考策略 $\pi_\text{ref}$ 有关的纯监督表达式。

### 3. 数学定义

记策略模型对长度为 $T$ 的回答 $y = (y^{(1)}, \dots, y^{(T)})$ 的对数概率为

$$\log \pi(y|x) = \sum_{t=1}^{T} \log \pi(y^{(t)} \mid x, y^{(<t)})$$

定义隐式奖励差：

$$h_\theta(x, y_w, y_l) = \beta\left(\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\right)$$

DPO 损失为：

$$\mathcal{L}_\text{DPO}(\theta) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\!\left[\log\sigma\!\left(h_\theta(x, y_w, y_l)\right)\right]$$

参考实现把 chosen / rejected 的逐 token 对数概率先在序列维上求和，再代入该式，整体计算复杂度与一次普通的 LM forward 持平。

### 4. 关键设计

**(1) 隐式奖励差消去配分函数。** Bradley-Terry 模型只依赖 $r(x, y_w) - r(x, y_l)$。由于 $\beta \log Z(x)$ 与 $y$ 无关，差值中相消，避免了对 $Z(x)$ 的估计。这一点是 DPO 能写成监督形式的核心。

**(2) 温度 $\beta$ 的几何意义。** $\beta$ 越小，隐式奖励差被放大，对策略向 $y_w$ 倾斜的强制力越强；$\beta$ 越大，更新越保守，越接近 $\pi_\text{ref}$。常用区间 $\beta \in [0.05, 0.5]$，多数公开实现取 $\beta = 0.1$。

**(3) 参考模型冻结。** $\pi_\text{ref}$ 通常取 SFT 之后的策略，训练期间冻结。其作用为锚点：当 $\pi_\theta$ 远离 $\pi_\text{ref}$ 时，隐式奖励 $\beta \log(\pi_\theta/\pi_\text{ref})$ 增长，相当于隐式 KL penalty。

**(4) 对数概率差的数值稳定形式。** 工程实现中需先在每条序列上单独求 $\sum_t \log\pi(y^{(t)}|\cdot)$，再做 chosen $-$ rejected 减法，最后传入 `F.logsigmoid` 而非 `log(sigmoid(...))`，以避免极端值下的数值下溢。

### 5. 复杂度与显存收益

PPO 每步前向所需的模型数量为 4（policy、reference、reward、value），DPO 仅需 2（policy、reference）。以 7B 量级模型 fp16 推理为例：

$$M_\text{PPO} \ge 4 \times 7 \times 2\,\text{B} = 56\,\text{GB}$$

$$M_\text{DPO} \ge 2 \times 7 \times 2\,\text{B} = 28\,\text{GB}$$

DPO 的优化器状态只施加在策略模型上，按 Adam $12P$ 字节计：$M_\text{opt} = 12 \times 7 \times 10^9 \approx 84\,\text{GB}$；启用 LoRA 后该项可压缩至 $10^8$ 参数量级，使单张 80 GB 显存可承载训练。

### 6. 梯度直观

对 $\mathcal{L}_\text{DPO}$ 求梯度可得：

$$\nabla_\theta \mathcal{L}_\text{DPO} = -\beta\, \sigma(-h_\theta)\,\left[\nabla_\theta \log\pi_\theta(y_w|x) - \nabla_\theta \log\pi_\theta(y_l|x)\right]$$

权重 $\sigma(-h_\theta)$ 在隐式奖励差较小（模型尚未学到偏好）时接近 $1/2$，更新强度大；当模型已能稳定区分 $y_w$ 与 $y_l$ 时趋于 $0$，自然形成「难样本聚焦」效果。

### 7. 与 PPO / RLHF 的对比

| 维度 | PPO + RM | DPO |
|---|---|---|
| 训练阶段数 | SFT → RM → PPO | SFT → DPO |
| 同时驻留模型 | 4（含 critic、reward） | 2（policy、reference） |
| 在线采样 | 是 | 否，纯监督 |
| 关键超参 | $\beta$、clip、$\lambda$、lr | $\beta$、lr |
| Reward hacking 风险 | 高 | 较低（无显式奖励模型） |
| 训练稳定性 | 中等 | 高 |

### 8. 实现要点

(1) `policy_chosen_logps` 等输入应为整条序列对数概率之和，不是每个 token 的均值；序列长度对训练动力学有影响。

(2) `ref_chosen_logps`、`ref_rejected_logps` 必须以 `torch.no_grad()` 计算并 `.detach()`，确保梯度不回传至参考模型。

(3) 损失的实际尺度依赖 $\beta$。把 $\beta$ 从 $0.1$ 调到 $0.5$ 会使 loss 数值相差数倍，但二者不可直接横向比较。

(4) 数据预处理阶段 chosen / rejected 共享同一 prompt $x$，只对 $y$ 部分计算 logp，prompt token 必须以 label mask 排除。

(5) 与 SFT 联合训练时常采用 `loss = L_DPO + α · L_SFT`，$\alpha \in [0.1, 1.0]$；纯 DPO 训练在缺少多样性时偶尔出现「答案变短」现象，加入 SFT 项可缓解。

### 9. 主要扩展方向

- [IPO: A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036)：将 sigmoid 替换为平方损失，避免极端偏好下的过拟合。
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)：放弃成对偏好数据假设，只需单条「好 / 坏」标签即可训练。
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691)：移除参考模型，引入比值损失，进一步降低显存占用。
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)：以平均对数概率长度归一化，消除对参考模型的依赖。
- [Iterative DPO / Self-Rewarding LLM](https://arxiv.org/abs/2401.10020)：将策略模型自身作为偏好标注器，迭代生成新数据再做 DPO。

DPO 已成为开源大模型对齐阶段最常用的基线方法之一，Llama 3、Qwen、Mistral 等系列均在指令微调后采用类 DPO 目标进行偏好对齐。


---

## 72. 知识蒸馏损失

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/distillation-loss

### 题目描述

实现知识蒸馏损失函数。

知识蒸馏通过让学生模型学习教师模型的软标签分布，在模型压缩中广泛使用。

**签名:** `distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.5) -> Tensor`

**参数:**
- `student_logits` — 学生模型输出 (B, C)
- `teacher_logits` — 教师模型输出 (B, C)
- `labels` — 真实标签 (B,)
- `temperature` — 蒸馏温度
- `alpha` — 软标签损失权重

**返回:** 标量损失值

**约束:**
- `loss = alpha * KL(softmax(teacher/T) || softmax(student/T)) * T² + (1-alpha) * CE(student, labels)`
- KL 散度使用 `F.kl_div`

**示例:**

```python
import torch

B, C = 8, 100
student = torch.randn(B, C)
teacher = torch.randn(B, C)
labels = torch.randint(0, C, (B,))

loss = distillation_loss(student, teacher, labels, temperature=4.0, alpha=0.5)
```

**测试样例格式：**

```input-schema
student_logits | torch.Tensor | 参数 student_logits
teacher_logits | torch.Tensor | 参数 teacher_logits
labels | torch.Tensor | 参数 labels
```

```output-schema
loss | torch.Tensor | 标量蒸馏损失；α·soft + (1-α)·hard
```

### 知识解析

## Knowledge Distillation Loss：知识蒸馏损失

### 1. 提出背景

大模型推理成本高、显存需求大，难以部署在边缘设备或高 QPS 服务中。一个自然想法是**用小模型逼近大模型**：训练一个轻量学生模型 $f_s$，让其行为接近重型教师模型 $f_t$。

硬标签 $y$ 只携带「一个类别为正」的信息，而教师的 softmax 输出携带的类间相对关系（如「9 与 4 比 9 与 7 更接近」）远比硬标签信息丰富——这部分被称为「dark knowledge」。

### 2. 核心思想

该方法由 [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) 提出。核心思想：

> 用温度 $T > 1$ 软化 softmax 输出，让类间相对关系显式化；学生模型最小化与教师软标签的 KL 散度，再叠加硬标签交叉熵。

温度的作用是把 softmax 的「赢家通吃」效应削弱：高温下原本接近 1 的最大概率被压低，原本接近 0 的小概率被抬高，从而暴露教师对非目标类别的相对偏好。

### 3. 数学定义

记学生 logits $z^s$、教师 logits $z^t \in \mathbb{R}^C$，硬标签 $y \in \{1, \dots, C\}$，温度 $T > 0$，软硬损失权重 $\alpha \in [0, 1]$。软化分布：

$$p^t = \text{softmax}(z^t / T),\qquad p^s = \text{softmax}(z^s / T)$$

蒸馏损失：

$$\mathcal{L}_\text{soft} = T^2 \cdot D_\text{KL}(p^t \,\|\, p^s) = T^2 \sum_i p^t_i \log \frac{p^t_i}{p^s_i}$$

硬标签损失：

$$\mathcal{L}_\text{hard} = -\log p^s_{y, T=1} = \text{CrossEntropy}(z^s, y)$$

总损失：

$$\mathcal{L} = \alpha\, \mathcal{L}_\text{soft} + (1 - \alpha)\, \mathcal{L}_\text{hard}$$

常用超参：$T = 4$、$\alpha = 0.5$。

### 4. 关键设计

**(1) 为何乘 $T^2$。**

软化 logits 后梯度量级被压缩 $T^2$ 倍：$\partial p / \partial z = (1/T) \cdot p(1-p)$，平方乘进 KL 后梯度量级为 $\propto 1/T^2$。乘以 $T^2$ 把蒸馏损失的梯度恢复到与硬标签可比的尺度，避免 soft loss 在大 $T$ 下被忽略。

**(2) KL 方向。**

PyTorch `F.kl_div` 期望 `input = log p`、`target = p`，计算的是 $\sum p^t \log (p^t / p^s)$，即 forward KL。该方向偏向「覆盖教师所有模式」，与蒸馏目标一致。Reverse KL 会让学生「锐化到教师的众数」，在分类蒸馏中较少使用。

**(3) `reduction='batchmean'`。**

KL 散度对每个样本是一个标量；`batchmean` 在样本维度求平均，与交叉熵的默认 reduction 一致，使两项损失量级可比。`mean` 会同时对类别维度平均，导致大类别数下损失偏小。

**(4) 温度与教师质量的耦合。**

教师足够好时，软标签包含丰富的类间信息，应取较大 $T$（$4 \sim 10$）；教师较弱时，软标签信息少，宜取 $T \approx 1$ 退化为常规交叉熵。

### 5. 数值示例

3 类问题，教师 logits $z^t = (4, 2, 1)$，$T = 4$：

- 软化后 $z^t / T = (1.0, 0.5, 0.25)$；
- $p^t \approx (0.464, 0.281, 0.255)$。

相比 $T = 1$ 的 $p^t = (0.844, 0.114, 0.042)$，软化后非目标类的概率显著提升，dark knowledge 显式化。

### 6. 与相关方法对比

| 方法 | 损失类型 | 适用模态 | 备注 |
|---|---|---|---|
| Hard CE only | 硬标签 | 通用 | 不利用教师 |
| KD (Hinton) | KL on softmax | 分类 | 经典方案 |
| FitNets | 特征图 MSE | CV | 中间层蒸馏 |
| RKD | 距离 / 角度关系 | CV | 关系蒸馏 |
| MiniLM | Attention 关系 | NLP | 蒸馏 self-attention |
| Sequence-level KD | 教师生成数据 | NMT / LLM | 离线生成软目标 |

### 7. 实现要点

(1) PyTorch 的 `F.kl_div` 的第一个参数是 **log 概率**：必须用 `F.log_softmax(student / T, dim=-1)`，不能传 softmax 后的 raw 概率。

(2) 第二个参数是教师概率 `F.softmax(teacher / T, dim=-1)`，且应 `detach()`，因为教师不参与梯度回传。

(3) 交叉熵 `F.cross_entropy` 内部直接接受 logits，不要再做 softmax，否则得到「双重 softmax」。

(4) Hard CE 使用 $T = 1$ 的原始 logits 计算；不能与软标签共用温度。

(5) 教师模型应处于 `eval()` 模式，BN 等使用 running statistics，且 `with torch.no_grad()` 包裹推理以省显存。

(6) 数值稳定：高 $T$ 下 logits 被压缩，softmax 接近均匀分布；low-precision 训练时建议在 fp32 上计算 KL，避免下溢。

### 8. 主要扩展方向

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)：原始蒸馏论文。
- [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108)：BERT 蒸馏的标志性工作。
- [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957)：基于 attention 关系蒸馏。
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)：序列任务下用教师生成数据训练学生。
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)：让学生采样、教师评估，更适合大语言模型。

知识蒸馏是模型压缩的核心范式，在 LLM 时代演化出 MiniLLM、DistilGPT、Gemma 等大量衍生工作。


---

## 73. Differential Attention

- 难度：HARD
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/diff-attention

### 题目描述

实现 ICLR 2025 论文《Differential Transformer》中的差分注意力机制。

核心思想：将 Q 和 K 各自分成两半，分别计算两个 softmax 注意力图，然后相减（乘以可学习的 lambda）以消除噪声，提升对相关上下文的聚焦能力。

**签名:** `diff_attention(Q, K, V, lambda_val) -> Tensor`

**参数:**
- `Q` — 查询张量 (B, S, 2*D_h)
- `K` — 键张量 (B, S, 2*D_h)
- `V` — 值张量 (B, S, D_v)
- `lambda_val` — 标量浮点数或 0 维张量，控制噪声消除强度

**返回:** 输出张量 (B, S, D_v)

**公式:**
```
out = (softmax(Q1 @ K1.T / √D_h) - lambda_val * softmax(Q2 @ K2.T / √D_h)) @ V
```

**约束:**
- 沿最后一维将 Q 拆分为 Q1、Q2；K 同理
- 使用 `torch.softmax(..., dim=-1)`（不能用 F.softmax）
- softmax 前除以 √D_h

**示例:**

```python
import torch
B, S, D_h, D_v = 2, 6, 16, 32
Q = torch.randn(B, S, 2*D_h)
K = torch.randn(B, S, 2*D_h)
V = torch.randn(B, S, D_v)
out = diff_attention(Q, K, V, 0.5)
# result shape: torch.Size([2, 6, 32])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | Differential Transformer 输出，形状 (B, S, D)；(A1 - λ·A2) · V
out.mean() | float | @expected 中以输出张量的均值作为可核实的代表数值
```

### 知识解析

## Differential Attention：差分注意力

### 1. 提出背景

标准 softmax 注意力存在一个长期被观察到的问题：注意力权重在大量无关 token 上仍分配不可忽略的概率，造成"注意力噪声"。长上下文中模型常被无关上下文牵着走（指针漂移、幻觉、In-Context Learning 退化），这在 needle-in-a-haystack 类评测中尤为明显。

[Differential Transformer](https://arxiv.org/abs/2410.05258) 提出差分注意力：把每个 head 的 Q、K 各自切两半，分别计算两组 softmax 注意力图 $A_1, A_2$，再取带可学习权重的差：

$$A = A_1 - \lambda A_2$$

类比电学差分放大器——共模噪声（同时出现在 $A_1, A_2$ 中的部分）被消除，差模信号被保留。差分 Transformer 在 ppl、长上下文检索、ICL 鲁棒性上均优于同尺寸标准 Transformer。

### 2. 数学定义

记 $Q, K \in \mathbb{R}^{B \times S \times 2 d_h}, V \in \mathbb{R}^{B \times S \times d_v}$。沿最后一维切分：

$$Q = [Q_1 \mid Q_2],\, K = [K_1 \mid K_2],\, Q_i, K_i \in \mathbb{R}^{B \times S \times d_h}$$

两组缩放点积注意力：

$$A_1 = \text{softmax}\!\left(\frac{Q_1 K_1^\top}{\sqrt{d_h}}\right),\, A_2 = \text{softmax}\!\left(\frac{Q_2 K_2^\top}{\sqrt{d_h}}\right)$$

差分注意力输出 $\text{DiffAttn}(Q, K, V) = (A_1 - \lambda A_2) V$。

### 3. 关键设计

**(1) 噪声项 $\lambda A_2$ 的可学习权重。**

$\lambda = 0$ 退化为标准注意力；$\lambda \to 1$ 时 $A_2$ 完全抵消 $A_1$ 的共模部分。实证最优 $\lambda$ 在 $0.3 \sim 0.8$ 区间。为稳定训练初期，论文采用 reparameterization：

$$\lambda = \exp(\lambda_{q1} \cdot \lambda_{k1}) - \exp(\lambda_{q2} \cdot \lambda_{k2}) + \lambda_\text{init}$$

四个小向量让 $\lambda$ 平滑过渡，$\lambda_\text{init}$ 一般取 0.8。

**(2) 不要求差分输出是概率分布。**

$A_1 - \lambda A_2$ 行和不为 1 且可为负。作者认为注意力本质上是加权聚合，不必要求权重是概率。负权重等价于"反向加权"，对抵消干扰 token 有效。但下游 LayerNorm/FFN 要承担尺度噪声，故在差分注意力后接一层 RMSNorm（在 $V$ 维度）稳定数值。

**(3) head 维度的有效翻倍。**

$Q, K$ 的最后一维是 $2 d_h$ 但每个 head 实际只用 $d_h$。相同参数预算下"有效 head 数"是标准 Transformer 的一半。论文通过把层数减少 $1/3$ 对齐预算，发现差分版仍更优。

**(4) 共模消除的几何解释。**

若 $A_1, A_2$ 在无关 token 上分布相近（共模），相减后只剩有判别性的方向。这与对比学习中的"正负样本相减"同源——通过对照组放大真正信号。

### 4. 与多头注意力的关系

差分注意力可看作一种 head 重组：原本 $h$ 个 head 独立计算，现在每两个相邻 head 配对做 $A_1 - \lambda A_2$。有效 head 数 $h_\text{eff} = h / 2$，每个 effective head 消耗 $4 d_h$ 维 Q/K。论文在 LLaMA 架构上替换 attention 得到 Diff-LLaMA，相同参数下 perplexity 平均降低 $5\%$ 量级。

### 5. 实现要点

```python
def diff_attention(Q, K, V, lambda_val):
    B, S, D = Q.shape
    half = D // 2
    Q1, Q2 = Q[..., :half], Q[..., half:]
    K1, K2 = K[..., :half], K[..., half:]
    scale = 1.0 / math.sqrt(half)
    A1 = torch.softmax(Q1 @ K1.transpose(-2, -1) * scale, dim=-1)
    A2 = torch.softmax(Q2 @ K2.transpose(-2, -1) * scale, dim=-1)
    return (A1 - lambda_val * A2) @ V
```

(1) 缩放系数用 $\sqrt{d_h/2}$ 而非 $\sqrt{d_h}$——切半后子 head 的实际维度是 `half = D // 2`。

(2) $A_1, A_2$ 都用 `torch.softmax(..., dim=-1)`，工程实现按题面约定不能用 `F.softmax`。

(3) `lambda_val` 在测试中是标量，实际训练中是 head-wise 向量，按 head 维广播。

(4) $\lambda$ 较大时 $(A_1 - \lambda A_2) V$ 可能产生大负值，下游接 RMSNorm 缓解。

(5) 与 GQA/MLA 兼容：仅在 $A_1, A_2$ 这一层做差分，KV 投影方式正交。

### 6. 与相关技术对比

| 方法 | 噪声抑制策略 | 引入参数 | 复杂度增加 |
|---|---|---|---|
| Diff Attention | 双 softmax 相减 | $\lambda$ | 算两次 softmax |
| Cosine Attention | $Q, K$ L2 归一化 | 温度 | 0 |
| Sparse Top-k | 只保留 top-k | $k$ | 排序 |
| Sparsemax | 截断 softmax | 0 | 排序 |
| Attention sink | 保留 sink token | 0 | 0 |

差分注意力的独特之处在于通过"对照组"主动构造可学习的噪声基线。

### 7. 在长上下文与 ICL 上的实证

needle-in-a-haystack 测试：把关键信息埋在 16k–64k token 无关文本中。标准 Transformer 在埋藏深度超 $50\%$ 时准确率跌至 30% 以下；Diff Transformer 在同参数下保持 80%+，注意力图更尖锐。

### 8. 主要扩展方向

- [Differential Transformer](https://arxiv.org/abs/2410.05258)：原始论文，给出 reparameterization、RMSNorm、整体架构与评测。
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)：DeepSeek 的稀疏注意力，与差分思想可正交叠加。
- [Selective Attention Improves Transformer](https://arxiv.org/abs/2410.02703)：通过 query 自身的门控选择性丢弃低相关注意力。
- [HyperAttention: Long-context Attention in Near-Linear Time](https://arxiv.org/abs/2310.05869)：近线性时间的稀疏化注意力，强调噪声 token 识别。

差分注意力把"消除注意力噪声"提升为显式的网络结构选择，是 2024 年以来注意力机制层面少数被实证有意义的改动之一。


---

## 74. Depthwise Separable Convolution

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/depthwise-conv

### 题目描述

从基本原语实现 MobileNet 风格的深度可分离卷积。

深度可分离卷积将标准卷积分解为两步：深度卷积（每个输入通道一个滤波器）和逐点 1x1 卷积（混合通道）。这大幅减少了参数量和计算量。

**签名:** `depthwise_separable_conv(x, dw_weight, pw_weight) -> Tensor`

**参数:**
- `x` — 输入张量 (B, C_in, H, W)
- `dw_weight` — 深度滤波器 (C_in, 1, kH, kW)
- `pw_weight` — 逐点滤波器 (C_out, C_in, 1, 1)

**返回:** 输出张量 (B, C_out, H-kH+1, W-kW+1)

**约束:**
- 无填充，步长=1
- 不得使用 `F.conv2d`——使用 `unfold` 和 `einsum`/matmul 实现两步
- 深度步骤：通道 c 仅与 `dw_weight[c, 0]` 卷积
- 逐点步骤：1x1 卷积通过矩阵乘法混合通道

**示例:**

```python
import torch
B, C_in, H, W = 2, 4, 8, 8
kH, kW, C_out = 3, 3, 6
x = torch.randn(B, C_in, H, W)
dw_weight = torch.randn(C_in, 1, kH, kW)
pw_weight = torch.randn(C_out, C_in, 1, 1)
out = depthwise_separable_conv(x, dw_weight, pw_weight)
expected_shape = (B, C_out, H - kH + 1, W - kW + 1)
# result shape: torch.Size([2, 6, 6, 6])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
dw_weight | torch.Tensor | 参数 dw_weight
pw_weight | torch.Tensor | 参数 pw_weight
```

```output-schema
out | torch.Tensor | 卷积输出张量，形状 (B, C_out, H_out, W_out)
out.mean() | float | @expected 中以输出张量的均值作为可核实的代表数值
```

### 知识解析

## Depthwise Separable Convolution：深度可分离卷积

### 1. 提出背景

标准二维卷积在通道与空间两个维度上同时进行混合。输入张量 $X \in \mathbb{R}^{B \times C_\text{in} \times H \times W}$、卷积核 $W \in \mathbb{R}^{C_\text{out} \times C_\text{in} \times k \times k}$，单层参数量与浮点运算量为：

$$P_\text{std} = C_\text{in} \cdot C_\text{out} \cdot k^2,\qquad F_\text{std} = B \cdot C_\text{out} \cdot H \cdot W \cdot C_\text{in} \cdot k^2$$

以 $C_\text{in} = C_\text{out} = 256$、$k = 3$ 计，单层参数量 $P_\text{std} = 5.90 \times 10^5$。在移动端 CPU 或嵌入式推理芯片上，叠加 20 余层后该规模与算力均难以承载实时推理。

该分解由 [Rigid-Motion Scattering For Image Classification](https://arxiv.org/abs/1403.1687) 与 [Xception: Deep Learning with Depthwise Separable Convolutions](https://arxiv.org/abs/1610.02357) 提出并系统化，后被 [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861) 推广为移动端视觉模型的核心算子。

### 2. 核心思想

将一次同时处理「空间邻域 + 通道混合」的卷积，拆解为两步：

1. **Depthwise Convolution**：对每个输入通道独立做 $k \times k$ 空间卷积，不跨通道混合；
2. **Pointwise Convolution**：以 $1 \times 1$ 卷积在通道维度做线性混合。

形式化地：

$$Y_\text{dw}[b, c, h, w] = \sum_{i=0}^{k-1}\sum_{j=0}^{k-1} W_\text{dw}[c, 0, i, j] \cdot X[b, c, h+i, w+j]$$

$$Y[b, c_o, h, w] = \sum_{c=0}^{C_\text{in}-1} W_\text{pw}[c_o, c, 0, 0] \cdot Y_\text{dw}[b, c, h, w]$$

### 3. 参数与计算量收益

两阶段总参数量：

$$P_\text{dsc} = C_\text{in} \cdot k^2 + C_\text{in} \cdot C_\text{out}$$

相对标准卷积的压缩比：

$$\frac{P_\text{dsc}}{P_\text{std}} = \frac{1}{C_\text{out}} + \frac{1}{k^2}$$

取 $C_\text{out} = 256, k = 3$，比值约为 $0.115$，参数量降至原来的 $11.5\%$；FLOPs 比值同样为 $1/C_\text{out} + 1/k^2$。当 $k = 3$ 时近似为 $1/9$，即近九倍的计算节省。

### 4. 与 unfold + einsum 的实现路径

限制为不调用 `F.conv2d` 时，可借助 `tensor.unfold` 把空间窗口展开为列：将 $X$ 展开成 $(B, C_\text{in}, H_\text{out}, W_\text{out}, k, k)$，与 $W_\text{dw} \in \mathbb{R}^{C_\text{in} \times k \times k}$ 做 einsum 求和得到 $Y_\text{dw} \in \mathbb{R}^{B \times C_\text{in} \times H_\text{out} \times W_\text{out}}$；随后以 $W_\text{pw} \in \mathbb{R}^{C_\text{out} \times C_\text{in}}$ 沿通道维做矩阵乘法即可。两步均为可微张量算子，反向传播由 autograd 自动完成。

### 5. 与标准卷积、分组卷积的对比

| 算子 | 参数量 | FLOPs | 通道混合 | 空间感受野 |
|---|---|---|---|---|
| 标准 Conv2d | $C_\text{in} C_\text{out} k^2$ | $O(C_\text{in} C_\text{out} k^2 H W)$ | 全部 | $k \times k$ |
| Grouped Conv（$g$ 组） | $C_\text{in} C_\text{out} k^2 / g$ | $O(C_\text{in} C_\text{out} k^2 H W / g)$ | 组内 | $k \times k$ |
| Depthwise Conv | $C_\text{in} k^2$ | $O(C_\text{in} k^2 H W)$ | 无 | $k \times k$ |
| Depthwise Separable | $C_\text{in} k^2 + C_\text{in} C_\text{out}$ | $O((k^2 + C_\text{out}) C_\text{in} H W)$ | 全部 | $k \times k$ |

### 6. 实现要点

(1) Depthwise 阶段需使用 `groups = C_in`，但在显式实现中等价于对每个通道单独做二维卷积，避免在通道维做求和。

(2) 卷积核张量形状约定为 $W_\text{dw}\in \mathbb{R}^{C_\text{in} \times 1 \times k \times k}$，第二维保留为 1 以兼容 `F.conv2d` 的接口语义。

(3) 题面无 padding、stride = 1，因此 $H_\text{out} = H - k + 1$、$W_\text{out} = W - k + 1$。

(4) Pointwise 阶段实质为对张量 reshape 为 $(B \cdot H_\text{out} \cdot W_\text{out}, C_\text{in})$ 后乘以 $W_\text{pw}^\top$ 的矩阵乘法。

(5) 在数值精度上，两步分解与标准卷积仅在加法顺序上略有差异，与 `F.conv2d` 的等价实现需保持 fp32 累加以避免大尺寸特征图下的舍入误差。

### 7. 主要扩展方向

- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)：在 depthwise 前后加入 $1 \times 1$ 升降维与残差连接，构成倒残差块。
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)：以深度可分离卷积为基元单位，按复合系数同时缩放深度、宽度、分辨率。
- [ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices](https://arxiv.org/abs/1707.01083)：在分组卷积之间插入 channel shuffle，缓解组间信息隔离。
- [ConvNeXt: A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)：以大核 depthwise 卷积模仿 Transformer 的全局感受野。

---

## 75. DDIM Sampling Step

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/ddim-step

### 题目描述

实现 DDIM（去噪扩散隐式模型）的单步确定性采样。

给定当前含噪样本和模型的噪声预测，在不注入随机噪声的情况下计算上一步（噪声更少的）样本。

**签名:** `ddim_step(x_t, noise_pred, alpha_bar_t, alpha_bar_prev) -> Tensor`

**参数:**
- `x_t` — 时间步 t 的含噪样本，形状 (B, ...)
- `noise_pred` — 模型预测的噪声 ε_θ(x_t, t)，形状与 x_t 相同
- `alpha_bar_t` — 标量，当前步的累积噪声调度 ᾱ_t
- `alpha_bar_prev` — 标量，上一步的累积噪声调度 ᾱ_{t-1}

**返回:** x_{t-1}，形状与 x_t 相同

**公式:**
1. 预测 x0：`x0_pred = (x_t - sqrt(1 - ᾱ_t) * noise_pred) / sqrt(ᾱ_t)`
2. 指向 x_t 的方向：`noise_direction = sqrt(1 - ᾱ_{t-1}) * noise_pred`
3. `x_{t-1} = sqrt(ᾱ_{t-1}) * x0_pred + noise_direction`

**示例:**

```python
import torch
x_t = torch.randn(4, 3, 8, 8)
noise_pred = torch.randn(4, 3, 8, 8)
out = ddim_step(x_t, noise_pred, alpha_bar_t=0.5, alpha_bar_prev=0.7)
# result shape: torch.Size([4, 3, 8, 8])
```

**测试样例格式：**

```input-schema
x_t | torch.Tensor | 当前 noisy 样本
noise_pred | torch.Tensor | 预测噪声
alpha_bar_t | float | 当前时间步的 alpha_bar
```

```output-schema
x_prev | torch.Tensor | 上一时间步样本，形状同 x_t
```

### 知识解析

## DDIM 单步采样

### 1. 提出背景

DDPM 训练完毕后，反向采样需要执行 $T = 1000$ 步 $x_{T} \to x_{T-1} \to \dots \to x_0$，每步都要调用一次 UNet。在 $256 \times 256$ 分辨率下，端到端生成单张图像的耗时约 60 秒，远高于 GAN 的毫秒级。瓶颈在于反向链是 Markov 的：从 $x_t$ 到 $x_{t-1}$ 必须严格相邻，无法跳步。

[Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) 提出 DDIM：在不改变训练目标的前提下，将反向过程改写为非 Markov 形式，使得任意时间步对 $\{(t_i, t_{i-1})\}$ 都能进行确定性采样，从而把 $T = 1000$ 步压缩至 $50$ 步甚至更少，且模型权重无需重新训练。

### 2. 核心思想

回顾正向过程 $q(x_t | x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\, x_0, (1 - \bar\alpha_t) I)$，即

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\quad \epsilon \sim \mathcal{N}(0, I)$$

模型 $\epsilon_\theta(x_t, t)$ 学习的是给定 $x_t$ 时对噪声 $\epsilon$ 的预测。一旦预测出 $\hat\epsilon$，便可代数地估计 $x_0$：

$$\hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}$$

DDIM 的洞察：既然能从 $x_t$ 与 $\hat\epsilon$ 推断 $\hat x_0$，便可以「先估 $x_0$，再用同一噪声向量重新合成 $x_{t-1}$」。这构造了一个非马尔可夫但前向边缘分布与 DDPM 一致的采样路径。

### 3. 数学定义

DDIM 一般形式（含随机性参数 $\eta$）：

$$x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2}\,\hat\epsilon + \sigma_t z,\qquad z \sim \mathcal{N}(0, I)$$

其中

$$\sigma_t^2 = \eta\cdot \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\left(1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}}\right)$$

$\eta = 1$ 时退化为 DDPM；$\eta = 0$ 时为完全确定性采样，即参考实现给出的形式：

$$x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1 - \bar\alpha_{t-1}}\,\hat\epsilon$$

整理为：

$$x_{t-1} = \sqrt{\bar\alpha_{t-1}}\cdot \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}} + \sqrt{1 - \bar\alpha_{t-1}}\,\hat\epsilon$$

### 4. 关键设计

**(1) 「方向项」与「$x_0$ 项」分解。** 上式可看作两部分：$\sqrt{\bar\alpha_{t-1}}\,\hat x_0$ 是当前估计的清晰图像按 $t-1$ 时刻的信噪比缩放后的「目标位置」；$\sqrt{1 - \bar\alpha_{t-1}}\,\hat\epsilon$ 是从 $\hat x_0$ 指向 $x_{t-1}$ 的「噪声方向」。在确定性模式下两个方向都使用同一 $\hat\epsilon$，因此采样轨迹完全由初始 $x_T$ 决定。

**(2) 任意时间步子集采样。** DDIM 允许在训练好的 $\bar\alpha_{1..T}$ 上选择任意子序列 $\{\tau_1 < \tau_2 < \dots < \tau_K\}$，并以 $\bar\alpha_{\tau_i}$ 替换上式中的 $\bar\alpha_t$、$\bar\alpha_{t-1}$。这一性质使 $K = 50$ 步采样成为可能。子序列通常等距取或按 $\sqrt{}$ 间距取（后者更聚焦末段）。

**(3) 确定性带来的可逆性。** 当 $\eta = 0$，从 $x_T$ 到 $x_0$ 是确定映射。给定一张真实图像 $x_0$，将其按 DDIM 反向链「编码」回某个 $x_T$ 后，再正常采样可以重建 $x_0$。这是图像编辑（如 SDEdit、prompt-to-prompt）的数学基础。

**(4) 与 ODE 视角的对应。** [Score-Based Generative Modeling Through SDEs](https://arxiv.org/abs/2011.13456) 证明 $\eta = 0$ 的 DDIM 等价于反向概率流 ODE 的一个特定离散化方案。该视角下 DDIM 的「跳步」就是 ODE 求解器的较大步长，理论上误差与步长一阶有关。

### 5. 复杂度与加速比

DDPM 推理总 FLOPs 为 $T \cdot C_\text{UNet}$，其中 $C_\text{UNet}$ 是单次 UNet 前向计算量。DDIM 在 $K \ll T$ 步下的总成本为 $K \cdot C_\text{UNet}$。以 Stable Diffusion v1.5（$C_\text{UNet} \approx 1.4 \times 10^{12}$ FLOPs / step）为例，$T = 1000 \to K = 50$ 的加速比为：

$$\text{Speedup} = \frac{T}{K} = 20$$

在不损失视觉质量的前提下，DDIM 把单张图像生成时间从分钟级降至秒级，是 Stable Diffusion 能够进入 web 应用的关键。

### 6. 推理流程

完整推理循环（确定性 DDIM）：

```
x = randn(shape)
for i in reversed(range(K)):
    t      = tau[i]
    t_prev = tau[i-1] if i > 0 else -1
    eps    = model(x, t)
    a_t    = alpha_bar[t]
    a_prev = alpha_bar[t_prev] if t_prev >= 0 else 1.0
    x0_pred = (x - sqrt(1 - a_t) * eps) / sqrt(a_t)
    x = sqrt(a_prev) * x0_pred + sqrt(1 - a_prev) * eps
```

末步 $t_{prev} = -1$ 时取 $\bar\alpha_{-1} = 1$，得到 $x_{-1} = \hat x_0$，即最终图像。

### 7. 与 DDPM、ODE 求解器的对比

| 方法 | 步数 | 随机性 | 模型重训练 | 加速比 |
|---|---|---|---|---|
| DDPM | $1000$ | 高 | — | $1$ |
| DDIM ($\eta = 1$) | $1000$ | 高 | 否 | $1$ |
| DDIM ($\eta = 0$) | $50$ | 无 | 否 | $20$ |
| DPM-Solver++ | $20$ | 无 | 否 | $50$ |
| Consistency Models | $1$–$4$ | 无 | 是 | $250+$ |

### 8. 实现要点

(1) $\bar\alpha_t$ 与 $\bar\alpha_{t-1}$ 必须使用同一调度表。若推理调度与训练调度不一致（例如训练 cosine、推理 linear），会出现颜色偏移。

(2) `alpha_bar_prev` 在 $i = 0$（最后一步）应取 $1.0$，对应 $\bar\alpha_{-1}$ 的边界值；某些实现错误地取 $\bar\alpha_0$，会导致最终图像略偏灰。

(3) 数值稳定性：$\sqrt{\bar\alpha_t}$ 在 $t \to T$ 时趋近 $0$，$1/\sqrt{\bar\alpha_t}$ 会放大数值。建议在 fp32 下完成最后几步的 $x_0$ 预测。

(4) Classifier-free guidance（CFG）下，$\hat\epsilon = (1 + w)\epsilon_\text{cond} - w\,\epsilon_\text{uncond}$；将该融合后的 $\hat\epsilon$ 代入 DDIM 公式，无需修改采样器结构。

(5) DDIM Inversion：把上述循环正向跑（从 $x_0$ 到 $x_T$）即可获得对应噪声编码，常用于图像编辑；该过程对模型预测误差敏感，需启用 fp32 并避免 CFG。

### 9. 主要扩展方向

- [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://arxiv.org/abs/2206.00927)：将反向链视为半线性 ODE，使用高阶求解器进一步压缩至 10 步。
- [PNDM: Pseudo Numerical Methods for Diffusion Models on Manifolds](https://arxiv.org/abs/2202.09778)：把 Adams-Bashforth 多步法应用到扩散采样。
- [Consistency Models](https://arxiv.org/abs/2303.01469)：训练阶段引入一致性损失，使单步采样可行。
- [Rectified Flow](https://arxiv.org/abs/2209.03003)：通过 reflow 训练把路径拉直，1–4 步即可生成。
- [LCM-LoRA: A Universal Stable-Diffusion Acceleration Module](https://arxiv.org/abs/2311.05556)：以 LoRA 形式蒸馏出 4 步采样的 Stable Diffusion。

DDIM 是从扩散模型走向实际应用的第一块基石；后续所有「加速采样器」都直接或间接以 DDIM 为参考实现。


---

## 76. 跨模态注意力

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/cross-modal-attention

### 题目描述

实现跨模态注意力机制。

在多模态模型中，跨模态注意力允许一种模态（如文本）关注另一种模态（如图像），实现信息融合。

**签名:** `cross_modal_attention(query, kv_features, d_model, num_heads) -> Tensor`

**参数:**
- `query` — 查询序列 (B, S_q, D)，如文本 tokens
- `kv_features` — 键值序列 (B, S_kv, D)，如图像 patches
- `d_model` — 模型维度
- `num_heads` — 注意力头数

**返回:** 注意力输出 (B, S_q, D)

**约束:**
- 使用 Q 来自 query，K/V 来自 kv_features
- 多头注意力 + 缩放点积
- 不需要投影矩阵（直接 reshape 为多头）

**示例:**

```python
import torch

B, S_q, S_kv, D = 2, 10, 49, 64
query = torch.randn(B, S_q, D)       # 文本 tokens
kv_features = torch.randn(B, S_kv, D) # 图像 patches (7x7)

output = cross_modal_attention(query, kv_features, D, num_heads=8)
# output.shape = (2, 10, 64)
```

**测试样例格式：**

```input-schema
query | torch.Tensor | 参数 query
kv_features | torch.Tensor | 参数 kv_features
```

```output-schema
out | torch.Tensor | 跨模态注意力输出，形状 (B, S_q, D)
```

### 知识解析

## 跨模态注意力（Cross-Modal Attention）

### 1. 提出背景

单模态模型在视觉或语言领域已取得成功，但多模态任务（VQA、image captioning、视频描述、文生图）要求模型在两种或更多模态之间建立细粒度的对应关系。简单的「拼接 + 自注意力」方式在多模态联合训练中存在两个问题：序列长度成倍增加导致 $O((S_v + S_t)^2)$ 的二次计算；自注意力对同模态 token 的关注会主导早期训练。

跨模态注意力（cross-modal attention）的设计目标：让一个模态的 token 作为 query，另一模态的 token 作为 key / value，定向地把另一模态的信息融合进来，从而显式建模「文本看图像」「图像看文本」等不对称关系。该机制由 [ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations](https://arxiv.org/abs/1908.02265) 系统化引入视觉-语言预训练。

### 2. 核心思想

回顾标准自注意力 $\text{Attn}(Q, K, V) = \text{softmax}(QK^\top / \sqrt{d_k})V$。「跨模态」二字仅指 $Q$ 与 $K, V$ 的来源不同：

$$Q = X_\text{query}\,W_Q,\quad K = X_\text{kv}\,W_K,\quad V = X_\text{kv}\,W_V$$

其中 $X_\text{query} \in \mathbb{R}^{B \times S_q \times D}$ 与 $X_\text{kv} \in \mathbb{R}^{B \times S_{kv} \times D}$ 分别来自两种模态。输出张量与 $X_\text{query}$ 的序列形状一致：

$$\text{Output} \in \mathbb{R}^{B \times S_q \times D}$$

这一非对称结构使得 query 模态在「读取」kv 模态的同时不会被 kv 模态干扰其自身的隐藏状态——隐藏状态的维度与位置都由 query 决定。

### 3. 数学定义（多头版本）

记 head 数 $H$、每头维度 $D_h = D / H$。参考实现题面省略了投影矩阵，直接将 query 与 kv 重塑为多头：

$$Q = \text{reshape}(X_\text{query}, B, S_q, H, D_h)^\top \in \mathbb{R}^{B \times H \times S_q \times D_h}$$

$$K, V = \text{reshape}(X_\text{kv}, B, S_{kv}, H, D_h)^\top \in \mathbb{R}^{B \times H \times S_{kv} \times D_h}$$

每头独立计算注意力：

$$\text{head}_h = \text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{D_h}}\right) V_h$$

合并多头后输出形状 $(B, S_q, D)$。复杂度 $O(B\,H\,S_q\,S_{kv}\,D_h) = O(B\,D\,S_q\,S_{kv})$，与自注意力相比由 $O(S^2 D)$ 变为 $O(S_q S_{kv} D)$，当 $S_q \ll S_{kv}$（如几十个文本 token 关注上千个视觉 patch）时计算量显著降低。

### 4. 关键设计

**(1) 非对称模态角色。** 设计跨模态层时需先决定哪一模态做 query。在 image captioning 中，文本是 query、图像是 kv（文本「读取」图像信息生成下一个 token）；在文生图 cross-attention 中，图像隐变量是 query、文本是 kv（图像「读取」文本提示进行去噪）。Stable Diffusion 的 UNet 在每个 ResBlock 之后插入一次「图像 → 文本」的 cross-attention。

**(2) 维度对齐。** $X_\text{query}$ 与 $X_\text{kv}$ 必须有相同的 hidden dim $D$。原始视觉特征（如 ViT 的 768、ResNet 的 2048）需要先经过线性投影统一到目标 $D$。投影通常在第一层 cross-attention 之前一次性完成，避免每层重复。

**(3) 缩放因子 $1/\sqrt{D_h}$。** 与自注意力一致，防止内积尺度随 $D_h$ 增大而饱和。对于多模态场景，两种模态的 embedding 范数可能差异较大，缩放因子能够部分缓解该问题，但通常还需额外的 LayerNorm。

**(4) Mask 设计。** 视觉端通常无需 causal mask（图像所有 patch 可同时被看到），文本端在自注意力中保留 causal mask 即可。Cross-attention 一般不引入额外 mask，除非要做「图像区域 hard alignment」（如 SAM 中的 point prompt）。

### 5. 与自注意力的形状对比

| 模式 | $Q$ 来源 | $K, V$ 来源 | 输出形状 | 复杂度 |
|---|---|---|---|---|
| Self-Attention | $X$ | $X$ | $(B, S, D)$ | $O(S^2 D)$ |
| Cross-Attention | $X_q$ | $X_{kv}$ | $(B, S_q, D)$ | $O(S_q S_{kv} D)$ |
| Masked Self-Attention | $X$ | $X$（前缀） | $(B, S, D)$ | $O(S^2 D)$ |

### 6. 在主流多模态模型中的应用

**ViLBERT** 使用两条并行的 Transformer 流，分别处理图像与文本，每隔几层用一次双向 cross-attention 交换信息。**Flamingo**（[Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)）在冻结的语言模型中插入 Gated Cross-Attention 层，让文本 token 关注图像特征，门控初始化为 $0$ 保证训练初期不破坏语言模型。**BLIP-2**（[BLIP-2](https://arxiv.org/abs/2301.12597)）的 Q-Former 用一组可学习 query token 通过 cross-attention 从视觉编码器抽取信息，再喂给 LLM。**Stable Diffusion** 的 UNet 在每个空间分辨率层级插入「latent → text embedding」cross-attention，是文生图条件控制的核心机制。

### 7. 实现要点

(1) `reshape` 与 `transpose` 的顺序：`view(B, S, H, Dh).transpose(1, 2)` 得到 $(B, H, S, D_h)$，是计算 attention 矩阵的标准布局；颠倒顺序会让 head 之间的特征错位。

(2) 当 $S_q$ 与 $S_{kv}$ 都较大（如长视频 + 长字幕）时，cross-attention 仍可能成为瓶颈。可考虑 FlashAttention 在非对称场景下的实现，或对 kv 序列做下采样（Perceiver 风格）。

(3) 是否使用单独的 $W_Q, W_K, W_V$：参考实现题面简化为 reshape，工程实现中应保留三个线性层，否则不同模态共享同一空间，限制表达力。

(4) Dropout 通常作用在 attention weights 上（在 softmax 之后）；多模态场景下若两模态数据量差距大，dropout 率可分别设置。

(5) 推理阶段若多次以同一图像、不同文本生成，可缓存图像端的 $K, V$（图像不变）：

$$K_v, V_v = X_v\,W_K, X_v\,W_V$$

只需计算一次，与 LLM 的 KV cache 思路相似。

### 8. 与相关方法对比

| 模型 | Cross-Attention 形式 | 模态主导 | 应用 |
|---|---|---|---|
| ViLBERT | 双向 co-attention | 对称 | VQA |
| Flamingo | Gated cross-attn | 文本主导 | few-shot VLM |
| BLIP-2 | Q-Former cross-attn | query 主导 | 图文 LLM |
| Stable Diffusion | Latent cross-attn | 图像主导 | 文生图 |
| LLaVA | 输入端拼接 | 文本主导 | 多模态 LLM |

### 9. 主要扩展方向

- [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206)：用少量可学习 latent 反复对长序列做 cross-attention，将复杂度从 $O(S^2)$ 降到 $O(N \cdot S)$。
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)：Gated Cross-Attention 让 cross-attention 在训练初期对语言模型「无害」。
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)：Q-Former 通过 cross-attention 桥接视觉编码器与冻结 LLM。
- [Cross-Attention is All You Need](https://arxiv.org/abs/2104.08771)：探讨纯 cross-attention 在机器翻译中的表现，证明 self-attention 并非必需。
- [Set Transformer](https://arxiv.org/abs/1810.00825)：用 Inducing Points 实现的稀疏 cross-attention，提升对集合数据的处理效率。

跨模态注意力是所有现代多模态架构的基础原语，无论是文生图、图生文、还是视频理解，绝大多数模型都在不同位置以不同形式调用它。


---

## 77. Cross-Entropy Loss

- 难度：EASY
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/cross-entropy

### 题目描述

实现分类交叉熵损失。

交叉熵衡量预测 logits 与真实类别标签之间的差异，是分类任务的标准损失函数。

**签名:** `cross_entropy_loss(logits, targets) -> Tensor`

**参数:**
- `logits` — 原始分数 (B, C)，C 为类别数
- `targets` — 真实类别索引 (B,)

**返回:** 标量平均损失

**约束:**
- 必须数值稳定（处理大 logits）
- 使用 log-sum-exp 技巧保证稳定性

**示例:**

```python
import torch
logits = torch.randn(4, 10)
targets = torch.randint(0, 10, (4,))
out = cross_entropy_loss(logits, targets)
ref = torch.nn.functional.cross_entropy(logits, targets)
# result shape: torch.Size([]), values: 2.997688055038452
```

**测试样例格式：**

```input-schema
logits | torch.Tensor | logits 张量
targets | torch.Tensor | 目标 id 张量
```

```output-schema
loss | torch.Tensor | 标量交叉熵损失
```

### 知识解析

## Cross-Entropy 损失

### 1. 提出背景

分类任务的核心问题是：给定特征 $x$，输出对 $C$ 个类别的概率分布 $p(y|x)$。模型通过最大化训练集似然学习参数：

$$\mathcal{L}_\text{MLE} = -\sum_{i=1}^{N} \log p(y_i | x_i)$$

这正是离散分布上的交叉熵。回归任务的 MSE 来自高斯似然，分类任务的 cross-entropy 来自 categorical 似然，二者都是最大似然原理的具体实例。

直接实现存在两个数值问题：(1) softmax 中的 $\exp(z_i)$ 在 $z_i$ 较大时溢出 fp32 上界 $3.4 \times 10^{38}$；(2) softmax 输出极小时再取 log 会因 fp32 尾数精度损失梯度。两个问题都需要 log-sum-exp 技巧（LSE）来解决。

### 2. 核心思想

交叉熵衡量两个分布 $P$、$Q$ 的不匹配程度：

$$H(P, Q) = -\sum_x P(x) \log Q(x)$$

当 $P$ 为 one-hot 真实分布、$Q$ 为模型 softmax 输出时，$H(P, Q) = -\log Q(y^\star)$，即仅需关注真实类位置的预测概率。最小化交叉熵等价于让模型输出尽可能贴近真实分布。

从信息论角度，$H(P, Q) = H(P) + D_\text{KL}(P \| Q)$，由于 $H(P)$ 与模型无关，最小化交叉熵等价于最小化 KL 散度，二者只差一个常数。

### 3. 数学定义

给定 logits $z \in \mathbb{R}^{B \times C}$ 与类别标签 $y \in \{0, \dots, C-1\}^B$。softmax 概率：

$$p_{i,c} = \frac{\exp(z_{i,c})}{\sum_{c'=0}^{C-1} \exp(z_{i,c'})}$$

交叉熵损失：

$$\mathcal{L}_\text{CE} = -\frac{1}{B}\sum_{i=1}^{B} \log p_{i, y_i}$$

数值稳定形式通过减去行最大值改写：

$$\log p_{i,c} = z_{i,c} - z_{i,\max} - \log \sum_{c'} \exp(z_{i,c'} - z_{i,\max})$$

其中 $z_{i,\max} = \max_c z_{i,c}$。所有 $\exp$ 自变量 $\le 0$，绝不会溢出；最小可表示 $\exp(-87) \approx 10^{-38}$ 落在 fp32 下界以上。

复杂度为 $O(BC)$（一次行最大、两次行求和、一次 gather）。

### 4. 关键设计

**(1) 梯度的简洁形式。** 直接对 logits 求导：

$$\frac{\partial \mathcal{L}}{\partial z_{i,c}} = p_{i,c} - \mathbb{1}[c = y_i]$$

即"预测概率减真实分布"。这一形式有三个优势：(a) 数值稳定（softmax 与对数已合并）；(b) 计算成本与 forward 几乎相同；(c) 梯度幅值天然有界 $|\partial \mathcal{L} / \partial z_{i,c}| \le 1$，与平方误差相比更易控制。

**(2) Log-Sum-Exp 重写。** 直接计算 $\log \sum_c \exp(z_c)$ 时若 $z_{\max} = 1000$，$\exp(1000)$ 立即溢出；减去最大值后：

$$\text{LSE}(z) = z_\max + \log \sum_c \exp(z_c - z_\max)$$

保证最大项的 $\exp$ 恰为 $1$，其余项 $\exp(z_c - z_\max) \in (0, 1]$，求和后取对数无精度损失。

**(3) 与 sigmoid + BCE 的区别。** 二分类下 softmax + CE 与 sigmoid + BCE 形式上等价（互推），但 softmax 强制 $\sum_c p_c = 1$（互斥假设），sigmoid 允许多标签共存。多标签场景应选 BCE。

**(4) 与 NLL Loss 的关系。** PyTorch 中 `nn.CrossEntropyLoss = LogSoftmax + NLLLoss`，分离实现允许用户直接传入已经是 log-prob 的张量，便于知识蒸馏等场景复用 LogSoftmax 中间结果。

### 5. 复杂度与显存

对 $B = 32$、$C = 50257$（GPT-2 词表）：

- 前向计算量：$O(BC) = 1.6 \times 10^6$ FLOPs（softmax + log + gather）
- 显存：logits $1.6 \times 10^6 \times 4\,\text{B} = 6.4\,\text{MB}$；中间 log-probs 同等大小

语言模型场景 $B \to BS$（batch 乘序列长），$B = 4$、$S = 2048$、$C = 50257$ 时 logits 显存 $1.6\,\text{GB}$，是训练显存的主要消耗项之一，需用 chunked cross-entropy 或 fused kernel（如 Liger）优化。

### 6. 实现要点

(1) 不要手写 `(logits.exp() / logits.exp().sum()).log()`，应使用 `F.log_softmax(logits, dim=-1)`，二者数学等价但前者会失败于 fp16。

(2) 取目标位置时用 `gather(-1, targets.unsqueeze(-1))` 而非 Python loop，可保留 batch 维并启用 GPU 并行。

(3) `ignore_index` 用于忽略 padding 等无效位置：实现上将这些位置的损失置 $0$，分母改为有效 token 数。

(4) `reduction='sum'/'mean'/'none'`：训练通常 `mean` 与 batch 大小解耦；与 ignore 配合时 PyTorch 默认按有效样本数取均值而非总样本数。

(5) 类别权重 `weight` 参数实现 $\sum_i w_{y_i} \cdot (-\log p_{i, y_i})$，长尾分类常用。

### 7. 与相关损失对比

| 损失 | 适用 | 数值稳定方式 | 输出域 |
|---|---|---|---|
| Cross-Entropy | 多类互斥 | log-softmax | 概率分布 |
| BCE With Logits | 多标签 / 二分类 | log-sigmoid | 独立伯努利 |
| MSE | 回归 | 无需 | 实数 |
| KL Divergence | 软目标 | log-softmax × 2 | 分布对齐 |

### 8. 主要扩展方向

- 标签平滑（Label Smoothing）：把 one-hot 目标改为 $(1-\varepsilon) \cdot y + \varepsilon / C$，缓解过自信。
- Focal Loss：调制因子 $(1 - p_t)^\gamma$ 聚焦困难样本。
- Chunked / Fused Cross-Entropy：在大词表语言模型训练中分块计算 logits 与 loss，降低显存峰值。
- Distillation / KL：用教师 softmax 替代 one-hot 目标，使学生学习软分布。


---

## 78. Multi-Head Cross-Attention

- 难度：MEDIUM
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/cross-attention

### 题目描述

实现多头交叉注意力（nn.Module）。

交叉注意力让解码器关注编码器输出：Q 来自一个序列，K/V 来自另一个序列，不使用因果掩码。

**签名:** `MultiHeadCrossAttention(d_model, num_heads)`（nn.Module）

**前向传播:** `forward(x_q, x_kv) -> Tensor`
- `x_q` — 查询输入 (B, S_q, d_model)
- `x_kv` — 键/值输入 (B, S_kv, d_model)

**返回:** 注意力输出 (B, S_q, d_model)

**约束:**
- 使用独立的 W_q、W_k、W_v、W_o 线性投影
- Q 和 KV 可以有不同的序列长度

**示例:**

```python
import torch, torch.nn as nn
attn = MultiHeadCrossAttention(d_model=64, num_heads=4)
```

**测试样例格式：**

```input-schema
d_model | int | 模型维度
query | torch.Tensor | 参数 query
kv | torch.Tensor | 参数 kv
num_heads | int | head 数
```

```output-schema
out | torch.Tensor | 交叉注意力输出，形状 (B, S_q, D)
```

### 知识解析

## Multi-Head Cross-Attention：多头交叉注意力

### 1. 提出背景

自注意力让序列内部 token 互相交流，但许多任务的输入与输出来自两个不同的序列：机器翻译有源句与目标句，图像描述有图像 patch 序列与文本 token 序列，检索增强生成有文档 chunk 与查询。让一个序列的 query 去检索另一个序列的 key/value——这就是交叉注意力的角色。

交叉注意力由 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 在 encoder–decoder Transformer 中提出，至今仍是 T5、BART、Whisper、Flamingo 等多模态/Seq2Seq 模型的核心连接组件。

### 2. 数学定义

设解码侧输入 $X_\text{dec} \in \mathbb{R}^{B \times S_q \times d}$，编码侧输入 $X_\text{enc} \in \mathbb{R}^{B \times S_{kv} \times d}$。Q 来自解码侧，K/V 来自编码侧：

$$Q = X_\text{dec} W^Q,\quad K = X_\text{enc} W^K,\quad V = X_\text{enc} W^V$$

随后沿 head 维切分、做缩放点积注意力、拼回输出：

$$\text{CrossAttn}(X_\text{dec}, X_\text{enc}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

其中 $\text{head}_i = \text{softmax}((Q_i K_i^\top)/\sqrt{d_k}) V_i$。注意力矩阵 $A \in \mathbb{R}^{B \times h \times S_q \times S_{kv}}$ 一般不是方阵，也通常不需要因果掩码——decoder 当前位置可以看到 encoder 的任意位置。

### 3. 关键设计

**(1) Q 与 K/V 异源是交叉注意力的本质。**

把 $X_\text{enc} = X_\text{dec}$ 替换进公式，交叉注意力立即退化为自注意力——自注意力是交叉注意力的一个特例。

**(2) K/V 序列长度可不同于 Q。**

T5 中 encoder 长度 $S_{kv}$ 通常是输入文本长度，decoder 解码到第 $S_q$ 步时只看到自己的 $S_q$ 个位置，但每一步都能完整地查询所有 $S_{kv}$ 个 encoder 输出，实现层必须支持非方阵注意力矩阵。

**(3) K/V 投影可以预计算并缓存。**

decoder 自回归地生成 $S_q$ 个 token 时，encoder 输出在整轮生成中固定不变。$K, V$ 只需在第一步算一次，后续每步复用——这是 encoder–decoder 推理在跨注意力上几乎零增量开销的原因。

**(4) 通常无因果掩码。**

decoder 的目的是为当前 query 收集 encoder 的所有信息，因此交叉注意力一般是全注意力（仅含 padding 掩码以屏蔽 $X_\text{enc}$ 中的填充 token）。decoder 内部的因果性由 decoder 的**自注意力**子层负责。

### 4. 与自注意力的对比

| 维度 | 自注意力 | 交叉注意力 |
|---|---|---|
| Q 来源 | 同一序列 | decoder 隐状态 |
| K/V 来源 | 同一序列 | encoder 输出 |
| 序列长度 | $S_q = S_k$ | 一般 $S_q \ne S_{kv}$ |
| 掩码 | 因果或全连接 | 通常无因果，仅 padding |
| 推理缓存 | KV cache 随生成增长 | encoder 端 K/V 一次性预计算 |

### 5. 参数与显存

参数量与多头自注意力完全一致 $P_\text{cross} = 4 d^2$。注意力矩阵显存：

$$M_\text{attn} = B \cdot h \cdot S_q \cdot S_{kv} \cdot 4\,\text{B}$$

取 $d = 1024, h = 16, S_q = 64, S_{kv} = 4096, B = 32$ 时 $M_\text{attn} \approx 512\,\text{MB}$。长上下文检索场景中 $S_{kv}$ 可达数十万，Flash Cross Attention 与 KV cache 复用都是必要优化。

### 6. 实现要点

(1) 必须为 Q 与 K/V 准备**独立**的 `W_q`、`W_k`、`W_v`；不能像自注意力那样把三者合并到 `Linear(d, 3d)`，因为 Q 与 K/V 的输入张量不同。

(2) 接口约定一般为 `forward(x_q, x_kv)`，把 query 放第一位与 PyTorch `nn.MultiheadAttention(query, key, value)` 保持一致。

(3) 多模态场景中 $X_\text{enc}$ 可能来自视觉 encoder，维度未必等于 $d_\text{model}$。常见做法是在交叉注意力前加 `Linear(d_\text{vision}, d_\text{model})` 做对齐。

(4) padding mask 形状为 `(B, S_{kv})`，需广播到 `(B, 1, 1, S_{kv})` 再加到 logits 上，不应错误地用因果上三角。

(5) 推理时把 encoder 输出和它的 K/V 缓存一并保存，后续 decoder 步骤直接读取，避免重复投影。

### 7. 与相关结构的关系

encoder–decoder Transformer 每个 decoder block 由 self-attn + cross-attn + FFN 三段组成；Perceiver IO 用少量 latent query 通过交叉注意力对超长输入做信息瓶颈压缩；Flamingo / BLIP-2 用 cross-attention 把视觉特征注入冻结的语言模型；RAG 把检索到的文档作为 KV，生成模型当前隐状态作为 Q。

### 8. 主要扩展方向

- [Perceiver IO: A General Architecture for Structured Inputs & Outputs](https://arxiv.org/abs/2107.14795)：用一组可学习 latent 反复做交叉注意力，把任意模态压缩到固定维度。
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)：在冻结 LM 的层间插入门控交叉注意力。
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)：Q-Former 通过 32 个可学习 query 与图像 patch 做交叉注意力。
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)：把检索文档作为 cross-attention 的 KV，赋予生成模型外部知识。

交叉注意力是把"两个序列"接到一起的最简洁通用算子；它在 Seq2Seq、多模态、检索增强等所有跨模态/跨序列任务中都扮演核心角色。


---

## 79. 余弦相似度

- 难度：EASY
- 分类：基础层
- 链接：https://llmforge.cn/problems/cosine-similarity

### 题目描述

实现余弦相似度计算。

**签名:** `cosine_sim(a, b, eps=1e-8) -> Tensor`

**参数:**
- `a, b` — 输入向量 (B, D) 或 (D,)
- `eps` — 防止除零的小常数

**返回:** 余弦相似度 [-1, 1]

**约束:**
- cos_sim = (a·b) / (|a| * |b|)
- 需要处理零向量

**示例:**

```python
import torch

a = torch.tensor([1.0, 0.0])
b = torch.tensor([0.0, 1.0])

sim = cosine_sim(a, b)
# sim = 0.0（正交向量）

c = torch.tensor([1.0, 2.0, 3.0])
d = torch.tensor([1.0, 2.0, 3.0])
sim = cosine_sim(c, d)
# sim = 1.0（相同向量）
```

**测试样例格式：**

```input-schema
a | torch.Tensor | 参数 a
b | torch.Tensor | 批量 B
```

```output-schema
sim | float | 余弦相似度，值域 [-1, 1]；输入为 1-D 向量时返回标量，输入为 2-D 张量时返回 batch-wise 相似度向量
```

### 知识解析

## Cosine Similarity：余弦相似度

### 1. 提出背景

度量两个向量 $a, b \in \mathbb{R}^d$ 的相似程度可以用欧氏距离 $\|a - b\|_2$，但欧氏距离受向量模长影响显著。对文本嵌入、图像特征等表征学习场景，方向通常比模长更具语义意义：两段长度悬殊的文本可能讲述同一主题，对应嵌入向量方向接近但模长相差数倍。余弦相似度通过显式归一化模长，把度量限定在单位超球面上的几何夹角。

### 2. 数学定义

余弦相似度定义为两个向量的点积除以模长之积：

$$\cos(a, b) = \frac{\langle a, b \rangle}{\|a\|_2 \, \|b\|_2} = \frac{\sum_{i=1}^{d} a_i b_i}{\sqrt{\sum_{i=1}^{d} a_i^2} \, \sqrt{\sum_{i=1}^{d} b_i^2}}$$

几何上等于 $a$ 与 $b$ 之间夹角 $\theta$ 的余弦：

$$\cos(a, b) = \cos\theta \in [-1, 1]$$

- $\cos(a, b) = 1$：方向完全一致；
- $\cos(a, b) = 0$：正交；
- $\cos(a, b) = -1$：方向相反。

### 3. 与欧氏距离的关系

若先将 $a, b$ 归一化为单位向量 $\hat a = a / \|a\|, \hat b = b / \|b\|$，则：

$$\|\hat a - \hat b\|_2^2 = \|\hat a\|_2^2 + \|\hat b\|_2^2 - 2 \langle \hat a, \hat b \rangle = 2 - 2\cos(a, b)$$

即在单位球面上欧氏距离与余弦相似度严格等价，二者排序结果一致。这一性质使得 FAISS、ScaNN 等向量检索引擎在内部把余弦检索转化为内积检索，享受 SIMD 加速。

### 4. 关键设计

**(1) 数值稳定的零向量处理。**

当 $\|a\|_2$ 接近 0 时直接除法会产生 NaN 或 Inf。常见做法是引入下界 $\varepsilon$：

$$\cos(a, b) = \frac{\langle a, b \rangle}{\max(\|a\|_2, \varepsilon) \cdot \max(\|b\|_2, \varepsilon)}$$

实现上对应 `a.norm(dim=-1).clamp(min=eps)`，$\varepsilon$ 通常取 $10^{-8}$（fp32）或 $10^{-6}$（fp16）。

**(2) 批量计算的维度约定。**

对 $A, B \in \mathbb{R}^{B \times d}$ 逐对计算，使用沿最后一维的求和：

$$\text{sim}_b = \frac{\sum_i A_{b,i} B_{b,i}}{\|A_b\|_2 \|B_b\|_2}$$

维度签名为 `(B, D) × (B, D) → (B,)`。若需要构造相似度矩阵则改用 $\hat A \hat B^\top$，输出 $(B_1, B_2)$。

**(3) 范数维度与广播。**

`a.norm(dim=-1)` 返回比输入少一维的张量，与点积结果同形，可直接相除；若使用 `keepdim=True` 则需要在最后再 squeeze。

### 5. 在表征学习中的角色

对比学习损失 InfoNCE 把同一图像两种增强视图的余弦相似度作为正样本得分：

$$\mathcal{L} = -\log \frac{\exp(\cos(z_i, z_i^+) / \tau)}{\sum_{j} \exp(\cos(z_i, z_j) / \tau)}$$

温度 $\tau$ 控制分布尖锐程度，$\tau \to 0$ 时模型只关注最相似的负样本，$\tau \to \infty$ 退化为均匀分布。Sentence-BERT、CLIP、SimCSE 均以余弦相似度作为表征度量。

### 6. 与其他相似度度量的对比

| 度量 | 取值范围 | 模长敏感 | 计算复杂度 | 典型用途 |
|---|---|---|---|---|
| 点积 $a \cdot b$ | $\mathbb{R}$ | 是 | $O(d)$ | 注意力打分 |
| 余弦相似度 | $[-1, 1]$ | 否 | $O(d)$ | 文本/图像检索 |
| 欧氏距离 | $[0, \infty)$ | 是 | $O(d)$ | 聚类、KNN |
| 曼哈顿距离 | $[0, \infty)$ | 是 | $O(d)$ | 高维稀疏向量 |
| Mahalanobis 距离 | $[0, \infty)$ | 协方差归一化 | $O(d^2)$ | 异常检测 |

### 7. 实现要点

(1) 输入支持 `(D,)` 与 `(B, D)` 两种形状时，沿 `dim=-1` 求和与求范数即可保持一致语义。

(2) 当 fp16 训练时点积易溢出，可先做范数归一化再相乘：

$$\cos(a, b) = \langle a / \|a\|_2, b / \|b\|_2 \rangle$$

该等价形式使中间值有界于 $[-1, 1]$，数值更稳定。

(3) `clamp(min=eps)` 对 norm 而非对最终结果，避免破坏正交（$\cos = 0$）样本的精度。

(4) 检索系统在向量入库时一次性归一化，查询时只需点积，省去重复开根号。

(5) 训练阶段若 $a, b$ 取自不同分布，应同时归一化以确保对称性；非对称双塔模型常在两侧使用独立的归一化分支。

### 8. 主要扩展方向

- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084)：以余弦相似度作为句对表征学习目标。
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)：CLIP 用归一化嵌入的余弦相似度对齐图文。
- [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821)：基于 Dropout 噪声的对比学习，骨干度量为余弦相似度。
- [Angular Margin Losses for Face Recognition](https://arxiv.org/abs/1801.07698)：ArcFace 在余弦相似度上加入角度间隔，强化类间分离。

---

## 80. Cosine LR Scheduler with Warmup

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/cosine-lr

### 题目描述

实现带线性预热的余弦学习率调度。

该调度器在预热阶段线性增加学习率，之后按余弦曲线衰减，广泛用于 Transformer 训练。

**签名:** `cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr=0.0) -> float`

**参数:**
- `step` — 当前训练步数
- `total_steps` — 总步数
- `warmup_steps` — 预热步数
- `max_lr`, `min_lr` — 峰值和最小学习率

**返回:** 浮点数学习率

**约束:**
- 预热阶段：从 0 线性增加到 max_lr
- 衰减阶段：`min_lr + 0.5*(max_lr-min_lr)*(1+cos(pi*progress))`

**示例:**

```python
lr = cosine_lr_schedule(step=0, total_steps=100, warmup_steps=10, max_lr=0.001, min_lr=0.0)
```

**测试样例格式：**

```input-schema
step | int | 当前步
total_steps | int | 总步数
warmup_steps | int | warmup 步数
max_lr | float | 最大学习率
```

```output-schema
lr | float | 当前步学习率；warmup 后按 cosine 衰减到 0
```

### 知识解析

## Cosine LR Scheduler with Warmup：余弦学习率调度

### 1. 提出背景

固定学习率训练 Transformer 类模型存在两个矛盾：

1. **初期不稳定**：模型权重远离最优，Adam 的二阶矩估计 $\hat v$ 尚未收敛，使用较大 lr 容易让训练发散；
2. **后期需精修**：接近收敛时大 lr 会在最优点周围震荡，需要逐步降低。

余弦衰减 + 线性 warmup 组合提供了一条平滑、超参少、效果稳健的曲线，已成为 LLM 预训练的默认选择。

### 2. 核心思想

余弦衰减形式由 [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) 提出（原始版本含 warm restart），warmup 思路可追溯到 [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677)。

两段式调度的核心思想：

- 前 $T_w$ 步（warmup）线性把 lr 从 0 抬到峰值 $\eta_\text{max}$；
- 之后用余弦曲线把 lr 从 $\eta_\text{max}$ 平滑降到 $\eta_\text{min}$。

余弦函数相对于线性 / 阶梯衰减的优势：起点导数为 0（warmup 切换处平滑），终点导数为 0（接近收敛时变化缓和），中间快速衰减，整体呈「先慢、再快、再慢」的 S 形。

### 3. 数学定义

记当前步 $t \in \{0, 1, \dots, T-1\}$，warmup 步数 $T_w$，总步数 $T$，峰值 $\eta_\text{max}$，下限 $\eta_\text{min}$：

$$\eta_t = \begin{cases}
\eta_\text{max} \cdot \dfrac{t}{T_w} & 0 \le t < T_w \\[8pt]
\eta_\text{min} + \dfrac{1}{2}(\eta_\text{max} - \eta_\text{min})\!\left(1 + \cos\!\left(\pi \cdot \dfrac{t - T_w}{T - T_w}\right)\right) & T_w \le t < T
\end{cases}$$

边界检查：
- $t = 0$：$\eta_0 = 0$；
- $t = T_w$：$\eta = \eta_\text{max}$（两段衔接连续）；
- $t = T - 1$：$\cos(\pi) = -1$，$\eta \approx \eta_\text{min}$；
- $t \ge T$：应 clamp 到 $\eta_\text{min}$，防止数值越界。

### 4. 关键设计

**(1) Warmup 的必要性。**

Adam 的更新方向依赖二阶矩 $\hat v = m_2 / (1 - \beta_2^t)$。$t$ 很小时，$\hat v$ 由少量样本估计，方差大；若直接用 $\eta_\text{max}$ 更新，等价于在不可靠方向上迈大步。线性 warmup 给 Adam 至少 $1/(1-\beta_2) \approx 1000$ 步去稳定 $\hat v$。

**(2) 终点 $\eta_\text{min}$ 不设为 0。**

常见取 $\eta_\text{min} = 0.1 \eta_\text{max}$。零学习率会让训练后期完全停滞，部分参数仍需缓慢调整。保留下限可确保末段持续更新。

**(3) Warmup 步数选择。**

LLM 预训练常取 $T_w / T \approx 0.5\% \sim 2\%$，绝对值约 $1000 \sim 5000$ 步。Warmup 过长浪费计算预算，过短则失去稳定作用。

**(4) 余弦周期与训练总长对齐。**

余弦曲线只走一个半周期（从 $\cos 0 = 1$ 到 $\cos \pi = -1$）。若中途想继续训练，应使用 warm restart 版本（SGDR）而非简单延伸余弦曲线。

### 5. 与相关调度对比

| 调度 | 表达式 | 平滑性 | LLM 常用 |
|---|---|---|---|
| 常数 | $\eta_t = \eta$ | 无 | 罕见 |
| Step Decay | 每 $K$ 步乘 $\gamma$ | 阶梯 | CV 训练 |
| 线性衰减 | $\eta_\text{max}(1 - t/T)$ | 端点不平滑 | RoBERTa |
| Inverse Sqrt | $\eta_\text{max} / \sqrt{t}$ | 端点不平滑 | 原版 Transformer |
| Cosine + Warmup | 见上 | 两端平滑 | GPT 系列、LLaMA |

### 6. 实现要点

(1) `warmup_steps = 0` 是合法输入，需用 `max(1, warmup_steps)` 防止除零；类似地 `total_steps - warmup_steps` 也需保护。

(2) PyTorch 中通常用 `torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=fn)`，`fn` 返回相对于初始 lr 的倍率，而非绝对值。

(3) 余弦衰减最好以「优化器步数」为单位推进，而非样本数或 epoch；混淆单位会让衰减曲线被错误压缩或拉伸。

(4) 与 gradient accumulation 联用时，`scheduler.step()` 应在每次 `optimizer.step()` 之后调用一次，而不是每个微批次。

### 7. 主要扩展方向

- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983)：原始余弦 + warm restart，每若干步把 lr 重置回峰值，提供多次「重新探索」机会。
- [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186)：三角形 / triangle2 循环学习率，超参更少。
- [Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates](https://arxiv.org/abs/1708.07120)：One-Cycle 调度，配合超大 lr 实现快速收敛。
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：AdamW 中 lr 与 weight decay 的解耦，配合余弦调度效果更稳定。

Cosine + Warmup 已成为 LLM 训练的标配，几乎所有开源 LLM 项目（LLaMA、GPT-NeoX、OPT）的预训练脚本都使用该调度。


---

## 81. 2D Convolution

- 难度：MEDIUM
- 分类：基础层
- 链接：https://llmforge.cn/problems/conv2d

### 题目描述

从零实现二维卷积。

卷积将卷积核在二维输入上滑动，在每个位置计算加权和，是 CNN 的基本操作。

**签名:** `my_conv2d(x, weight, bias=None, stride=1, padding=0) -> Tensor`

**参数:**
- `x` — 输入张量 (B, C_in, H, W)
- `weight` — 卷积核张量 (C_out, C_in, kH, kW)
- `bias` — 可选偏置 (C_out,)
- `stride`, `padding` — 整数步幅和零填充

**返回:** 卷积输出张量

**约束:**
- 必须与 `F.conv2d` 数值一致
- 支持 stride 和 padding 参数

**示例:**

```python
import torch
x = torch.randn(1, 3, 8, 8)
w = torch.randn(16, 3, 3, 3)
out = my_conv2d(x, w)
# result shape: torch.Size([1, 16, 6, 6])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量，形状 (B, C_in, H, W)
weight | torch.Tensor | 卷积核，形状 (C_out, C_in, kH, kW)
bias | torch.Tensor | bias，形状 (C_out,)，可为 None
```

```output-schema
out | torch.Tensor | 卷积输出，形状 (B, C_out, H_out, W_out)
```

### 知识解析

## 2D Convolution：二维卷积

### 1. 提出背景

卷积神经网络在 [Backpropagation Applied to Handwritten Zip Code Recognition](https://www.cs.toronto.edu/~hinton/absps/lecun-89e.pdf) 中首次以端到端梯度训练的形式提出，[Gradient-Based Learning Applied to Document Recognition](https://ieeexplore.ieee.org/document/726791) 中以 LeNet 系统化。其核心算子二维卷积具有三项关键属性：

- **局部连接**：每个输出元素只依赖输入的一个 $k \times k$ 邻域，参数量与输入分辨率解耦；
- **权值共享**：同一卷积核在所有空间位置复用，参数量为 $O(k^2 C_\text{in} C_\text{out})$；
- **平移等变**：输入平移导致输出同样平移，契合图像中物体位置不固定的特性。

### 2. 数学定义

输入 $X \in \mathbb{R}^{B \times C_\text{in} \times H \times W}$，卷积核 $W \in \mathbb{R}^{C_\text{out} \times C_\text{in} \times k_H \times k_W}$，可选偏置 $b \in \mathbb{R}^{C_\text{out}}$。输出：

$$Y[b', c_o, h, w] = b_{c_o} + \sum_{c_i=0}^{C_\text{in}-1} \sum_{i=0}^{k_H-1} \sum_{j=0}^{k_W-1} W[c_o, c_i, i, j] \cdot X[b', c_i, h \cdot s + i - p, w \cdot s + j - p]$$

这一定义在数学上是「互相关」（cross-correlation）：深度学习中并不翻转卷积核，与信号处理中的卷积存在符号差异，但因核权重通过学习获得，方向并不影响表达能力。

### 3. 输出尺寸

带 padding $p$、stride $s$ 时：

$$H_\text{out} = \left\lfloor \frac{H + 2p - k_H}{s} \right\rfloor + 1,\qquad W_\text{out} = \left\lfloor \frac{W + 2p - k_W}{s} \right\rfloor + 1$$

常见配置：

- $k = 3, p = 1, s = 1$：分辨率保持；
- $k = 3, p = 1, s = 2$：分辨率减半；
- $k = 1, p = 0, s = 1$：逐点投影。

### 4. 参数量与计算量

参数量：

$$P = C_\text{out} \cdot C_\text{in} \cdot k_H \cdot k_W + C_\text{out}$$

FLOPs（每输出元素 $C_\text{in} k_H k_W$ 次乘加，含累加约两次浮点运算）：

$$F = 2 \cdot B \cdot C_\text{out} \cdot H_\text{out} \cdot W_\text{out} \cdot C_\text{in} \cdot k_H \cdot k_W$$

以 $C_\text{in} = C_\text{out} = 64$、$H = W = 224$、$k = 3$、$p = 1$ 为例，单层 FLOPs 为 $2 \times 64 \times 224^2 \times 64 \times 9 \approx 3.7 \times 10^9$，参数量 $3.69 \times 10^4$。

### 5. im2col 实现

显式实现要求不调用 `F.conv2d`，标准做法是 **im2col**：

步骤一：用 `torch.nn.functional.unfold` 或 `tensor.unfold` 将每个空间窗口展开为列向量，构造矩阵 $\tilde X \in \mathbb{R}^{(C_\text{in} k_H k_W) \times (B H_\text{out} W_\text{out})}$。

步骤二：把卷积核重排为 $\tilde W \in \mathbb{R}^{C_\text{out} \times (C_\text{in} k_H k_W)}$。

步骤三：进行矩阵乘法：

$$\tilde Y = \tilde W \tilde X \in \mathbb{R}^{C_\text{out} \times (B H_\text{out} W_\text{out})}$$

步骤四：把 $\tilde Y$ reshape 回 $(B, C_\text{out}, H_\text{out}, W_\text{out})$。

im2col 把卷积转化为 GEMM，可直接调用 cuBLAS、cuDNN 或 oneDNN，性能接近硬件峰值。代价是 $\tilde X$ 比原张量大 $k^2$ 倍，显存开销显著。

### 6. Padding 的实现

显式 padding 时先用 `F.pad(x, (p, p, p, p))` 在最后两维填充 0，再走 unfold；或在 unfold 时把 padding 设为 $p$，等价。若需镜像或反射 padding，需先用 `F.pad(x, mode='reflect')`，再走无 padding 的卷积。

### 7. 与其他卷积算子的对比

| 算子 | 参数量 | 通道混合 | 空间感受野 |
|---|---|---|---|
| 标准 Conv2d | $C_\text{in} C_\text{out} k^2$ | 全部 | $k \times k$ |
| Depthwise Conv | $C_\text{in} k^2$ | 无 | $k \times k$ |
| Pointwise Conv | $C_\text{in} C_\text{out}$ | 全部 | $1 \times 1$ |
| Dilated Conv | $C_\text{in} C_\text{out} k^2$ | 全部 | $(d(k-1)+1)^2$ |
| Transposed Conv | $C_\text{in} C_\text{out} k^2$ | 全部 | 反向上采样 |

### 8. 实现要点

(1) `tensor.unfold(dim, size, step)` 与 `F.unfold(x, kernel_size, padding, stride)` 接口不同：前者按维度展开，后者一次展开 H 与 W；两者均可使用，选择取决于代码风格。

(2) 输出 reshape 时需按 $(C_\text{out}, B, H_\text{out}, W_\text{out})$ 的中间布局再 permute，避免行列错位。

(3) 偏置项在 reshape 后通过 `out + bias.view(1, -1, 1, 1)` 广播加入，不能在 GEMM 内部合并（除非使用 cuDNN 的 bias 融合接口）。

(4) 与 `F.conv2d` 数值一致性要求 fp32 累加，im2col 与 GEMM 默认即为 fp32（除非启用 TF32 或 BF16）。

(5) 大 kernel（如 $k = 7$）下 im2col 显存膨胀严重，可改用 Winograd 算法或 FFT 卷积，但实现复杂度显著上升。

### 9. 主要扩展方向

- [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)：VGG 用堆叠的 $3 \times 3$ 卷积构造深层网络。
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)：残差连接使 50 层以上 CNN 可稳定训练。
- [Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308)：Winograd 算法把 $3 \times 3$ 卷积的乘法数压缩到 $\sim 2.25$ 倍输出元素。
- [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)：以现代设计原则重构卷积网络，性能逼近同规模 ViT。

---

## 82. Contrastive Loss (InfoNCE)

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/contrastive-loss

### 题目描述

实现 InfoNCE / NT-Xent 对比损失，即 CLIP 和 SimCLR 中使用的训练目标。

给定一批查询-键对，每个查询 `q[i]` 应被拉近其匹配键 `k[i]`，并远离所有其他键。

**签名:** `contrastive_loss(q, k, temperature=0.07) -> Tensor`

**参数:**
- `q` — 查询嵌入，形状 (N, D)，假设已 L2 归一化
- `k` — 键嵌入，形状 (N, D)，假设已 L2 归一化；`k[i]` 是 `q[i]` 的正样本
- `temperature` — softmax 温度 τ

**返回:** 标量均值损失

**公式:**
```
L = 对 i 求均值：-log( exp(q_i·k_i / τ) / Σ_j exp(q_i·k_j / τ) )
```
等价于目标为 `[0, 1, 2, ..., N-1]` 的交叉熵。

**约束:**
- 不得使用 `F.*` 或 `nn.*` 计算交叉熵或 softmax
- 手动实现 log-sum-exp

**示例:**

```python
import torch
N, D = 8, 64
q = torch.randn(N, D)
q = q / q.norm(dim=-1, keepdim=True)
k = torch.randn(N, D)
k = k / k.norm(dim=-1, keepdim=True)
loss = contrastive_loss(q, k)
```

**测试样例格式：**

```input-schema
q | torch.Tensor | 查询 embedding，形状 (B, D)
k | torch.Tensor | 键 embedding，形状 (B, D)
temperature | float | 温度系数
```

```output-schema
loss | torch.Tensor | 标量 InfoNCE 对比损失
```

### 知识解析

## 对比损失（InfoNCE）

### 1. 提出背景

监督学习的训练信号来自人工标注的类别标签，但互联网规模数据中绝大多数样本不具备显式标签。考虑一个无标签的图像-文本配对数据集，规模为 $N = 4 \times 10^8$（CLIP 训练集量级），如何在没有类别标签的条件下学到有用的特征？

经典做法是为每个样本生成自监督代理任务，例如旋转预测、补全任务等，但这些任务的语义信号有限。对比学习则换一种思路：把同一对象的两个视图视作正样本对 $(q, k^+)$，把同批次中其他对象视作负样本 $\{k_i\}_{i \ne +}$，模型只需学会"区分谁是配对的、谁是不配对的"，便能在表示空间中聚类语义相近的样本。

这一任务可形式化为一个 $(K+1)$-分类的 softmax 似然估计，从而把无监督表示学习问题转化为标准的判别式训练。

### 2. 核心思想

InfoNCE 由 [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) 提出，其核心思想是最大化正样本对 $(q, k^+)$ 与负样本对 $(q, k_i)$ 之间互信息的一个变分下界：

$$I(q; k^+) \ge \log K - \mathcal{L}_\text{NCE}$$

其中 $K$ 为负样本数。最小化 $\mathcal{L}_\text{NCE}$ 等价于最大化互信息下界，且当模型 $f(q,k) = \exp(\text{sim}(q,k)/\tau)$ 形式表达时，该损失即为对正样本所在位置的标准交叉熵。

相同思想在视觉对比学习 SimCLR、跨模态对齐 CLIP 中以 NT-Xent（Normalized Temperature-scaled Cross Entropy）的形式重新出现，公式结构完全一致。

### 3. 数学定义

给定一批 $N$ 个 query 嵌入 $Q = [q_1, \dots, q_N] \in \mathbb{R}^{N \times D}$ 与对应 $N$ 个 key 嵌入 $K = [k_1, \dots, k_N] \in \mathbb{R}^{N \times D}$，均已 L2 归一化（$\|q_i\|_2 = \|k_i\|_2 = 1$）。相似度矩阵为：

$$S = \frac{1}{\tau}\, Q K^\top \in \mathbb{R}^{N \times N},\qquad S_{ij} = \frac{q_i^\top k_j}{\tau}$$

第 $i$ 行的目标位置是 $i$（即 $k_i$ 为 $q_i$ 的正样本），损失为：

$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} \Big(-S_{ii} + \log \sum_{j=1}^{N} \exp(S_{ij})\Big)$$

该表达式即对相似度行向量 $S_i$ 做 softmax 后取目标位置的负对数似然。复杂度为 $O(N^2 D + N^2)$，主项来自相似度矩阵的 $N \times N \times D$ 三重循环。

### 4. 关键设计

**(1) 温度系数 $\tau$。** 温度通过缩放 logits 控制分布的锐度：

$$\text{softmax}(S/\tau)_j = \frac{\exp(S_j/\tau)}{\sum_k \exp(S_k/\tau)}$$

$\tau \to 0$ 时分布趋于 one-hot，损失只关注最难的负样本（hard-negative mining 的连续近似）；$\tau \to \infty$ 时分布趋于均匀，所有负样本等权重。CLIP、MoCo 取 $\tau = 0.07$，SimCLR 取 $\tau = 0.1$。

**(2) L2 归一化。** 在计算相似度前对嵌入做单位化，相当于把表示约束到单位超球面上：

$$\text{sim}(q, k) = \frac{q^\top k}{\|q\|\, \|k\|}$$

这一约束让 logits 的尺度只由 $\tau$ 决定，避免梯度被 $\|q\|$ 的爆炸或衰减污染，同时使训练动力学对初始化更鲁棒。

**(3) 大 batch 提供丰富负样本。** InfoNCE 的下界紧致度依赖 $\log K$ 项，$K$ 越大下界越紧。CLIP 训练 $N = 32768$，SimCLR 使用 $N = 4096$；MoCo 通过 momentum encoder 维护一个 $K = 65536$ 的负样本队列，绕过 batch size 的硬约束。

**(4) 数值稳定的 log-sum-exp。** 直接实现 $\log \sum_j \exp(S_{ij})$ 在 $S_{ij}$ 数值较大时会溢出，需先减去行最大值：

$$\log \sum_j \exp(S_{ij}) = m_i + \log \sum_j \exp(S_{ij} - m_i),\quad m_i = \max_j S_{ij}$$

这一变换不改变结果但避免了 $\exp$ 溢出 fp32 上界（约 $3.4 \times 10^{38}$）。

### 5. 复杂度与显存

以 $N = 4096$、$D = 512$ 为例：相似度矩阵 $S \in \mathbb{R}^{4096 \times 4096}$，元素数 $1.68 \times 10^7$，按 fp32 存储占 $67\,\text{MB}$。前向矩阵乘法的 FLOPs 为 $2 N^2 D = 1.7 \times 10^{10}$。

反向时需保留 softmax 的输出用于梯度计算，显存占用约为前向的 2 倍。当 $N$ 进一步增大至 $32768$ 时，相似度矩阵显存升至约 $4.3\,\text{GB}$，需分块计算或使用 gradient checkpointing。

### 6. 实现要点

(1) 输入 $q, k$ 必须先做 L2 归一化，否则 logits 尺度依赖于嵌入模长，温度系数不再具有清晰意义。

(2) 手动实现 log-sum-exp 时务必先 `max(dim=-1, keepdim=True)` 取行最大并 detach（如有需要），再计算 `(x - m).exp().sum().log() + m`。

(3) 目标索引为 `torch.arange(N)`，对应"第 $i$ 行的正样本位置为 $i$"。多正样本场景需改写为多标签交叉熵。

(4) 双向对称：CLIP 实际损失为 $(\mathcal{L}_{q \to k} + \mathcal{L}_{k \to q}) / 2$，即图像检索文本与文本检索图像两个方向各算一次。

(5) 分布式训练中需要 all-gather 跨卡的 key 矩阵以扩大负样本池，gather 后应保留本卡 query 的梯度路径，对其他卡的 key 使用 detach 防止显存翻倍。

### 7. 与其他对比损失对比

| 损失 | 正样本数 | 负样本来源 | 温度 |
|---|---|---|---|
| InfoNCE | 1 | 同 batch 内其他样本 | 有 |
| NT-Xent (SimCLR) | 1 | 同 batch 内全部其他视图 | 有 |
| Triplet Loss | 1 | 1 个挖掘负样本 | 无 |
| Supervised Contrastive | 多个 | 同类外样本 | 有 |

### 8. 主要扩展方向

- [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709)：SimCLR 在视觉域系统化对比学习配方，强调强数据增强与投影头。
- [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722)：MoCo 通过动量编码器与队列负样本池，解耦 batch size 与负样本数量。
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)：CLIP 把对比学习扩展到图文跨模态对齐，在 $4 \times 10^8$ 配对样本上训练。
- [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362)：将类别标签纳入对比学习框架，允许同类多正样本。


---

## 83. CLIP 对比学习损失

- 难度：MEDIUM
- 分类：对齐与多模态
- 链接：https://llmforge.cn/problems/clip-loss

### 题目描述

实现 CLIP 对比学习损失函数。

CLIP（Contrastive Language–Image Pretraining）通过对比学习将图像和文本嵌入到同一向量空间。对于一个 batch 的 N 个图文对，CLIP 损失要求匹配的图文对相似度最高。

**签名:** `clip_loss(image_embeds, text_embeds, temperature=0.07) -> Tensor`

**参数:**
- `image_embeds` — 图像嵌入 (N, D)，已 L2 归一化
- `text_embeds` — 文本嵌入 (N, D)，已 L2 归一化
- `temperature` — 温度参数

**返回:** 标量损失值

**约束:**
- 计算图文相似度矩阵 `logits = image @ text.T / temperature`
- 损失 = 图→文交叉熵 + 文→图交叉熵的均值
- 标签为对角线（第 i 个图像匹配第 i 个文本）

**示例:**

```python
import torch

N, D = 4, 64
image_embeds = torch.randn(N, D)
image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
text_embeds = torch.randn(N, D)
text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

loss = clip_loss(image_embeds, text_embeds, temperature=0.07)
# loss 为正标量
```

**测试样例格式：**

```input-schema
image_embeds | torch.Tensor | 图像 embedding，形状 (B, D)
text_embeds | torch.Tensor | 文本 embedding，形状 (B, D)
temperature | float | 温度系数
```

```output-schema
loss | torch.Tensor | 标量 CLIP 双向对比损失；(CE(logits) + CE(logits^T)) / 2
```

### 知识解析

## CLIP 对比学习损失

### 1. 提出背景

视觉模型的传统训练范式依赖人工标注的分类数据（ImageNet 等），存在两个限制：标签空间封闭，无法覆盖开放概念；标注成本高，难以扩展到 web-scale 数据。NLP 领域以「下一 token 预测」自监督训练 GPT，已展现出强大的零样本能力。能否对视觉模态做类似的可扩展自监督训练？

[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) 提出 CLIP：用从互联网爬取的 4 亿对「图像 + 文本描述」做对比学习，让图像嵌入与对应文本嵌入在共享空间内距离近、与不匹配的文本距离远。训练完成后，CLIP 可以通过「类别名称 → 文本嵌入」直接做零样本图像分类，在 ImageNet 上达到 76.2% top-1 准确率，与全监督训练的 ResNet-50 相当。

### 2. 核心思想

设 batch 内有 $N$ 对图文 $\{(I_i, T_i)\}_{i=1}^N$。图像编码器 $f_v$ 与文本编码器 $f_t$ 各自将输入映射为 $D$ 维嵌入并 L2 归一化：

$$\hat{\mathbf{v}}_i = f_v(I_i)/\|f_v(I_i)\|,\quad \hat{\mathbf{t}}_i = f_t(T_i)/\|f_t(T_i)\|$$

相似度矩阵 $S \in \mathbb{R}^{N \times N}$、$S_{ij} = \hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j / \tau$。CLIP 把对比学习视为一个 $N$ 路分类问题：每个图像应在「$N$ 个文本」中分到自己的配对（对角线），每个文本应在「$N$ 个图像」中分到自己的配对。

### 3. 数学定义

定义 image→text 与 text→image 两个方向的交叉熵：

$$\mathcal{L}_{i2t} = -\frac{1}{N}\sum_{i=1}^N \log\frac{\exp(S_{ii})}{\sum_{j=1}^N \exp(S_{ij})}$$

$$\mathcal{L}_{t2i} = -\frac{1}{N}\sum_{i=1}^N \log\frac{\exp(S_{ii})}{\sum_{j=1}^N \exp(S_{ji})}$$

CLIP 损失是两个方向的均值：

$$\mathcal{L}_\text{CLIP} = \frac{1}{2}(\mathcal{L}_{i2t} + \mathcal{L}_{t2i})$$

参考实现使用 `F.cross_entropy(logits, labels)`，其中 `labels = arange(N)`，等价于上述对角线分类。

### 4. 关键设计

**(1) 双向对称损失。** 单向损失（仅 image→text）会让训练偏向于「为每张图找到匹配文本」，对「为每段文本找到匹配图」表现不足。双向对称设计保证两种检索方向同等优化。

**(2) 温度参数 $\tau$。** CLIP 把 $1/\tau$ 作为可学习参数，初始化为 $1/0.07 \approx 14.3$，并限制 $\tau \in [0.01, 0.07]$（通过 clipping）。$\tau$ 越小，softmax 越尖锐，对负样本的区分越严格；$\tau$ 太小会导致梯度爆炸。可学习温度让模型自适应数据规模。

**(3) L2 归一化嵌入。** 归一化后内积等价于余弦相似度，$S_{ij} \in [-1/\tau, 1/\tau]$。不归一化时 $\|\mathbf{v}\|$ 与 $\|\mathbf{t}\|$ 的模长会主导内积，导致同模态范数差异污染相似度排序。

**(4) 大 batch。** 对比学习的负样本数量 $\propto N$。CLIP 训练使用 $N = 32768$，需要数百张 GPU 同步。后续 SigLIP 等工作证明 sigmoid 形式损失可放宽对大 batch 的依赖。

### 5. 复杂度

$$\text{FLOPs}_\text{loss} = N^2 D\quad\text{(similarity matrix)} + N \cdot N\quad\text{(cross-entropy)}$$

$N = 32768$、$D = 512$ 时单 batch 损失计算约 $5.5 \times 10^{11}$ FLOPs；相比 ViT-L/14 一次前向 $\sim 10^{12}$ FLOPs，对比损失部分占整体训练成本约 10–20%。显存方面，$N \times N$ 相似度矩阵需要 $4 N^2$ 字节（fp32），$N = 32768$ 时约 4 GB，需要分片或半精度。

### 6. 推理使用方式

CLIP 训练完成后可用于：

- **零样本分类**：将类别名称构造为 "a photo of a {class}" 文本，编码后与图像嵌入做内积，取 argmax；
- **图文检索**：图像库离线编码为 $\hat{\mathbf{v}}$ 集合，查询时仅编码文本即可；
- **图像/文本相似度评估**：直接计算 $\hat{\mathbf{v}}^\top \hat{\mathbf{t}}$ 作为相关性分数，是 CLIP Score 指标的来源；
- **作为下游模型的视觉编码器**：DALL-E 2、Stable Diffusion、LLaVA 等均使用 CLIP image encoder 作为视觉前端。

### 7. 与其他对比学习方法的对比

| 方法 | 模态 | 负样本来源 | 损失形式 |
|---|---|---|---|
| SimCLR | 单模态（图像） | 同 batch 不同增强 | NT-Xent |
| MoCo | 单模态（图像） | 队列缓存 | NT-Xent |
| CLIP | 双模态（图文） | 同 batch 错配 | 双向 InfoNCE |
| ALIGN | 双模态（图文） | 同 batch 错配 | 双向 InfoNCE |
| SigLIP | 双模态（图文） | 同 batch 错配 | sigmoid + BCE |

### 8. 实现要点

(1) `image @ text.T` 仅当两者都已 L2 归一化时等价于余弦相似度。参考实现假设输入已归一化，工程实现中常在编码器输出端 `F.normalize(..., dim=-1)`。

(2) 温度参数应作为模型的 `nn.Parameter` 而非常量，并在每步训练后 clamp 到合理范围。常见错误是把 $\tau$ 写成 `torch.tensor(0.07)` 而忘记 require_grad。

(3) `labels = arange(N)` 假设第 $i$ 个图像匹配第 $i$ 个文本。若 batch 内存在重复 caption（同一图像出现两次），简单的 InfoNCE 会错误地把同标签视为负样本；可改用 supervised contrastive loss 或显式 group label。

(4) 训练时若使用混合精度，相似度矩阵建议在 fp32 下计算 softmax，避免极端温度下的数值溢出。

(5) 多 GPU 训练时常用 all-gather 把所有 device 的嵌入合并扩大有效 batch。需注意梯度只在本卡 contributions 部分传，否则 backward 会 OOM；torchrun 默认实现里使用 `dist.all_gather` 配合 detach 处理。

### 9. 主要扩展方向

- [ALIGN: Scaling Up Visual and Vision-Language Representation Learning](https://arxiv.org/abs/2102.05918)：将 CLIP 思想扩展到更大噪声数据集（10 亿对），证明数据规模 > 数据质量。
- [SigLIP: Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)：用 sigmoid + BCE 替代 softmax，允许小 batch 训练。
- [LiT: Locked-image Tuning](https://arxiv.org/abs/2111.07991)：冻结图像编码器仅训练文本端，节省训练成本同时保留视觉表征质量。
- [OpenCLIP](https://arxiv.org/abs/2212.07143)：开源复现 CLIP，研究 scaling laws 和不同数据集对零样本性能的影响。
- [EVA-CLIP](https://arxiv.org/abs/2303.15389)：用 MIM 预训练初始化图像编码器，再做 CLIP 对比学习，进一步提升零样本表现。

CLIP 改变了视觉模型的训练范式，是 2021 年以后多模态预训练事实上的起点；后续 ViT、Q-Former、视觉 LLM 等架构选型都把「CLIP-style 对齐」作为重要前置环节。


---

## 84. 因果注意力掩码

- 难度：EASY
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/causal-mask

### 题目描述

生成因果注意力掩码。

因果掩码确保每个位置只能关注当前及之前的位置，是自回归模型的核心组件。

**签名:** `make_causal_mask(seq_len) -> Tensor`

**参数:**
- `seq_len` — 序列长度

**返回:** (seq_len, seq_len) 布尔掩码，`True` 表示需要被遮蔽的位置

**约束:**
- 上三角（不含对角线）为 True，其余为 False
- `mask[i][j] = True` 当 `j > i`

**示例:**

```python
mask = make_causal_mask(4)
# tensor([[False,  True,  True,  True],
#         [False, False,  True,  True],
#         [False, False, False,  True],
#         [False, False, False, False]])
```

**测试样例格式：**

```input-schema
seq_len | int | 序列长度
```

```output-schema
mask | torch.Tensor[bool] | 上三角因果 mask，形状 (seq_len, seq_len)；True 表示需要屏蔽
```

### 知识解析

## 因果注意力掩码

### 1. 提出背景

自回归语言模型的训练目标是给定前 $i$ 个 token 预测第 $i+1$ 个 token，即最大化条件似然：

$$\mathcal{L} = -\sum_{i=1}^{S} \log P(x_i \mid x_{<i})$$

若直接对完整序列做全注意力，位置 $i$ 的隐状态会"看见" $x_{i+1}, \dots, x_S$，等价于把答案泄露给输入，模型在训练集上将获得近乎完美的损失但完全无法用于推理。因果掩码（causal mask）的作用就是在并行计算注意力的同时，**保持每个位置只看到自己及更早位置的信息**，让训练阶段一次前向就能完成 $S$ 个位置的 next-token prediction，且与推理阶段的逐 token 解码严格等价。

该机制由 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 在 decoder 部分给出，并成为 GPT、LLaMA 等纯 decoder 模型的核心组件。

### 2. 数学定义

记 $M \in \{0, 1\}^{S \times S}$ 为掩码张量，$M_{ij} = 1$ 表示位置 $i$ 的 query 不可关注位置 $j$ 的 key：

$$M_{ij} = \begin{cases} 1 & j > i \\ 0 & j \le i \end{cases}$$

在数值实现中，把布尔 $M$ 转成 $-\infty$（或一个绝对值足够大的负数）加到 logits 上：

$$\tilde S_{ij} = \frac{(QK^\top)_{ij}}{\sqrt{d_k}} - \infty \cdot M_{ij}$$

经过 softmax 后，被掩位置的注意力权重恰好为 $\exp(-\infty)/Z = 0$，等价于把对应 value 从加权求和中剔除。

形式上 $M$ 是一个**严格上三角**矩阵，PyTorch 中可用 `torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)` 一行构造：`diagonal=1` 让主对角线保留为 False（位置可以关注自身），仅 $j - i \ge 1$ 的元素为 True。

### 3. 与其他掩码的关系

| 掩码类型 | 形状 | 含义 | 典型模型 |
|---|---|---|---|
| 因果掩码 | 严格上三角 True | 只允许关注历史 | GPT、LLaMA |
| Padding 掩码 | 沿 key 轴零列 | 屏蔽 padding token | BERT、T5 |
| 滑动窗口掩码 | 双带状 True | 仅关注 $|i-j| \le w$ | Mistral |
| Prefix 掩码 | 上三角中保留 prefix 块为 False | 前缀双向、后缀因果 | UniLM、GLM |
| 块对角掩码 | 块对角 False | 限制在文档内部 | 多文档拼接训练 |

因果掩码与 padding 掩码可同时存在：先取并集再转 $-\infty$，避免在 padding 上分配概率。

### 4. 实现要点

(1) **布尔语义**：约定 True 代表"屏蔽"，便于直接 `scores.masked_fill_(mask, float('-inf'))`；不同框架的语义可能相反（HuggingFace 的 `attention_mask` 为 1 代表保留），混用时务必转换。

(2) **dtype 选择**：mask 用 `torch.bool` 比 `torch.float` 占显存少一个数量级，对 $S = 32768$ 时 $S^2$ 个元素差异显著：$32768^2 \times 4\,\text{B} \approx 4.29\,\text{GB}$ 的 float32 版本与 $\approx 0.13\,\text{GB}$ 的 bool 版本相差 32 倍。

(3) **device 一致性**：mask 必须与 `scores` 同设备。常用做法是在 `forward` 中按需 `mask.to(scores.device)`，或在 `__init__` 中以 `register_buffer` 注册可随模型迁移设备的常量。

(4) **缓存 vs 重建**：训练阶段序列长度通常固定，可一次性预生成大小为 $S_\text{max} \times S_\text{max}$ 的 mask 复用；推理阶段如使用 KV cache，每一步只需一个 $1 \times S_\text{ctx}$ 的"全部可见"行，无需再做上三角。

(5) **半精度的 $-\infty$ 替换**：bfloat16 / float16 下 `-inf` 在某些算子中会产生 NaN，工程上常用 $-10^{4}$ 或 $-65504$ 作为替代，需保证经过 softmax 后仍能压到 0。

### 5. 与其他自回归实现的等价性

逐 token 解码下，第 $t$ 步只看到 $x_{1:t}$，对应的注意力是一个 $1 \times t$ 的行向量；训练时一次前向得到 $S \times S$ 的注意力矩阵，其中第 $t$ 行恰好等于推理第 $t$ 步的结果——这正是因果掩码保证的"训练与推理等价性"。任何破坏该等价性的实现（如在错误位置混入未来信息）都会在采样时表现为生成质量崩塌。

### 6. 主要扩展方向

- [PrefixLM: Unified Language Model Pre-training](https://arxiv.org/abs/1905.03197)：前缀部分用双向注意力、后缀部分用因果掩码，统一处理理解与生成任务。
- [LongNet: Scaling Transformers to 1,000,000,000 Tokens](https://arxiv.org/abs/2307.02486)：dilated 因果掩码，让注意力跨距随距离指数增长。
- [Block-Recurrent Transformers](https://arxiv.org/abs/2203.07852)：在块级因果掩码外增加块间循环连接。
- [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)：保留 attention sink，配合滑动因果窗口实现无限长流式生成。

因果掩码看似只是几行代码，却是 decoder-only 架构能在并行训练与串行推理之间保持数值一致的关键约束。


---

## 85. Causal Self-Attention

- 难度：MEDIUM
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/causal-attention

### 题目描述

实现因果（掩码）自注意力。

与标准注意力类似，但阻止每个位置关注未来位置，这对 GPT 等自回归模型至关重要。

**签名:** `causal_attention(Q, K, V) -> Tensor`

**参数:**
- `Q` — 查询张量 (B, S, D)
- `K` — 键张量 (B, S, D)
- `V` — 值张量 (B, S, D)

**返回:** 因果掩码注意力输出 (B, S, D)

**约束:**
- 在 softmax 之前用 `-inf` 掩盖未来位置
- 位置 0 只能看到自身

**示例:**

```python
import torch
out = causal_attention(torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))
# result shape: torch.Size([2, 6, 16])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | 因果注意力输出，形状 (B, S, D)；i<j 位置的权重为 0
```

### 知识解析

## Causal Self-Attention：因果自注意力

### 1. 提出背景

decoder-only 大语言模型（GPT、LLaMA、Qwen 等）的核心算子就是因果自注意力。它在缩放点积注意力的基础上叠加因果掩码，让训练阶段可以一次前向并行处理整段序列的 next-token loss，而每个位置仍然只用到自己及更早 token 的信息，保持与推理时逐 token 生成的严格等价。

形式化地，因果自注意力将 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 中的注意力公式与下三角约束结合：

$$\text{CausalAttn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

其中 $M_{ij} = 0$ 当 $i \ge j$，$M_{ij} = -\infty$ 当 $i < j$。

### 2. 数学定义

给定输入 $X \in \mathbb{R}^{B \times S \times d}$，因果自注意力以同一序列同时充当 query、key、value 的来源：

$$Q = X W^Q,\quad K = X W^K,\quad V = X W^V$$

随后：

1. 计算原始 logits $S_{ij} = Q_i \cdot K_j / \sqrt{d_k}$；
2. 屏蔽未来位置：$S_{ij} \leftarrow -\infty$ 若 $j > i$；
3. softmax 后得 $A \in \mathbb{R}^{B \times S \times S}$，这是一个下三角随机矩阵，每行和为 1；
4. 输出 $O = A V$。

由于 $A$ 严格下三角，第 $i$ 行的非零元只分布在前 $i+1$ 列，这构成了"位置 $i$ 只能看到 $\le i$"的数学保证。

### 3. 关键设计

**(1) softmax 之前加掩码而非之后乘 0。**

如果在 softmax 之后对未来位置的权重清零，得到的不再是合法的概率分布，且会扭曲剩余位置的相对比例。在 softmax 之前置 $-\infty$ 等价于把未来位置从配分函数 $Z$ 中完全剔除，剩余位置的概率自动重新归一化。

**(2) 数值稳定的 $-\infty$ 替换。**

bfloat16 下 $\exp(-\infty)$ 在某些 fused kernel 中会产生 NaN。工程上常用 $-10^4$ 作为替代——只要它经过 softmax 后能压到机器精度下的 0 即可。Flash Attention 在 kernel 内部统一处理这一点，用户层无需手动替换。

**(3) 与 RoPE / ALiBi 等位置编码组合。**

因果掩码只控制"能看到谁"，位置信息仍需通过 RoPE、ALiBi 或绝对 PE 注入。例如 RoPE 旋转 $Q, K$ 后再做掩码点积，掩码不影响旋转矩阵的性质。

**(4) 推理时的 KV cache。**

第 $t$ 步解码时，新 token 的 query 长度为 1，key/value 长度为 $t$，且天然只看历史，**无需再施加上三角掩码**——KV cache 本身就只存历史。这种"训练用掩码、推理无掩码"的不对称是 decoder-only 推理高效的根源之一。

### 4. 复杂度

训练阶段：

$$\text{时间} = O(S^2 d),\quad \text{显存} = O(S^2 + S d)$$

推理阶段（单步解码、KV cache 长度 $t$）：

$$\text{时间} = O(t d),\quad \text{显存} = O(t d)$$

每生成一个 token 增加一份 $K_t, V_t$，序列长度增长时延迟线性上升。Flash Attention 在训练侧把显存压到 $O(S)$；Paged Attention、MLA、GQA 则进一步压低推理侧的 KV cache 体积。

### 5. 实现要点

(1) 严格上三角 mask：`torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)`，注意 `diagonal=1` 保证对角线本身（即位置 $i$ 能看到自己）不被屏蔽。

(2) `masked_fill` 与 `+ M` 等价但前者更节省一次乘法；半精度下 `masked_fill_(mask, float('-inf'))` 在 PyTorch 中已做特殊处理，比手动加常数稳定。

(3) mask 与 padding mask 同时存在时，应取按位或：`combined = causal | pad[:, None, :]`，再 `masked_fill`。

(4) 训练阶段一次性预生成 `[1, 1, S_max, S_max]` 的 mask 作为 buffer；不同 batch 用切片 `mask[..., :S, :S]` 复用，避免重复分配。

(5) 与 Flash Attention 集成：`torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)` 内部由 cuDNN/CUTLASS 直接生成下三角，无需显式 mask 张量。

### 6. 与相关方法对比

| 注意力类型 | 可见范围 | 训练/推理等价 | 典型模型 |
|---|---|---|---|
| 全注意力 | 整条序列 | 否 | BERT |
| 因果自注意力 | 前缀（含自身） | 是 | GPT、LLaMA |
| Prefix Causal | 前缀双向 + 后缀因果 | 是（前缀） | UniLM |
| 滑动窗口因果 | $\max(0, i-w)$ 到 $i$ | 是 | Mistral |
| 块对角因果 | 同文档内部 | 是 | Llama 多文档训练 |

### 7. 主要扩展方向

- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)：原生支持因果掩码的高效内核，避免计算被屏蔽的右上块。
- [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)：保留若干 sink token，配合因果滑窗实现无限长上下文。
- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)：滑动窗口因果注意力 + 全局 token。
- [TransformerXL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860)：段级循环 + 相对位置编码下的因果注意力。

因果自注意力本质上是"全注意力 + 下三角约束"的极简组合，但它支撑了整个 decoder-only 大模型范式的可并行训练与可流式推理。


---

## 86. Byte-Pair Encoding (BPE)

- 难度：HARD
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/bpe

### 题目描述

实现字节对编码（BPE）分词。

BPE 通过迭代合并最频繁的相邻符号对来构建子词词表，广泛用于现代语言模型。

**签名:** `SimpleBPE()`（类）

**方法:**
- `train(corpus: list[str], num_merges: int)` — 从词列表中学习合并规则
- `encode(text: str) -> list[str]` — 将文本分词为子词 token

**约束:**
- 使用 `</w>` 标记词边界
- `self.merges` 按顺序存储学习到的合并对
- `encode` 按顺序应用合并规则

**示例:**

```python
bpe = SimpleBPE()
bpe.train(['low', 'low', 'low', 'lower', 'newest', 'widest'], num_merges=5)
```

**测试样例格式：**

```input-schema
corpus | list | 语料（词频字典或词列表）
num_merges | int | 合并次数
```

```output-schema
vocab_or_merges | dict/list | BPE 学到的合并规则；按合并次数排序
```

### 知识解析

## BPE：字节对编码分词

### 1. 提出背景

基于词级（word-level）分词的神经机器翻译系统面临两个问题：第一，词表必须截断在 $V \approx 30000$ 量级，否则 softmax 输出层与 embedding 矩阵参数量过大；第二，被截断的低频词以及未登录词（OOV）只能用 `<unk>` 替代，损失语义信息。字符级（character-level）模型不存在 OOV，但序列长度膨胀数倍，自回归解码的步骤数 $S$ 显著增加。

[Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) 把信息压缩中的 Byte-Pair Encoding 引入 NLP：词表由字符出发逐步合并出高频子词，最终既能表示任意字符串，也能让高频词以单个 token 出现，从而在序列长度与词表大小之间取得平衡。

### 2. 核心思想

BPE 假定：自然语言文本中相邻符号的共现频率高度不均匀。若把出现频率最高的相邻符号对合并为一个新符号，再迭代下去，得到的子词单元能同时覆盖常见词（单 token）与稀有词（多 token 拼接）。形式化地，给定语料 $\mathcal{D}$ 与合并次数 $M$：

$$\text{merge}^* = \underset{(a,b)}{\arg\max}\; \text{freq}_\mathcal{D}(a,b)$$

每次将最高频对 $(a,b)$ 替换为新符号 $ab$，并把这条规则按发现顺序记入 `merges` 列表，重复 $M$ 次。

### 3. 数学定义与算法

记初始字符表为 $\Sigma$，词频字典为 $f: \Sigma^* \to \mathbb{N}$。每个词以「字符序列 + 词尾标记 `</w>`」表示：例如 `low` 表示为 `l o w </w>`。词尾标记的作用是区分「low」作为完整词与作为前缀。

第 $m$ 次迭代：

(1) 统计当前所有词中相邻符号对的加权频率：

$$\text{pairs}(a,b) = \sum_{w} f(w) \cdot \mathbb{1}[(a,b) \in \text{adj}(w)]$$

(2) 选出 $\text{pair}^\star = \arg\max \text{pairs}$，记录到 `merges`。

(3) 把所有词中相邻的 $(a,b)$ 合并为 $ab$。

经过 $M$ 次合并后，词表大小为 $|\Sigma| + M$。编码阶段对任意新文本，按合并顺序依次应用规则，未被任何规则合并的字符独立存在，因此 BPE 严格无 OOV。

复杂度上，朴素实现每次迭代为 $O(|\mathcal{D}|)$，整体为 $O(M \cdot |\mathcal{D}|)$；工业实现使用 priority queue 与受影响词的局部更新，将单次摊销至 $O(\log |\Sigma|)$ 级别。

### 4. 关键设计

(1) **词尾标记 `</w>`**。若不区分词内与词尾，子词 `est` 在 `nearest` 与 `est`（独立词）中无法区分。词尾标记使「low」与「lower」共享前缀 `low` 而尾部不同，模型能学到合理的形态结构。

(2) **合并顺序敏感**。`merges` 是有序列表，编码时必须按训练阶段的顺序依次应用。若把后期合并提前应用，会得到不同的分词结果。

(3) **贪心而非全局最优**。每步只取当前频率最高的对，并不保证最终词表是全局最小描述长度。但贪心策略简单、确定、可重现，且效果在实证上接近最优。

(4) **byte-level BPE**。GPT-2 / GPT-3 / GPT-4 使用字节级 BPE，初始 $\Sigma$ 为 $256$ 个字节而非字符，使分词器在任意 Unicode 字符上都不会失败，同时与字符集解耦。

### 5. 词表与序列长度

设词表大小为 $V$，文本字符长度为 $N$，平均每个 token 覆盖 $\bar l$ 个字符，则 token 数为：

$$T = N / \bar l$$

GPT-4 的 cl100k 词表 $V = 10^5$，英文平均 $\bar l \approx 4$ 字符/token，中文约 $\bar l \approx 1.5$ 字节/token。对比 char-level（$V = 256$、$\bar l = 1$）：BPE 在不显著增加 softmax 计算量的前提下，将序列长度缩短约 $\times 4$，注意力总开销因 $O(S^2)$ 下降约 $\times 16$。

### 6. 编码与解码

编码：把文本拆为字符序列加 `</w>`，按 `merges` 顺序合并。

解码：把 token 序列拼接，将 `</w>` 替换为空格。byte-level BPE 解码时把 token 反映射回字节流，再按 UTF-8 解码为字符串。

边界情况：含未见字符的输入对字符级 BPE 会失败，但 byte-level BPE 永远成功，因为 $256$ 个字节构成的字母表已经覆盖任意字符串。

### 7. 与其它子词分词的对比

| 方法 | 训练目标 | 是否需要预切分 | OOV |
|---|---|---|---|
| BPE | 频率贪心合并 | 是（按空格） | 无（字符/字节级） |
| WordPiece | 最大化语言模型似然 | 是 | 无 |
| Unigram LM | EM 优化子词概率 | 是 | 无 |
| SentencePiece | BPE/Unigram 直接在 raw text | 否 | 无 |
| Char-level | 不需要训练 | 否 | 无 |

WordPiece 与 Unigram LM 在合并准则上以概率模型替换频率统计，分词结果更平滑；SentencePiece 把空格本身视为普通字符，使日语、中文等无空格语言可直接训练。

### 8. 实现要点

(1) 训练前应对语料做归一化（unicode NFC、小写或大小写保留策略），归一化方式必须随分词器一起持久化，否则推理阶段会产生与训练不一致的 token 流。

(2) 计算 `pairs` 时若以 `Counter` 重新统计整张词表，单次迭代是 $O(|\text{vocab}|)$。可优化为：每次合并后只更新被合并对所在词的统计，复杂度降为 $O(|\text{affected words}|)$。

(3) 在 `_merge_vocab` 中以字符串 `replace` 实现合并依赖于符号之间的空格分隔。若符号本身可能含空格（罕见但需防），应改用 token 列表而非字符串。

(4) 合并次数 $M$ 是关键超参数：$M$ 过小则常见词被拆碎，$M$ 过大则训练样本中未出现的合并被强加到推理阶段，可能引入歧义。GPT-2 取 $M \approx 5 \times 10^4$。

(5) 推理时务必把 `merges` 排序与训练一致，最简单的做法是把它保存为 JSON 列表而非 set。

### 9. 主要扩展方向

- [Japanese and Korean Voice Search](https://research.google/pubs/japanese-and-korean-voice-search/) 提出 WordPiece，以语言模型似然替代频率统计，被 BERT 采用。
- [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959) 提出 unigram LM 分词与子词正则化训练。
- [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226) 在 raw text 上直接训练 BPE/Unigram，免去预分词步骤。
- [Tokenizer-Free Models for Multilingual NMT](https://arxiv.org/abs/2210.05359) 探索去 tokenizer 的字节级 Transformer 路线。

BPE 是当前主流 LLM（GPT、LLaMA、DeepSeek）的默认分词方案，理解其训练与编码细节是解释 token 计费、上下文长度、未登录字符行为的基础。

---

## 87. BLEU 评分

- 难度：MEDIUM
- 分类：损失与评估
- 链接：https://llmforge.cn/problems/bleu-score

### 题目描述

实现简化版 BLEU 评分。

BLEU（Bilingual Evaluation Understudy）是机器翻译和文本生成的标准评估指标。

**签名:** `compute_bleu(candidate, reference, max_n=4) -> float`

**参数:**
- `candidate` — 候选文本的 token 列表
- `reference` — 参考文本的 token 列表
- `max_n` — 最大 n-gram 阶数

**返回:** BLEU 分数（0 到 1）

**约束:**
- 计算 1-gram 到 max_n-gram 的精确率
- 使用几何平均
- 应用 brevity penalty: `BP = exp(1 - ref_len/cand_len)` 当 `cand_len < ref_len` 时

**示例:**

```python
candidate = [1, 2, 3, 4, 5]
reference = [1, 2, 3, 4, 5]
score = compute_bleu(candidate, reference)
# score = 1.0（完全匹配）
```

**测试样例格式：**

```input-schema
candidate | list | 参数 candidate
reference | list | 参数 reference
```

```output-schema
bleu | float | BLEU 分数；几何平均 n-gram precision · brevity penalty
```

### 知识解析

## BLEU 评分

### 1. 提出背景

机器翻译评估的核心难题是：人工评测准确但昂贵，每条翻译需 $1\,\text{min}$ 以上的双语评审；自动评估快速但需与人工判断高度相关。早期自动指标（如 word error rate）只统计严格一致，对同义改写过于苛刻。

BLEU（Bilingual Evaluation Understudy）由 [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/) 提出，思想是：好翻译应与参考翻译共享大量 $n$-gram。通过计算多阶 $n$-gram 精确率并几何平均，再以长度惩罚抑制过短翻译，得到一个 $[0, 1]$ 区间的评分，与人工评估在 corpus level 高度相关。

BLEU 自 2002 年起成为机器翻译的事实标准评估指标，虽有诸多局限，至今仍广泛用于翻译、摘要、对话生成等任务。

### 2. 核心思想

BLEU 的核心公式：

$$\text{BLEU} = \text{BP} \cdot \exp\Big(\sum_{n=1}^{N} w_n \log p_n\Big)$$

其中：

- $p_n$：$n$-gram 修正精确率（modified precision），衡量候选翻译中 $n$-gram 在参考中出现的比例。
- $w_n$：权重，通常 $w_n = 1/N$，$N = 4$（BLEU-4）。
- $\text{BP}$：brevity penalty，对过短候选施加惩罚。

几何平均的设计意图是：任一阶 $n$-gram 精确率为 $0$ 时整体得分为 $0$，强制要求各阶都有重叠。

### 3. 数学定义

**(1) 修正 $n$-gram 精确率。** 设候选翻译为 $c$，参考翻译集为 $\{r_1, \dots, r_m\}$。对每个 $n$-gram $g$ 在 $c$ 中出现次数 $\text{Count}(g, c)$，参考中最大出现次数 $\text{Count}_\max(g) = \max_j \text{Count}(g, r_j)$。clipped count：

$$\text{Count}_\text{clip}(g) = \min(\text{Count}(g, c),\, \text{Count}_\max(g))$$

精确率：

$$p_n = \frac{\sum_g \text{Count}_\text{clip}(g)}{\sum_g \text{Count}(g, c)}$$

分子按 clip 后求和，分母按候选中出现次数求和。clip 防止候选通过重复同一 $n$-gram 来骗取高精确率。

**(2) Brevity Penalty。** 设候选长度 $c$、最接近候选长度的参考长度 $r$：

$$\text{BP} = \begin{cases} 1 & c > r \\ \exp(1 - r/c) & c \le r \end{cases}$$

$c > r$ 时不惩罚（精确率本身已对长候选不利）；$c \le r$ 时随长度差指数下降。

**(3) 合成。** BLEU-$N$（默认 $N = 4$）：

$$\text{BLEU} = \text{BP} \cdot \exp\Big(\frac{1}{N}\sum_{n=1}^{N}\log p_n\Big) = \text{BP} \cdot \Big(\prod_{n=1}^{N} p_n\Big)^{1/N}$$

### 4. 关键设计

**(1) 修正精确率的 clip 操作。** 假设参考为 "the cat sat"，候选为 "the the the"。未修正精确率：$p_1 = 3/3 = 1$（候选 3 个 "the" 都在参考中出现），明显失真。Clip 后：参考中 "the" 仅出现 1 次，$\text{Count}_\text{clip}(\text{the}) = \min(3, 1) = 1$，$p_1 = 1/3$，符合直觉。

**(2) 几何平均的"全或无"特性。** 若任意 $n$-gram 精确率 $p_n = 0$，$\log p_n = -\infty$，整体 BLEU $= 0$。这一性质保证候选必须在所有阶都至少有一些重叠，避免只靠 unigram 重叠刷分。实际实现中常加 smoothing（如 NIST 的 add-one smoothing）避免 4-gram 全无重叠时的硬零。

**(3) Brevity Penalty 而非 recall。** 设计上 BLEU 没有 $n$-gram recall（候选未覆盖参考中 $n$-gram 的部分），转而用整体长度的 BP 来惩罚短候选。原因是 recall 在多参考时定义不清晰（候选只需覆盖任一参考即可），BP 提供一个更简洁的约束。

**(4) Corpus-level 与 Sentence-level 的差异。** Corpus-level BLEU：先聚合整个语料的 clipped count 与 total count 再算 $p_n$，最后乘 BP。Sentence-level BLEU：单句计算后平均。二者数值差异显著，corpus-level 更稳定（避免短句子 BP 与零 $p_n$ 主导），是论文的标准用法；sentence-level 用于强化学习奖励等需要单句信号的场景，常配合 smoothing。

### 5. 复杂度与实现

- $n$-gram 提取：$O(L)$，$L$ 为序列长度。
- 计数：用 `collections.Counter`，$O(L)$。
- 总复杂度 $O(LN)$，$N = 4$ 时几乎线性。

实现伪代码：

```
for n in 1..N:
  cand_grams = Counter(n-grams of candidate)
  ref_grams = Counter(n-grams of reference)
  clipped = sum(min(c, ref_grams[g]) for g, c in cand_grams.items())
  p_n = clipped / sum(cand_grams.values())
BP = exp(min(0, 1 - r/c))
BLEU = BP * (prod p_n)^(1/N)
```

### 6. 局限性

**(1) 语义无感知。** BLEU 只看 $n$-gram 表面匹配，无法识别同义改写。"the car is fast" 与 "the vehicle is quick" 的 BLEU 接近 $0$，但语义近乎一致。

**(2) 词序敏感。** $n$-gram 包含顺序信息，但完整句法结构无法被 $n \le 4$ 的局部模型捕获。

**(3) 数据稀疏。** 单参考翻译时 $p_4$ 易接近 $0$，多参考是缓解手段但难以获取。

**(4) 与人工评估的相关性在 sentence-level 较弱。** corpus-level 相关性 $\sim 0.85$，sentence-level 仅 $\sim 0.3$，限制其作为单句反馈信号的可靠性。

### 7. 与相关指标对比

| 指标 | 方法 | 语义感知 | 适用 |
|---|---|---|---|
| BLEU | $n$-gram 精确率几何均值 | 无 | 翻译（标准） |
| ROUGE-N | $n$-gram recall | 无 | 摘要 |
| METEOR | unigram + 同义词 + 词序惩罚 | 部分 | 翻译 |
| BERTScore | BERT 嵌入余弦相似 | 是 | 通用 |
| chrF | 字符级 $n$-gram F-score | 部分 | 跨语言（特别是形态丰富语言） |

### 8. 主要扩展方向

- [METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/)：引入同义词词典与词序惩罚，提升 sentence-level 相关性。
- [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/)：用字符级 $n$-gram 替代词级，对形态丰富语言（俄语、土耳其语）更稳健。
- [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675)：用预训练 BERT 嵌入计算语义相似度，sentence-level 相关性显著提升。
- [COMET: A Neural Framework for MT Evaluation](https://arxiv.org/abs/2009.09025)：基于 cross-encoder 训练的可学习评估模型，目前 WMT 评测中相关性最高。
- [BLEURT: Learning Robust Metrics for Text Generation](https://arxiv.org/abs/2004.04696)：基于 BERT 微调的可学习度量，对鲁棒性与人类偏好的拟合优于 BLEU。


---

## 88. Beam Search Decoding

- 难度：MEDIUM
- 分类：采样与推理
- 链接：https://llmforge.cn/problems/beam-search

### 题目描述

实现序列生成的束搜索解码。

束搜索在每一步维护多个候选序列（束），通过扩展和剪枝找到得分最高的序列。

**签名:** `beam_search(log_prob_fn, start_token, max_len, beam_width, eos_token) -> list[int]`

**参数:**
- `log_prob_fn` — 接受 token 序列张量并返回词表上对数概率的可调用对象
- `start_token` — 起始 token 整数
- `beam_width` — 保留的束数量
- `eos_token` — 序列结束 token

**返回:** 最佳序列的 token ID 列表

**约束:**
- 当所有束以 eos 结尾或达到 max_len 时停止
- 返回得分最高的完整序列

**示例:**

```python
import torch
def dummy(tokens): return torch.zeros(10)
seq = beam_search(dummy, start_token=0, max_len=5, beam_width=3, eos_token=9)
```

**测试样例格式：**

```input-schema
model_fn | callable | 给定 token 序列返回 log-prob 张量
start_token | int | 起始 token
max_len | int | 最大生成长度
beam_width | int | beam 宽度
```

```output-schema
seq | list[int] | beam-search 最优序列；按累积 log-prob 排序取第一
```

### 知识解析

## Beam Search：确定性多假设解码

### 1. 提出背景

给定条件语言模型 $p(y_{1:T} \mid x)$，最大化后验序列的目标为：

$$y^\star = \underset{y_{1:T}}{\arg\max}\; \sum_{t=1}^{T} \log p(y_t \mid y_{<t}, x)$$

枚举所有序列复杂度 $O(V^T)$ 不可行；贪心解码每步取 $\arg\max$，复杂度 $O(VT)$ 但只保留单一假设，一旦早期出现局部最大、后续没机会翻盘，最终序列就远离全局最优。Beam Search 在两者之间取折中：每步同时维护 $k$ 个最高得分候选，剪枝并扩展，使搜索空间稳定在 $kV$ 量级。

它是早期 NMT（[Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)）、ASR、对话系统的主力解码器，至今在确定性翻译、摘要等任务中仍是默认选择。

### 2. 核心思想

把序列解码看作树搜索：根节点为 `<bos>`，每个非叶子节点向 $V$ 个子节点扩展，路径得分为：

$$\text{score}(y_{1:t}) = \sum_{s=1}^{t} \log p(y_s \mid y_{<s})$$

Beam Search 在第 $t$ 步保留全部路径中得分最高的 $k$ 条（称作 beam）。下一步：

(1) 对每条 beam 计算其所有 $V$ 个扩展的得分；

(2) 从 $kV$ 个候选中再次保留 top-$k$；

(3) 若某条 beam 扩展到 `<eos>`，标记为已完成，得分不再变化但仍参与最终排序。

终止条件：所有 beam 都完成，或长度达到 $T_\text{max}$。最终输出得分最高的完成序列。

### 3. 数学定义

记当前 beam $\mathcal{B}_t = \{(y_{1:t}^{(b)}, s_t^{(b)}, \text{done}^{(b)})\}_{b=1}^k$。下一步：

$$\mathcal{C}_{t+1} = \bigcup_{b=1}^{k} \bigcup_{v=1}^{V} \{(y_{1:t}^{(b)} \oplus v,\; s_t^{(b)} + \log p(v \mid y_{1:t}^{(b)}))\}$$

剪枝：

$$\mathcal{B}_{t+1} = \text{Top-}k(\mathcal{C}_{t+1})$$

完成路径单独保留池 $\mathcal{F}$，最终：

$$y^\star = \underset{(y,s) \in \mathcal{F} \cup \mathcal{B}_{T_\text{max}}}{\arg\max}\; s$$

复杂度 $O(kVT \cdot d_\text{model})$（每步 $k$ 次前向 + 一次 $kV$ topk），相较贪心多 $\times k$，相较暴力枚举少了无数个量级。

### 4. 关键设计

(1) **长度归一化**。模型概率乘积随长度递减，未做归一化时倾向短序列。常用归一化：

$$\hat s = \frac{s}{T^\alpha},\quad \alpha \in [0.6, 1.0]$$

[Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144) 给出 $\alpha = 0.6$ 的经验值。

(2) **重复惩罚**。NMT 中常加入 coverage penalty 与 length penalty 组合，防止「重复短句」型病态最优。

(3) **多样性束搜索**。多束情况下 top-$k$ 偏向同一前缀的细微变种。Diverse Beam Search（[Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models](https://arxiv.org/abs/1610.02424)）将 beam 分组，组间施加相异性惩罚。

(4) **early stopping**。当已完成路径的最高得分大于任何未完成路径的最高可能得分时，可提前终止。但语言模型的 log-prob 上界为 0，未完成路径增量恒非正，故只要某条 done 路径得分高于所有 alive 路径，即可终止。

### 5. 复杂度与显存

设词表 $V = 5 \times 10^4$、beam $k = 4$、平均长度 $T = 100$，每步前向显存被 $kV$ 个 logits 主导，约 $4 \times 5 \times 10^4 \times 4 = 8 \times 10^5\,\text{B} \approx 0.8\,\text{MB}$；与单 beam 相比额外 $\times k$。每步 GEMM 计算量为 $k$ 倍单步贪心。

### 6. 推理工程化

(1) 把 $k$ 条 beam 打包成 batch=k 一并前向，复用 KV cache prefix。

(2) 每步对 $kV$ 个候选做 partial sort 而非完整排序，复杂度 $O(kV \log k)$。

(3) 完成路径无需再前向，避免浪费算力；将 done 标记的样本掩去并跳过 KV 更新。

### 7. 与其它解码策略的对比

| 策略 | 是否确定性 | 多样性 | 倾向 | 适用 |
|---|---|---|---|---|
| Greedy | 是 | 无 | 短、重复 | 简单任务 |
| Beam Search | 是 | 低 | 高 likelihood | 翻译、摘要 |
| Top-k / Top-p | 否 | 高 | 多样 | 开放生成 |
| Diverse Beam | 是 | 中 | 高 likelihood + 多解 | 候选生成 |
| Best-of-N | 否 | 中 | 取最高奖励 | RLHF / 推理 |

### 8. 实现要点

(1) `model_fn` 约定返回 log-prob 时，beam 得分可直接相加；若返回原始 logits，需要先 `log_softmax`，否则得分无意义。

(2) 候选合并阶段应同时保留 `(tokens, score, finished)` 三元组，且 finished 的样本继续以原 score 参与比较；忽略此点会让早 done 的高分序列被 kicked out。

(3) `topk` 的 $k' = \min(k, V)$，防止词表过小时越界。

(4) 长度归一化必须在「最终选最优」阶段而非「逐步剪枝」阶段使用：在剪枝中归一化会把短候选的得分人为抬高，导致短的局部最优一路保留。

(5) batch 内不同样本完成时刻不同，常用「pad + mask」实现：完成的样本输出仍写入但参与 mask 的 KV 不再更新。

(6) 与 KV cache 配合时，每步对每条 beam 的 cache 单独维护；当 top-$k$ 候选来自不同 parent beam，需要按 parent 索引重新 gather 出 cache，称为 cache reordering，是 beam search 实现中最容易出错的步骤。

### 9. 主要扩展方向

- [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144) 系统化引入长度归一化与覆盖惩罚。
- [Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models](https://arxiv.org/abs/1610.02424) 提出组内差异化策略。
- [Stochastic Beams and Where to Find Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement](https://arxiv.org/abs/1903.06059) 在 beam search 中引入随机性，实现无放回采样。
- [If Beam Search is the Answer, What was the Question?](https://arxiv.org/abs/2010.02650) 从信息论角度解释 beam search 偏好的「均匀信息密度」假说。

Beam Search 在 LLM 时代被概率采样部分替代，但在翻译、代码补全候选生成、约束解码（OpenAI Structured Outputs）等场景仍是核心算法。

---

## 89. Implement BatchNorm

- 难度：MEDIUM
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/batchnorm

### 题目描述

实现带训练/推理模式的批归一化。

BatchNorm 在训练时使用批统计量、推理时使用运行统计量对每个特征进行归一化，从而稳定深度网络训练。

**签名:** `my_batch_norm(x, gamma, beta, running_mean, running_var, eps=1e-5, momentum=0.1, training=True) -> Tensor`

**参数:**
- `x` — 输入张量 (N, D)
- `gamma`, `beta` — 可学习的仿射参数 (D,)
- `running_mean`, `running_var` — 运行统计量 (D,)，训练时原地更新

**返回:** 归一化并仿射变换后的张量，形状与 x 相同

**约束:**
- 训练模式：使用批统计量，用 momentum 更新运行统计量
- 推理模式：仅使用运行统计量
- 批方差使用 `unbiased=False`

**示例:**

```python
import torch
x = torch.randn(8, 4)
gamma = torch.ones(4)
beta = torch.zeros(4)
running_mean = torch.zeros(4)
running_var = torch.ones(4)
out = my_batch_norm(x, gamma, beta, running_mean, running_var, training=True)
# result shape: torch.Size([8, 4])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量
gamma | torch.Tensor | 缩放参数 gamma
beta | torch.Tensor | 偏置参数 beta
running_mean | torch.Tensor | 累积均值
running_var | torch.Tensor | 累积方差
momentum | float | 更新动量（用于 running_mean/var）
```

```output-schema
out | torch.Tensor | BatchNorm 输出，形状同输入；training 模式下同时更新 running stats
```

### 知识解析

## BatchNorm 批归一化

### 1. 提出背景

深层网络训练时，每一层输入的统计分布会随前置参数更新而改变，被原作者称为"内部协变量偏移"（internal covariate shift）。这一现象迫使下游层频繁适应新分布，等价于让优化器追逐一个移动的目标，从而限制学习率上限。该方法由 [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167) 提出，通过在每层激活上做白化，把分布稳定在零均值单位方差附近。

设 mini-batch 大小 $B = 256$、通道数 $C = 64$，对某通道 $c$，激活的批均值与方差为：

$$\mu_c = \frac{1}{B}\sum_{i=1}^B x_{i,c},\quad \sigma_c^2 = \frac{1}{B}\sum_{i=1}^B (x_{i,c} - \mu_c)^2$$

经过 BatchNorm 之后，所有通道的均值都被强制对齐，使得后续层不必学习"重新中心化"这件事。

### 2. 核心思想

对每个通道在 batch 维度上做归一化，再引入可学习的仿射变换以恢复表达力：

$$\hat{x}_{i,c} = \frac{x_{i,c} - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon}},\quad y_{i,c} = \gamma_c\, \hat{x}_{i,c} + \beta_c$$

其中 $\gamma_c, \beta_c \in \mathbb{R}$ 为可训练参数，$\varepsilon$ 为数值稳定项，常取 $10^{-5}$。若不引入 $\gamma, \beta$，归一化会强制每层输出均值为 0、方差为 1，反而限制了模型容量；引入仿射后，模型可学回任意均值方差，仅"是否要中心化"由优化器决定。

### 3. 数学定义

设输入张量 $X \in \mathbb{R}^{B \times C}$（全连接）或 $X \in \mathbb{R}^{B \times C \times H \times W}$（卷积），归一化沿除通道维之外的所有维度执行。对卷积情形，约简集合为 $\{0, 2, 3\}$：

$$\mu_c = \frac{1}{B H W}\sum_{b, h, w} X_{b,c,h,w}$$

$$\sigma_c^2 = \frac{1}{B H W}\sum_{b, h, w} (X_{b,c,h,w} - \mu_c)^2$$

训练阶段同时维护运行统计量：

$$\bar{\mu}_c \leftarrow (1 - m)\bar{\mu}_c + m\, \mu_c,\quad \bar{\sigma}_c^2 \leftarrow (1 - m)\bar{\sigma}_c^2 + m\, \sigma_c^2$$

动量 $m$ 通常取 $0.1$。推理阶段使用 $\bar{\mu}, \bar{\sigma}^2$ 替代批统计量，使得输出与 batch 大小无关。

### 4. 关键设计

**(1) 训练与推理双模式。**

训练阶段必须用当前 batch 的统计量，否则梯度无法通过 $\mu, \sigma^2$ 反向传播；推理阶段必须切换为运行统计量，否则不同 batch size 会给出不同输出，破坏可重复性。框架实现需要明确暴露 `training` 标志，并在切换前显式调用 `model.eval()`。

**(2) 方差用有偏估计（$\text{unbiased}=\text{False}$）。**

PyTorch 中 `var()` 默认 `unbiased=True`，分母为 $B-1$，与 cuDNN 实现的 BatchNorm 行为不一致。手写 BatchNorm 时必须显式设置 `unbiased=False`，使分母为 $B H W$，否则单元测试会与官方实现产生量级 $10^{-3}$ 的偏差。

**(3) 仿射参数 $\gamma, \beta$ 的初始化。**

标准初始化为 $\gamma = 1, \beta = 0$，使得 BatchNorm 在训练开始时为恒等映射。在残差网络中，部分实现将每个残差块最后一个 BN 的 $\gamma$ 初始化为 $0$（[Bag of Tricks](https://arxiv.org/abs/1812.01187)），让分支初始为零，整体网络等价于浅层网络，提高深层网络稳定性。

**(4) $\varepsilon$ 在开方内部。**

公式为 $\sqrt{\sigma^2 + \varepsilon}$ 而非 $\sqrt{\sigma^2} + \varepsilon$。前者在 $\sigma^2 \to 0$ 时给出有限正数，后者会丢失梯度对 $\sigma^2$ 的传导。$\varepsilon$ 通常取 $10^{-5}$，过小会导致 fp16 训练溢出，过大会模糊归一化效果。

### 5. 参数与复杂度

每个 BN 层引入 $4C$ 个张量：$\gamma, \beta$ 可训练，$\bar{\mu}, \bar{\sigma}^2$ 缓冲。对 $C = 512$ 的通道，参数量为 $2 \cdot 512 = 1024$，几乎可忽略。计算量主要来自两遍扫描（均值与方差），对 $B \times C \times H \times W$ 张量为 $O(B C H W)$。在卷积主干中，BN 的计算成本通常占总 FLOPs 的 $1\% \sim 2\%$，但因其内存带宽密集，常成为推理优化的重点。

### 6. 推理时的合并

推理阶段，BN 可与紧邻的卷积层折叠：

$$y = \gamma\, \frac{(W * x + b) - \bar{\mu}}{\sqrt{\bar{\sigma}^2 + \varepsilon}} + \beta = W'\,x + b'$$

其中

$$W' = \frac{\gamma}{\sqrt{\bar{\sigma}^2 + \varepsilon}}\, W,\quad b' = \frac{\gamma}{\sqrt{\bar{\sigma}^2 + \varepsilon}}\,(b - \bar{\mu}) + \beta$$

合并后 BN 算子消失，推理延迟与无 BN 的模型一致。这一技巧在边缘部署（如 TensorRT 量化）中是标准操作。

### 7. 与其他归一化的对比

| 方法 | 归一化范围 | 依赖 batch | 典型场景 |
|---|---|---|---|
| BatchNorm | 跨样本同通道 | 是 | CNN 分类 |
| LayerNorm | 同样本所有特征 | 否 | Transformer |
| InstanceNorm | 同样本同通道 | 否 | 风格迁移 |
| GroupNorm | 同样本通道组 | 否 | 小批量检测 |
| RMSNorm | 同样本所有特征（不减均值） | 否 | 现代 LLM |

### 8. 实现要点

(1) 显式区分 2D 与 ND 输入：对 $(B, C)$ 张量归约集合为 $\{0\}$，对 $(B, C, H, W)$ 为 $\{0, 2, 3\}$。手写实现需根据 `x.dim()` 动态生成约简维度。

(2) 更新运行统计量必须在 `with torch.no_grad()` 上下文中，否则会把缓冲量也加入计算图。

(3) 分布式训练（DDP）下 BatchNorm 默认只在本地 GPU 内归一化，可能造成各卡分布不一致；改用 `SyncBatchNorm` 跨卡同步均值方差。

(4) 在序列模型中，BatchNorm 因 batch 内序列长度差异而统计量噪声大，通常不可用；这是 Transformer 改用 LayerNorm 的根本原因。

### 9. 主要扩展方向

- [Layer Normalization](https://arxiv.org/abs/1607.06450)：将归一化维度从 batch 改为特征，去除对 batch 的依赖。
- [Group Normalization](https://arxiv.org/abs/1803.08494)：在通道维度分组归一化，适合小 batch 场景。
- [Weight Normalization: A Simple Reparameterization to Accelerate Training of Deep Neural Networks](https://arxiv.org/abs/1602.07868)：对权重而非激活做范数分解，避免依赖 batch。
- [How Does Batch Normalization Help Optimization?](https://arxiv.org/abs/1805.11604)：从优化曲面平滑性角度重新解释 BN 的作用，质疑原作者关于"内部协变量偏移"的解释。


---

## 90. Softmax Attention

- 难度：EASY
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/attention

### 题目描述

实现缩放点积注意力。

这是核心注意力机制：计算查询和键之间的相似度分数，然后用它们对值进行加权。

**签名:** `scaled_dot_product_attention(Q, K, V) -> Tensor`

**参数:**
- `Q` — 查询张量 (B, S_q, D)
- `K` — 键张量 (B, S_k, D)
- `V` — 值张量 (B, S_k, D_v)

**返回:** 加权后的值张量 (B, S_q, D_v)

**约束:**
- 分数需除以 `sqrt(d_k)` 进行缩放
- 支持交叉注意力（S_q != S_k）

**示例:**

```python
import torch, math
B, S, D = 2, 4, 8
Q = torch.randn(B, S, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
out = scaled_dot_product_attention(Q, K, V)
# result shape: torch.Size([2, 4, 8])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | 注意力输出，形状 (B, S_q, D)（softmax(Q·K^T/√d) · V）
```

### 知识解析

## Softmax Attention：缩放点积注意力

### 1. 提出背景

Transformer 之前的序列建模主要由 RNN/LSTM 主导，其隐状态需沿时间维度逐步推进，难以并行；卷积虽然并行性好，却需要堆叠较多层才能覆盖长程依赖。注意力机制将"序列建模"重写为一个**全连接的检索问题**：每个位置都把自己当成一次查询 (query)，在所有可见位置的键 (key) 上做相似度匹配，再用相似度对值 (value) 加权求和。

形式化地，给定查询 $Q \in \mathbb{R}^{B \times S_q \times d}$、键 $K \in \mathbb{R}^{B \times S_k \times d}$、值 $V \in \mathbb{R}^{B \times S_k \times d_v}$，缩放点积注意力定义为：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

该公式由 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 提出，构成全部 Transformer 变体的基本算子。

### 2. 数学定义

记 $d_k$ 为单个 head 的 key 维度。前向计算分四步：

1. **打分**：$S = Q K^\top \in \mathbb{R}^{B \times S_q \times S_k}$
2. **缩放**：$\tilde S = S / \sqrt{d_k}$
3. **归一**：$A = \text{softmax}(\tilde S)$，沿最后一维归一化，满足 $\sum_j A_{ij} = 1$
4. **加权求和**：$O = A V \in \mathbb{R}^{B \times S_q \times d_v}$

整条流水线无需循环结构，可在 GPU 上以两次稠密 matmul 加一次 softmax 完成。

### 3. 为什么需要 $\sqrt{d_k}$ 缩放

设 $q, k \in \mathbb{R}^{d_k}$ 各分量独立同分布、均值 0、方差 1，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为：

$$\text{Var}(q \cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k$$

当 $d_k = 128$ 时，$q \cdot k$ 的标准差约为 $\sqrt{128} \approx 11.3$，输入到 softmax 后将出现大量 $|z| > 10$ 的 logits。softmax 的 Jacobian 为 $\partial_i \sigma_j = \sigma_j(\delta_{ij} - \sigma_i)$，在 $\sigma_j \to 1$ 或 $\sigma_j \to 0$ 时退化为零矩阵，反向传播无法获得有效梯度。除以 $\sqrt{d_k}$ 把方差归一化到 1，使 logits 落在 softmax 的非饱和区。

### 4. 复杂度分析

记序列长度 $S_q = S_k = S$，单头维度 $d$：

| 阶段 | 时间 | 空间 |
|---|---|---|
| $Q K^\top$ | $O(S^2 d)$ | $O(S^2)$ |
| softmax | $O(S^2)$ | $O(S^2)$ |
| $A V$ | $O(S^2 d)$ | $O(S d)$ |
| 合计 | $O(S^2 d)$ | $O(S^2)$ |

序列长度的二次方依赖是后续 Flash Attention、线性注意力、滑动窗口等一切优化方法的出发点。

### 5. 代码实现要点

```python
def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    attn = torch.softmax(scores, dim=-1)
    return attn @ V
```

(1) `Q.size(-1)` 取的是 $d_k$ 而非 $d_v$，因为缩放只与点积维度有关。

(2) `softmax(dim=-1)` 沿 key 维度归一化；如果错写成 `dim=-2` 则相当于对 query 维归一，结果完全不同。

(3) 当 $S_q \ne S_k$（交叉注意力）时，公式自动兼容，无需额外改动。

(4) 数值稳定性由 `torch.softmax` 内部的 max-subtract 技巧保证，手写 softmax 时必须显式实现 $z_i - \max(z)$ 平移。

### 6. 与其他归一化方式的对比

| 归一化函数 | 是否概率分布 | 长程衰减 | 表达能力 |
|---|---|---|---|
| softmax | 是 | 指数 | 强（饱和） |
| ReLU 后归一 | 否（稀疏） | 线性 | 弱 |
| sigmoid | 否 | 无 | 中（不稀疏） |
| sparsemax | 是 | 截断为 0 | 中（可控稀疏） |

softmax 的指数性质让"软"注意力天然倾向集中于一小撮高分位置，但完全的零权重需要 sparsemax 等替代方案才能达到。

### 7. 主要扩展方向

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：分块计算 + 在线 softmax，把注意力矩阵的 $O(S^2)$ 显存降至 $O(S)$，保持数值一致。
- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)：用核特征映射替换 softmax，得到 $O(S d^2)$ 的线性复杂度。
- [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)：用随机特征近似 softmax 核，实现真正的线性长程注意力。
- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)：滑动窗口 + 全局 token 的稀疏组合。

缩放点积注意力是所有现代 Transformer 模型的最小骨架；后续所有结构创新（multi-head、causal、cross、grouped query、latent）都是在此公式之上叠加投影或修改 mask。


---

## 91. ALiBi Attention

- 难度：MEDIUM
- 分类：注意力机制
- 链接：https://llmforge.cn/problems/alibi

### 题目描述

实现带线性偏置的注意力（ALiBi）。

ALiBi 用固定线性偏置替代位置嵌入，直接加到注意力分数上。每个头有不同的斜率 `m_h`，对远距离 token 的注意力施加惩罚。

**签名:** `alibi_attention(Q, K, V, num_heads) -> Tensor`

**参数:**
- `Q, K, V` — 形状 `(B, S, D)` 的张量
- `num_heads` — 注意力头数

**返回:** 输出张量 `(B, S, D)`

**斜率:** `m_h = 1 / 2^(8h/H)`，h = 1..H

**偏置:** `bias[h, i, j] = -m_h * |i - j|`（在 softmax 前加到注意力分数上）

**示例:**

```python
import torch
B, S, D, H = 2, 8, 16, 4
Q = torch.randn(B, S, D)
K = torch.randn(B, S, D)
V = torch.randn(B, S, D)
out = alibi_attention(Q, K, V, H)
# result shape: torch.Size([2, 8, 16])
```

**测试样例格式：**

```input-schema
Q | torch.Tensor | 查询张量 Q
K | torch.Tensor | 键张量 K
V | torch.Tensor | 值张量 V
```

```output-schema
out | torch.Tensor | ALiBi 注意力输出，形状 (B, S, D)；带位置偏置斜率
```

### 知识解析

## ALiBi：带线性偏置的注意力

### 1. 提出背景

绝对位置编码（如 Transformer 原始正弦 PE、BERT 的可学习 PE）和相对位置编码（如 T5 的 bucket bias）在训练长度 $S_\text{train}$ 之外都难以泛化——超过训练分布的位置对应的编码未曾出现，模型对它们的行为不可控。RoPE 部分缓解了这一问题，但实际推理中仍需要插值/外推技巧（PI、YaRN）才能稳定地把上下文扩到训练长度的几倍。

[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) 提出的 ALiBi 给出了另一条路径：**完全不使用位置嵌入参数**，而是在注意力 logits 上加一个与距离成正比的**固定线性偏置**。模型只学习内容相似度，相对距离信息由确定性的偏置注入。该方法天然支持长度外推，BLOOM、MPT 等模型选择 ALiBi 作为唯一位置信息源。

### 2. 数学定义

设有 $h$ 个 head，第 $h$ 个 head 的斜率为 $m_h$，注意力 logits 的修正为：

$$\tilde S_{i,j}^{(h)} = \frac{(Q^{(h)} K^{(h)\top})_{i,j}}{\sqrt{d_k}} - m_h \cdot |i - j|$$

斜率按几何级数取：

$$m_h = 2^{-\frac{8 h}{H}},\quad h = 1, 2, \dots, H$$

例如 $H = 8$ 时斜率为 $2^{-1}, 2^{-2}, \dots, 2^{-8}$；$H = 16$ 时为 $2^{-0.5}, 2^{-1}, \dots, 2^{-8}$。

distance 取 $|i - j|$ 适用于双向注意力；在因果场景中通常用 $i - j$ 且仅对 $j \le i$ 有效，效果等价。

### 3. 关键设计

**(1) 固定而非可学习的斜率。**

实验中作者比较了可学习 $m_h$ 与固定几何序列，发现前者更易出现某个 head 把斜率学到 0（退化为无位置）或过大（注意力被距离主导），且对训练数据分布更敏感。固定几何序列在零额外参数下表现最稳健，因此成为默认配置。

**(2) 几何级数覆盖多尺度。**

不同 head 的斜率指数衰减意味着：

- 小斜率（如 $m = 2^{-8} \approx 4 \times 10^{-3}$）：长程注意，偏置在数百 token 内仍可忽略；
- 大斜率（如 $m = 2^{-1} = 0.5$）：短程注意，几个 token 之外偏置就压过点积得分。

模型自动学习把"全局聚合"任务分配给小斜率 head，把"局部上下文"分配给大斜率 head。

**(3) 长度外推性。**

ALiBi 的偏置是距离的解析函数，不依赖任何训练过的查表参数。训练用 $S = 1024$，推理用 $S = 4096$ 时，$|i - j|$ 可取到 4095，公式仍然合法，模型不会遇到"未见过的位置编码"。论文实测在 16k 推理上仍保持竞争力，是当时唯一能做到这一点的位置方案。

**(4) 与 softmax 的相互作用。**

考虑 $i$ 远处的 token $j$（$|i - j| = D$）：

$$\exp(-m_h D)$$

斜率 $m_h$ 越大，远处 token 在归一化前的"质量"指数下降，softmax 自动把概率压到 0。这是一种"温度按距离衰减"的隐式机制。

### 4. 复杂度与显存

ALiBi 不引入任何可学习参数：

$$P_\text{ALiBi} = 0$$

偏置张量大小 $h \times S \times S$，仅在前向中临时构造，可与 logits 共用同一块内存（直接加到 scores 上），不增加额外显存阶；与 RoPE 相比无需对 Q/K 做旋转复数乘法，FLOPs 略低。

### 5. 实现要点

(1) 斜率张量构造：

```python
slopes = torch.tensor([2 ** (-8 * (i + 1) / H) for i in range(H)], device=Q.device)
```

第 $h$ 个斜率为 $2^{-8h/H}$（$h$ 从 1 起），从 $2^{-8/H}$ 衰减到 $2^{-8}$。注意原论文索引从 1 开始，部分实现从 0 开始，差一个尺度因子，需统一。

(2) 距离矩阵 $|i - j|$ 仅依赖 $S$，可在前向开始时缓存为 buffer 复用；变长 batch 时按当前 $S$ 切片即可。

(3) 因果场景下偏置可以与因果上三角 mask 一起施加：先加 ALiBi 偏置再 `masked_fill(causal_mask, -inf)`，顺序不可颠倒，否则被屏蔽位置仍会参与计算。

(4) 与 KV cache 配合时，第 $t$ 步的 query 对历史 $t$ 个 key 计算偏置 $-m_h \cdot (t - j)$，$j = 0, \dots, t-1$。整张矩阵在推理时退化为长度 $t$ 的向量，廉价构造。

(5) 数值稳定：当 $|i - j|$ 极大、$m_h$ 也较大时偏置可达 $-10^3$ 量级；与 logits 数值规模对齐后 softmax 自动溢出到 0，不会破坏稳定性。

### 6. 与其他位置编码对比

| 方法 | 参数量 | 长度外推 | 推理代价 | 代表模型 |
|---|---|---|---|---|
| 学习型绝对 PE | $S_\text{max} \cdot d$ | 差 | 0 | BERT |
| 正弦 PE | 0 | 一般 | 0 | 原始 Transformer |
| 相对 PE bias (T5) | $\sim h \cdot B_\text{bucket}$ | 一般 | 查表 | T5 |
| RoPE | 0 | 一般（需插值） | 旋转乘法 | LLaMA、Qwen |
| ALiBi | 0 | 强 | 加法 | BLOOM、MPT |

### 7. 实现细节注意

ALiBi 的偏置必须**在 softmax 之前**加到 logits 上，而非把它转成 mask 或乘到注意力权重上。把它放到 softmax 之后会破坏概率分布的归一化。

### 8. 主要扩展方向

- [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)：系统比较了 ALiBi、RoPE、NoPE 等方案的外推能力。
- [Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)：在 LLaMA 上用插值与 ALiBi 等多种方案做长上下文继续训练。
- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)：RoPE 频率插值的工程化方案，与 ALiBi 形成对照。
- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)：在 RoPE 上用线性插值扩展上下文。

ALiBi 用零参数、零额外算力换来稳定的长度外推性，成为长上下文研究的重要参照基线。


---

## 92. AdamW 优化器

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/adamw

### 题目描述

实现 AdamW 优化器的单步更新。

AdamW 将权重衰减从梯度更新中解耦。

**签名:** `adamw_step(params, grads, m, v, lr, beta1, beta2, eps, weight_decay, step) -> (params, m, v)`

**参数:**
- `params, grads, m, v` — 参数、梯度、一阶矩、二阶矩列表
- `lr, beta1, beta2, eps, weight_decay` — 超参数
- `step` — 当前步数（从 1 开始）

**返回:** 更新后的 (params, m, v)

**约束:**
- 权重衰减直接应用于参数
- 使用偏差校正

**示例:**

```python
import torch

params = [torch.tensor([1.0, 2.0])]
grads = [torch.tensor([0.1, 0.2])]
m = [torch.zeros(2)]
v = [torch.zeros(2)]

new_params, new_m, new_v = adamw_step(
    params, grads, m, v,
    lr=0.001, beta1=0.9, beta2=0.999,
    eps=1e-8, weight_decay=0.01, step=1
)
```

**测试样例格式：**

```input-schema
params | torch.Tensor | 参数列表
grads | torch.Tensor | 梯度列表
m | torch.Tensor | momentum 状态
v | torch.Tensor | velocity 状态
```

```output-schema
new_params | torch.Tensor[] | 更新后的参数列表
new_m | torch.Tensor[] | 更新后的一阶矩列表
new_v | torch.Tensor[] | 更新后的二阶矩列表
```

### 知识解析

## AdamW：解耦权重衰减的自适应优化器

### 1. 提出背景

Adam 的常见使用方式是在 loss 中加 L2 正则项 $\lambda \|\theta\|_2^2 / 2$，等价于在梯度上加 $\lambda \theta$。但 Adam 的自适应缩放会把这一项除以 $\sqrt{\hat v}$：

$$\theta \leftarrow \theta - \eta \cdot \frac{\hat m + \lambda \theta \cdot (\text{contribution})}{\sqrt{\hat v} + \varepsilon}$$

大梯度参数对应的 $\hat v$ 大，其权重衰减项被「除小」，反而正则得弱；小梯度参数被正则得强。这与「均匀正则化」的初衷相悖。

AdamW 的目标：让权重衰减与梯度自适应解耦，每个参数获得相同强度的正则。

### 2. 核心思想

该方法由 [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) 提出。核心思想：

> 把权重衰减从「加到梯度上」改为「直接乘进参数」，独立于 Adam 的自适应缩放。

这等价于把 L2 正则不再视为损失项，而视为独立的「自然衰减」过程：每一步参数按比例缩小一点。

### 3. 数学定义

记学习率 $\eta$、$\beta_1, \beta_2$、$\varepsilon$、weight decay $\lambda$、当前步 $t$。每步更新：

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat m_t = m_t / (1 - \beta_1^t),\qquad \hat v_t = v_t / (1 - \beta_2^t)$$
$$\theta_t = \theta_{t-1} \cdot (1 - \eta \lambda) - \eta \cdot \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}$$

注意 $g_t$ 是**不含 L2 正则项**的原始梯度。与 Adam 的差异只在最后一行：$- \eta \lambda \theta_{t-1}$ 不进入梯度统计，直接施加于参数。

常用超参：$\eta = 10^{-4}$、$\beta_1 = 0.9$、$\beta_2 = 0.95$（LLM 常用 0.95 而非 0.999）、$\varepsilon = 10^{-8}$、$\lambda = 0.1$。

### 4. 关键设计

**(1) 解耦后的正则强度。**

在 AdamW 下，所有参数每步都按 $(1 - \eta \lambda)$ 缩小，与梯度幅度无关。这使 weight decay 真正起到「向原点收缩」的几何作用，超参可在不同任务间稳定迁移。

**(2) 与学习率调度的关系。**

$\eta \lambda$ 是单步衰减比例；若 $\eta$ 随余弦调度变化，则有效 weight decay 也随之变化。某些实现固定 $\lambda \cdot \eta_\text{max}$ 作为常数；PyTorch 实现保持 $\eta_t \lambda$ 同步变化，是当前主流。

**(3) 为何 LLM 取 $\beta_2 = 0.95$。**

LLM 训练梯度分布有重尾，$\beta_2 = 0.999$ 的窗口约 1000 步，对偶尔出现的大梯度反应滞后。$\beta_2 = 0.95$ 的窗口为 20 步，更敏感于近期梯度幅度，训练更稳定。

**(4) `weight_decay = 0` 的退化。**

当 $\lambda = 0$，AdamW 退化为 Adam。许多开源训练脚本会对 LayerNorm / bias 参数设 `weight_decay = 0`，仅对线性层权重施加衰减，这是 Transformer 训练的标准做法。

### 5. AdamW vs. Adam + L2 数值差异

以单参数 $\theta = 1.0$、$g = 0.1$、$\eta = 0.001$、$\lambda = 0.01$、第 1 步为例：

- Adam + L2：$g' = 0.1 + 0.01 \cdot 1.0 = 0.11$；$\hat m \approx 0.11$、$\hat v \approx 0.0121$，更新 $\approx -0.001 \cdot 0.11 / 0.11 = -0.001$。
- AdamW：$g = 0.1$；$\hat m / \sqrt{\hat v} \approx 1$，更新 $-0.001$；额外乘 $(1 - 10^{-5}) \approx 1$，参数衰减极小但与 $\hat v$ 无关。

训练数百万步后，差异显著：Adam + L2 中权重大的参数衰减不足，模型容易过拟合；AdamW 中所有参数衰减均匀，泛化更稳定。

### 6. 与 Adam 的对比表

| 维度 | Adam + L2 | AdamW |
|---|---|---|
| 正则方式 | 加到 $g$ 上 | 直接乘 $\theta$ |
| 与 $\hat v$ 耦合 | 是 | 否 |
| 大梯度参数实际衰减 | 弱 | 标准 |
| 超参可迁移性 | 差 | 好 |
| LLM 训练默认 | 否 | 是 |

### 7. 实现要点

(1) 输入梯度 $g$ 应是**原始梯度**，不要预先加 $\lambda \theta$；否则同时承受了 L2 与 decoupled WD 两份正则。

(2) 偏差校正用 $\beta^t$，步数 $t$ 从 1 起。$t = 0$ 时 $1 - \beta^0 = 0$ 会除零。

(3) `p_new = p * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + eps)` 的顺序不能调换：先衰减再更新，等价于 AdamW 原论文的算法 2。

(4) Per-parameter weight decay：LayerNorm 的 $\gamma, \beta$、bias、Embedding 通常设 `weight_decay = 0`。可通过 PyTorch 的 `param_groups` 分组实现。

(5) 与 LR scheduler 联用时，scheduler 通常修改 `param_group['lr']`；AdamW 内部读取该值，自动让 $\eta \lambda$ 同步缩放，与 Adam 一致。

### 8. 主要扩展方向

- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：AdamW 原始论文。
- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235)：把 $v$ 因子化，状态内存从 $2P$ 降至 $\sqrt P$，适合超大模型。
- [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861)：把 $m, v$ 量化为 8-bit，状态内存进一步压缩。
- [Lion: Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)：仅维护一份动量，无 $v$，状态减半，部分场景与 AdamW 持平。
- [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training](https://arxiv.org/abs/2305.14342)：利用 Hessian 估计加速 LLM 训练。

AdamW 是 LLM 训练的事实标准；LLaMA、GPT-NeoX、Mistral 等公开训练脚本默认使用 AdamW + 余弦调度 + warmup 的组合。


---

## 93. Adam Optimizer

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/adam

### 题目描述

从零实现 Adam 优化器。

Adam 结合了动量（一阶矩）和 RMSProp（二阶矩），并通过偏差校正实现自适应的逐参数学习率。

**签名:** `MyAdam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)`

**方法:**
- `step()` — 使用偏差校正后的矩更新参数
- `zero_grad()` — 将所有参数梯度清零

**约束:**
- 必须与 `torch.optim.Adam` 数值一致
- 偏差校正: `m_hat = m / (1 - beta1^t)`

**示例:**

```python
import torch
w = torch.randn(4, 3, requires_grad=True)
opt = MyAdam([w], lr=0.01)
(w ** 2).sum().backward()
w_before = w.data.clone()
opt.step()
```

**测试样例格式：**

```input-schema
w | torch.Tensor | 需要更新的参数（requires_grad=True）
lr | float | 学习率
```

```output-schema
(in-place) | None | step() 直接更新 params；可读取 opt.lr / opt.m / opt.v 内部状态
```

### 知识解析

## Adam Optimizer：自适应矩估计

### 1. 提出背景

SGD 在所有参数上使用同一学习率，对于不同尺度、不同稀疏度的参数难以一视同仁：

- 稀疏特征对应的参数梯度时常为 0，但每次出现都很重要；
- 密集特征对应的参数梯度变化平滑，应使用较小步长；
- 不同层的梯度量级可相差数个数量级。

AdaGrad、RMSProp 等自适应方法通过历史梯度统计调整步长，但 AdaGrad 学习率单调衰减、RMSProp 缺少动量。Adam 结合二者，提出一阶矩 + 二阶矩 + 偏差校正的统一框架。

### 2. 核心思想

该方法由 [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) 提出。核心思想：

> 用梯度的指数滑动平均估计一阶矩（动量方向）与二阶矩（梯度幅度），用前者除以后者的平方根，得到「方向稳定、量级自适应」的更新。

这等价于把每个参数的更新方向归一化到 $\mathcal{O}(\eta)$ 量级，使学习率 $\eta$ 不再受梯度幅度影响，超参数更易迁移。

### 3. 数学定义

记当前步 $t \ge 1$，梯度 $g_t = \nabla_\theta \mathcal{L}_t$，超参数 $\beta_1, \beta_2 \in [0, 1)$，$\varepsilon > 0$：

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat m_t = \frac{m_t}{1 - \beta_1^t},\qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1} - \eta \cdot \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}$$

初始化 $m_0 = v_0 = 0$。常用超参数：$\eta = 10^{-3}$、$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\varepsilon = 10^{-8}$。

复杂度：每步对每个参数额外存储两份状态（$m, v$），共 $8P$ 字节（fp32）；FLOPs 比 SGD 多两次乘加。

### 4. 关键设计

**(1) 偏差校正的必要性。**

初始化 $m_0 = 0$ 时，$m_t = (1 - \beta_1) \sum_{k=1}^t \beta_1^{t-k} g_k$ 的权重和为 $1 - \beta_1^t$。早期 $t$ 较小，$m_t$ 的期望被低估了 $1 - \beta_1^t$ 倍。除以 $(1 - \beta_1^t)$ 得到的 $\hat m_t$ 是 $\mathbb{E}[g]$ 的无偏估计；$v_t$ 同理。

**(2) 一阶矩 vs. 二阶矩的角色。**

$m_t$ 起到动量作用，平滑梯度方向；$\sqrt{v_t}$ 起到归一化作用，把每个坐标缩放到单位量级。组合后的更新 $\hat m / \sqrt{\hat v}$ 在每一坐标上具有近似 $\pm 1$ 的范围，因此学习率 $\eta$ 直接控制实际步长。

**(3) $\beta_2 = 0.999$ 的窗口。**

有效平均窗口 $\tau_2 = 1 / (1 - \beta_2) = 1000$ 步。$\hat v$ 需要约 $1000$ 步才能稳定，这正是 LLM 训练 warmup 步数下限的来源。

**(4) $\varepsilon$ 的角色。**

防止零除，并在 $v$ 极小时把更新量限制在 $\eta / \varepsilon$ 之内。LLM 训练有时把 $\varepsilon$ 调到 $10^{-6}$ 提升数值稳定性。

### 5. 与相关方法对比

| 优化器 | 动量 | 自适应 | 偏差校正 | 状态量 |
|---|---|---|---|---|
| SGD | 否 | 否 | — | $0$ |
| SGD + Momentum | 是 | 否 | — | $P$ |
| AdaGrad | 否 | 累计平方和 | — | $P$ |
| RMSProp | 否 | EMA 二阶矩 | — | $P$ |
| Adam | 是 | EMA 二阶矩 | 是 | $2P$ |
| AdamW | 是 | EMA 二阶矩 | 是 + 解耦 WD | $2P$ |

### 6. 显存占用

参数量 $P$ 的模型，Adam 在 fp32 下需要：

$$M_\text{Adam} = M_\theta + M_g + M_m + M_v = 4P + 4P + 4P + 4P = 16P\,\text{B}$$

70B 模型即 $1.12\,\text{TB}$。这是 FSDP / ZeRO 等分片技术诞生的直接动因。

### 7. 实现要点

(1) 步数计数器 $t$ 必须每次 `step()` 自增 1，且偏差校正用 $\beta^t$ 而非 $\beta^{t-1}$；零步偏差校正会除零。

(2) $m_t$、$v_t$ 与参数同形状、同设备；初始化用 `torch.zeros_like(p)` 而非 Python 列表。

(3) 更新参数应在 `torch.no_grad()` 上下文中，否则会构造反向传播图，浪费内存并污染下一步梯度。

(4) `zero_grad()` 应清零（或置 None），但不能清空 $m, v$——它们是跨步累积的统计量。

(5) 数值上必须与 `torch.optim.Adam` 一致：梯度 $g_t$ 应使用「**应用 weight decay 之前**的原始梯度」，否则与 PyTorch 默认实现产生分歧。

(6) 在混合精度场景，$m, v$ 必须保持 fp32；bf16 状态下精度不足以承载长尾累积。

### 8. 主要扩展方向

- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)：AdamW，解耦权重衰减与梯度自适应。
- [On the Convergence of Adam and Beyond](https://arxiv.org/abs/1904.09237)：揭示 Adam 在非凸场景下的不收敛性，提出 AMSGrad。
- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235)：把 $v$ 因子化为两个一维张量，节省状态内存。
- [Lion: Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)：仅维护一份动量，状态量减半，部分场景效果可与 AdamW 相当。

Adam 是过去十年最有影响力的优化器之一，几乎所有深度学习项目的默认起点。


---

## 94. Adaptive LayerNorm Zero (adaLN-Zero)

- 难度：MEDIUM
- 分类：激活与归一化
- 链接：https://llmforge.cn/problems/adaln-zero

### 题目描述

实现 DiT（扩散变换器，ICCV 2023）中的 adaLN-Zero 条件机制。

通过对条件嵌入（时间步 + 类别标签）进行线性投影，回归出缩放（γ）、偏移（β）和门控（α）参数，用于调制经过层归一化的输入。门控参数零初始化，使得模块初始时等价于恒等映射。

**签名:** `adaln_zero(x, cond, W_ada, b_ada) -> Tensor`

**参数:**
- `x` — 输入 token (B, N, D)
- `cond` — 条件嵌入 (B, D)
- `W_ada` — 线性权重 (D, 6*D)，回归 [γ1, β1, α1, γ2, β2, α2]
- `b_ada` — 偏置 (6*D,)，实践中零初始化

**返回:** 使用第一组参数 (γ1, β1, α1) 调制后的张量 (B, N, D)

**步骤:**
1. `params = cond @ W_ada + b_ada` — 形状 (B, 6*D)
2. 沿最后一维切分为 6 块，每块大小 D：γ1, β1, α1, γ2, β2, α2
3. 手动计算 LayerNorm（无可学习仿射参数）：减均值，除以标准差
4. 调制：`out = α1.unsqueeze(1) * (γ1.unsqueeze(1) * x_norm + β1.unsqueeze(1))`
5. 返回 out

**示例:**

```python
import torch
B, N, D = 2, 16, 64
x = torch.randn(B, N, D)
cond = torch.randn(B, D)
W_ada = torch.randn(D, 6 * D) * 0.02
b_ada = torch.zeros(6 * D)
out = adaln_zero(x, cond, W_ada, b_ada)
# result shape: torch.Size([2, 16, 64])
```

**测试样例格式：**

```input-schema
x | torch.Tensor | 输入张量 x
cond | torch.Tensor | 条件向量
W_ada | torch.Tensor | 参数 W_ada
b_ada | torch.Tensor | 参数 b_ada
```

```output-schema
out | torch.Tensor | AdaLN-Zero 输出，形状 (B, S, D)；alpha·(LN(x)·γ+β)，初始 alpha=0
```

### 知识解析

## adaLN-Zero 自适应层归一化零初始化

### 1. 提出背景

条件生成模型需要把外部条件 $c$（如类别、时间步、文本嵌入）注入到主干网络中。传统做法是把 $c$ 直接拼接到输入、或通过交叉注意力引入；前者破坏 token 维度的语义，后者增加显著的计算成本。该方法由 [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)（DiT）系统化提出，在 LayerNorm 的仿射参数 $\gamma, \beta$ 上加入对条件的依赖，并引入零初始化的门控系数 $\alpha$，使模型在训练初期等价于恒等映射，逐步学习条件调制。

设 DiT 隐藏维度 $D = 1152$、条件嵌入维度 $D$，每个 Transformer block 需要 $6D$ 个调制参数（attention 与 MLP 子块各 $\gamma, \beta, \alpha$）。条件嵌入经过一个线性层即可生成这 $6D$ 个标量。

### 2. 核心思想

将 LayerNorm 的标量仿射 $\gamma, \beta \in \mathbb{R}^D$ 升级为依赖条件 $c$ 的逐 sample 仿射：

$$\gamma(c), \beta(c) = \text{Linear}_\text{ada}(c) \to \mathbb{R}^D,\mathbb{R}^D$$

再在子块输出处乘上零初始化的门控 $\alpha(c)$：

$$\text{Block}(x, c) = x + \alpha(c) \odot \text{SubLayer}\big((1 + \gamma(c))\odot \text{LN}(x) + \beta(c)\big)$$

"零初始化"指生成 $\alpha$ 的线性层权重与偏置均初始化为 $0$，使 $\alpha(c) = 0$，每个 Transformer block 初始时等价于恒等映射 $x \mapsto x$。整个网络从恒等开始训练，类似 [Fixup Initialization](https://arxiv.org/abs/1901.09321) 与 ReZero 的思想，但条件依赖让 $\alpha$ 在训练中按需"打开"。

### 3. 数学定义

对一个 DiT block，输入 $x \in \mathbb{R}^{B \times N \times D}$、条件 $c \in \mathbb{R}^{B \times D}$。线性层 $\text{Linear}_\text{ada}: \mathbb{R}^D \to \mathbb{R}^{6D}$，其权重 $W_\text{ada} \in \mathbb{R}^{D \times 6D}$、偏置 $b_\text{ada} \in \mathbb{R}^{6D}$：

$$[\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2] = c W_\text{ada} + b_\text{ada}$$

其中每个分量形状为 $(B, D)$。LayerNorm 不带可学习仿射（仿射由 $\gamma_i, \beta_i$ 显式提供）：

$$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}$$

attention 子块：

$$x' = x + \alpha_1.\text{unsqueeze}(1) \odot \text{Attn}\big((1 + \gamma_1.\text{unsqueeze}(1))\odot \text{LN}(x) + \beta_1.\text{unsqueeze}(1)\big)$$

MLP 子块同理：

$$y = x' + \alpha_2.\text{unsqueeze}(1) \odot \text{MLP}\big((1 + \gamma_2.\text{unsqueeze}(1))\odot \text{LN}(x') + \beta_2.\text{unsqueeze}(1)\big)$$

### 4. 关键设计

**(1) $\alpha$ 零初始化，块整体恒等。**

$\alpha$ 的生成层权重与偏置初始化为 0，使 $\alpha_1(c) = \alpha_2(c) = 0$。每个 block 输出退化为 $x$，整个网络（无论多深）初始等价于恒等。优化过程从恒等出发逐步偏离，避免深层堆叠引发的初始扰动累积。这与传统 LayerNorm 仿射初始化 $\gamma = 1, \beta = 0$ 形成鲜明对比，后者从"已经引入归一化"的状态开始。

**(2) $\gamma$ 用 $1 + \gamma$ 形式。**

公式写作 $(1 + \gamma)\odot \text{LN}(x)$ 而非 $\gamma \odot \text{LN}(x)$。$\gamma$ 生成层零初始化时 $1 + \gamma = 1$，归一化输出原样通过；这一约定让 $\gamma$ 表示对默认仿射的"增量"，初始恒等更易实现。

**(3) 条件嵌入共享与 block 独立的取舍。**

DiT 实践中，时间步嵌入 + 类别嵌入合并为 $c \in \mathbb{R}^D$ 在所有 block 共享。每个 block 拥有独立的 $\text{Linear}_\text{ada}$，因此调制参数因层而异。参数量增加 $L \cdot 6 D^2$（$L$ 层），对 DiT-XL 约 $28 \cdot 6 \cdot 1152^2 \approx 2.23 \times 10^8$，占总参数 $\sim 30\%$，是 adaLN-Zero 的主要预算来源。

**(4) 与 cross-attention 的对比。**

传统条件注入方式如 cross-attention 需要把 $c$ 投影为 $K, V$ 与每个 token 做注意力，复杂度 $O(N D^2)$；adaLN-Zero 仅需一次 $D \to 6D$ 投影，复杂度 $O(D^2)$，与序列长度 $N$ 无关。这一性质让 adaLN-Zero 在高分辨率图像生成中显著更高效。

### 5. 参数预算

DiT-XL/2 配置：$D = 1152$、$L = 28$。每个 block 的 $\text{Linear}_\text{ada}$ 参数量：

$$P_\text{ada} = D \cdot 6 D + 6 D = 6 \cdot 1152^2 + 6 \cdot 1152 \approx 7.97 \times 10^6$$

$28$ 个 block 共 $\sim 2.23 \times 10^8$ 参数，占 DiT-XL（$\sim 6.75 \times 10^8$）约 $33\%$。这一开销换来了对条件的强建模能力与稳定的零初始化训练。

### 6. 推理与采样

推理时 $c$ 由时间步 $t$ 与类别 $y$ 联合决定，每个采样步重新计算 $[\gamma_i, \beta_i, \alpha_i]$ 并广播到所有 token。由于 $c$ 仅依赖 batch 维度，可在采样步骤外缓存一次，对 classifier-free guidance 也只需复制两份 $c$（有条件、无条件）一次性算完。adaLN-Zero 对推理延迟的影响微乎其微，主要计算仍由自注意力主导。

### 7. 与其他条件注入方法的对比

| 方法 | 注入位置 | 复杂度 | 初始恒等 | 代表模型 |
|---|---|---|---|---|
| concat 拼接 | 输入 | $O(N D)$ | 否 | 早期 GAN |
| FiLM | 中间层 | $O(D^2)$ | 否 | StyleGAN |
| cross-attention | 每 block | $O(N L_c D)$ | 否 | Stable Diffusion |
| adaLN | 每 LN | $O(D^2)$ | 否 | StyleGAN-2 |
| adaLN-Zero | 每 LN | $O(D^2)$ | 是 | DiT |

### 8. 实现要点

(1) `Linear_ada` 的权重与偏置全部初始化为 $0$。注意是 *生成 $\alpha$ 的那一部分输出* 必须为 $0$；DiT 原代码将整个 6D 输出层初始化为 $0$，更稳妥。

(2) $\gamma, \beta, \alpha$ 形状为 $(B, D)$，与 $(B, N, D)$ 的 token 张量相乘前必须 `unsqueeze(1)` 扩展出序列维度，否则会触发广播错误或结果失真。

(3) LayerNorm 不带 `elementwise_affine`（即 PyTorch 中传入 `elementwise_affine=False`），仿射全权交给 adaLN 输出；否则会出现两套 $\gamma, \beta$ 互相干扰。

(4) 时间步 $t$ 通常先用正弦位置编码再过两层 MLP 得到 $D$ 维嵌入；类别嵌入用 nn.Embedding，二者相加得到 $c$。

(5) classifier-free guidance 训练时随机 dropout 类别嵌入，推理时同时跑有条件与无条件分支并按 $\epsilon = \epsilon_\text{cond} + s(\epsilon_\text{cond} - \epsilon_\text{uncond})$ 组合。

### 9. 主要扩展方向

- [SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers](https://arxiv.org/abs/2401.08740)：将 DiT 的 adaLN-Zero 推广到 flow matching 训练目标。
- [PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis](https://arxiv.org/abs/2310.00426)：用单一共享 adaLN-Zero 层减少参数，结合 cross-attention 引入文本条件。
- [Stable Diffusion 3: Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206)：MMDiT 结构在 adaLN-Zero 上叠加双流文本-图像 token 联合注意力。
- [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871)：adaLN-Zero 的概念前身，最早提出特征级仿射调制。


---

## 95. Activation Checkpointing

- 难度：MEDIUM
- 分类：优化与训练
- 链接：https://llmforge.cn/problems/activation-checkpointing

### 题目描述

为一系列函数实现梯度检查点。

激活检查点以计算换内存：在前向传播期间不存储所有中间激活，而是在反向传播时按需重新计算。

**签名:** `checkpoint_sequential(fns, x) -> Tensor`

**参数:**
- `fns` — 可调用对象列表，每个接受 Tensor 并返回 Tensor
- `x` — 输入张量

**返回:** 依次应用所有函数后的输出张量

**约束:**
- 前向传播期间不得存储中间激活
- 梯度必须能流回 `x`
- 输出必须与朴素顺序应用在数值上完全一致
- 使用 `torch.utils.checkpoint.checkpoint`（允许——它不是 `F.*` 或 `nn.functional.*`）

**示例:**

```python
import torch, torch.nn as nn
fns = [nn.Linear(16, 16) for _ in range(4)]
for fn in fns:
    fn.eval()
x = torch.randn(2, 16)
expected = x
for fn in fns:
    expected = fn(expected)
result = checkpoint_sequential(fns, x)
```

**测试样例格式：**

```input-schema
fns | list | 层函数列表
x | torch.Tensor | 输入张量 x
```

```output-schema
out | torch.Tensor | 依次应用 fns 后的输出张量；梯度可回传到 x
```

### 知识解析

## Activation Checkpointing：激活检查点

### 1. 提出背景

Transformer 训练的显存占用由三部分构成：

1. 参数 + 梯度 + 优化器状态：$\propto P$；
2. **激活内存**：$\propto B \cdot S \cdot L \cdot d$，其中 $L$ 为层数、$d$ 为隐藏维度；
3. 临时缓冲（attention scores 等）：$\propto B \cdot h \cdot S^2$。

对长序列、深层模型，激活内存常常是主要瓶颈。例如 $L = 32$、$S = 4096$、$d = 4096$、$B = 4$ 时，单 bf16 张量的激活就要数十 GB。

Activation Checkpointing 用**重计算换显存**：前向只保存一小部分关键张量，反向时从这些 checkpoint 出发重新前向得到中间激活，然后做反向。

### 2. 核心思想

该方法由 [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) 提出。其核心思想用一句话表达：

> 把网络切成若干段，每段只保存输入；反向传播到该段时，先前向重算得到段内激活，再做反向。

这意味着段内的中间张量在前向完成后立即释放，只在反向短暂存在。代价是每个 checkpoint 段在训练中要被前向两次。

### 3. 数学定义

记模型由 $N$ 段子函数组成 $f_1, f_2, \dots, f_N$，输入为 $x_0$。普通前向：

$$x_i = f_i(x_{i-1}),\quad i = 1, \dots, N$$

所有 $\{x_i\}$ 必须保留以供反向。激活内存为 $\sum_i |x_i|$。

激活检查点版本：只保留 $\{x_0, x_1, \dots, x_N\}$ 的「分界点」（segment boundaries）；反向到达 $f_i$ 时重新执行 $x_i = f_i(x_{i-1})$ 得到段内中间张量，再做局部反向得到 $\partial \mathcal{L} / \partial x_{i-1}$。

若把每个段切得更细（每层一个段），则激活内存从 $O(N)$ 降至 $O(1)$，但前向总计算翻倍。Chen 等人提出每 $\sqrt N$ 步设一个 checkpoint，激活内存为 $O(\sqrt N)$，额外计算约 $33\%$。

### 4. 关键设计

**(1) Checkpoint 段的选择。**

Transformer 自然以 block 为段：每个 transformer block 作为一个 checkpoint 单元，反向时重算该 block 内的 LayerNorm、attention、FFN。

**(2) 与 dropout / 随机源的兼容。**

前向被执行两次，必须保证两次产生相同的随机数（dropout mask、stochastic depth），否则反向梯度与前向输出不一致。PyTorch 的 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` 通过保存 RNG 状态保证一致性。

**(3) `use_reentrant=False` 的意义。**

旧版 `use_reentrant=True` 采用 autograd 的 reentrant 后向；它要求输入是 `Tensor`、不支持复杂控制流。`use_reentrant=False` 使用 SavedTensorHook 机制，更通用且与 FSDP 协同更稳定，是当前推荐选择。

**(4) 不参与梯度的算子可省略。**

如果某段不含可训练参数（如纯 reshape、permute），保存其输入并不带来计算节省，反而引入重算开销；这类段不应被 checkpoint。

### 5. 显存与时间收益

以 $L = 32$ 层 Transformer、每层激活 $A$ 字节为例：

- 无 checkpoint：激活 $L A = 32 A$；
- 逐 block checkpoint：激活 $A$（仅当前正在重算的 block） + $L \cdot |x_i|$（段边界）；
- 训练时间约增加 $33\%$（重算前向占额外计算）。

配合 FlashAttention 等已优化 attention 算子，重算成本进一步降低，许多场景下时间增加不到 $20\%$。

### 6. 与相关方法对比

| 方法 | 激活内存 | 额外计算 | 适用粒度 |
|---|---|---|---|
| 无 checkpoint | $O(L)$ | $0$ | — |
| Sub-linear ($\sqrt L$ 段) | $O(\sqrt L)$ | $\approx 33\%$ | 大模型默认 |
| Per-layer checkpoint | $O(1)$ | $\approx 100\%$ | 极致省显存 |
| Selective Recompute | 仅重算昂贵激活 | $\sim 10\%$ | Megatron-LM |

### 7. 实现要点

(1) `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` 是当前推荐接口；输入需是 `Tensor`，函数返回 `Tensor` 或 `Tuple[Tensor]`。

(2) Checkpoint 内的模块若包含 BatchNorm，其 `running_mean` / `running_var` 会被前向更新两次；应改用 LayerNorm 或在 BN 层外切段。

(3) 与 FSDP 联用时，FSDP 在反向需要重新 all-gather 参数；与 checkpointing 的重算前向时机吻合，可减少额外通信。

(4) 不要在 checkpoint 函数中包含 `requires_grad=False` 的输入与可训练参数混合的副作用操作；推荐函数纯净，仅做张量运算。

(5) 输出必须与不使用 checkpoint 的逐层应用在数值上一致；唯一差异来源是随机源管理，使用 `use_reentrant=False` 即可保证一致。

### 8. 主要扩展方向

- [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)：奠基论文，提出 $O(\sqrt N)$ 段策略。
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)：Megatron 提出 Selective Activation Recomputation，仅重算 attention，时间开销 $<5\%$。
- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)：在流水并行中结合 checkpointing，使每个 stage 的激活内存可控。

Activation Checkpointing 是 LLM 训练显存优化的关键工具，与 FSDP、Mixed Precision 一同构成现代大模型训练的基础设施。


---

