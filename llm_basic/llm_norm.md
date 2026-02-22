# LLM常用归一化（Norm）方法详解

在大语言模型（LLM）中，归一化（Normalization, Norm）方法是提升训练稳定性、加速收敛、改善泛化能力的关键技术。以下详细介绍几种常见的Norm方法，包括其数学公式（用LaTeX格式展示）及原理讲解。

---

## 1. Batch Normalization（批归一化）

**公式：**

$$
\mu_B = \frac{1}{m} \sum_{i=1}^m x_i \\
\sigma_B^2 = \frac{1}{m} \sum_{i=1}^m (x_i - \mu_B)^2 \\
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} \\
y_i = \gamma \hat{x}_i + \beta
$$

- $x_i$：第$i$个样本的输入。
- $m$：一个batch的样本数。
- $\mu_B$、$\sigma_B^2$：当前batch的均值和方差。
- $\gamma$、$\beta$：可学习的缩放和平移参数。
- $\epsilon$：防止除零的小常数。

**原理与作用：**

- 通过对每个batch的特征归一化，缓解了内部协变量偏移（Internal Covariate Shift）问题。
- 适用于卷积网络和全连接网络，但在LLM中较少使用，因为Transformer结构对序列长度和batch size敏感。

**例子:BatchNorm用于图像**

**输入形状**
(B, C, H, W)

**归一化方式**
- 对每个 channel 单独归一化
- 统计维度：(B, H, W)

**特点**
- 跨样本、跨空间
- 不跨 channel
- 依赖 batch size
- 非常适合 CNN / 图像任务
---

## 2. Layer Normalization（层归一化）

**公式：**

$$
\mu = \frac{1}{H} \sum_{j=1}^H x_j \\
\sigma^2 = \frac{1}{H} \sum_{j=1}^H (x_j - \mu)^2 \\
\hat{x}_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} \\
y_j = \gamma \hat{x}_j + \beta
$$

- $H$：特征维度数。
- $x_j$：第$j$个特征。

**原理与作用：**

- 对每个样本的所有特征做归一化，独立于batch。
- 在Transformer和LLM中广泛应用，能有效提升训练稳定性。
- 不受batch size影响，适合NLP任务。


**LayerNorm（用于序列 / Transformer）**

**输入形状**
(B, S, H, D)

**归一化方式**
- 对单个 token 的特征维度归一化
- 统计维度： (H, D)



**特点**
- 不跨样本、不跨 token
- 不依赖 batch size
- 训练 / 推理一致
- 适合 Transformer / 序列建模

---

## 3. RMSNorm（Root Mean Square Layer Normalization）

**公式：**

$$
\text{RMS}(x) = \sqrt{\frac{1}{H} \sum_{j=1}^H x_j^2} \\
\hat{x}_j = \frac{x_j}{\text{RMS}(x) + \epsilon} \\
y_j = \gamma \hat{x}_j
$$

- 省略了均值项，仅用平方均值根归一化。
- $\gamma$为可学习参数。

**原理与作用：**

- 计算更高效，参数更少。
- 在部分LLM（如LLaMA）中被采用。
- 实验表明，RMSNorm在大模型上表现与LayerNorm相当甚至更优。

---

## 4. Group Normalization（组归一化）

**公式：**

$$
\mu_g = \frac{1}{m} \sum_{i=1}^m x_i \\
\sigma_g^2 = \frac{1}{m} \sum_{i=1}^m (x_i - \mu_g)^2 \\
\hat{x}_i = \frac{x_i - \mu_g}{\sqrt{\sigma_g^2 + \epsilon}} \\
y_i = \gamma \hat{x}_i + \beta
$$

- 将特征分为若干组，每组独立归一化。

**原理与作用：**

- 兼顾BatchNorm和LayerNorm的优点。
- 在小batch或特定结构下有优势，但在LLM中应用较少。

---

## 5. 其他归一化方法

- **Instance Normalization**：对每个样本、每个通道独立归一化，常用于风格迁移等任务。
- **NoNorm**：直接去除归一化层，部分研究发现大模型在特定条件下也能收敛。


## 6. Pre-Norm 与 Post-Norm 详解

在 Transformer 等模型中，LayerNorm 的放置位置影响训练稳定性与收敛速度，主要有 **Post-Norm**（后置归一化）与 **Pre-Norm**（前置归一化）。

### Post-Norm（后置归一化）
**结构**：先子层（注意力或前馈），再 LayerNorm  
\[
\begin{aligned}
\mathbf{h}_1 &= \mathrm{LayerNorm}(\mathbf{x} + \mathrm{Attention}(\mathbf{x})) \\
\mathbf{h}_2 &= \mathrm{LayerNorm}(\mathbf{h}_1 + \mathrm{FFN}(\mathbf{h}_1))
\end{aligned}
\]
- 优点：原始 Transformer 采用，分析成熟。  
- 缺点：深层梯度不稳，常需学习率 warmup，层数加深性能下降。

### Pre-Norm（前置归一化）
**结构**：先 LayerNorm，再送入子层，残差加在子层输出上  
\[
\begin{aligned}
\mathbf{h}_1 &= \mathbf{x} + \mathrm{Attention}(\mathrm{LayerNorm}(\mathbf{x})) \\
\mathbf{h}_2 &= \mathbf{h}_1 + \mathrm{FFN}(\mathrm{LayerNorm}(\mathbf{h}_1))
\end{aligned}
\]
- 优点：梯度更稳定，适合深层；通常无需 warmup；收敛更快、对超参更鲁棒。  
- 缺点：部分任务最终性能略低，但可通过调参弥补。

### 对比
| 特性 | Post-Norm | Pre-Norm |
| --- | --- | --- |
| 归一化位置 | 子层之后 | 子层之前 |
| 残差形式 | \(x + \mathrm{Sublayer}(x)\) → LN | \(x + \mathrm{Sublayer}(\mathrm{LN}(x))\) |
| 训练稳定性 | 较差（常需 warmup） | 较好 |
| 深层扩展性 | 差 | 优 |
| 常见应用 | 原始 Transformer | GPT-2/3, T5，多数现代 LLM |


---

## 总结

- **LayerNorm** 是Transformer和LLM的主流选择，因其对序列建模友好。
- **RMSNorm** 作为轻量替代方案，逐渐被大模型采用。
- 选择Norm方法需结合模型结构、任务和硬件环境。
- 实践建议：现代 LLM 普遍采用 **Pre-Norm** 以提升稳定性与可扩展性。

---

参考文献：

- [Layer Normalization, Ba et al. 2016](https://arxiv.org/abs/1607.06450)
- [RMSNorm: Root Mean Square Layer Normalization, Zhang & Sennrich 2019](https://arxiv.org/abs/1910.07467)
- [Group Normalization, Wu & He 2018](https://arxiv.org/abs/1803.08494)
