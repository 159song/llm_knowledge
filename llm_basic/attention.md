# 常用 Attention 机制公式

## 1. Scaled Dot-Product Attention

$$
ext{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

- $Q$：查询（Query）矩阵
- $K$：键（Key）矩阵
- $V$：值（Value）矩阵
- $d_k$：键的维度



- **向量点积 (Dot Product, DP) 与线性变换 (Linear Transformation, LT)**: 衡量相关性。线性变换 (Linear Transformation, LT) 使同一词在 查询向量 (Query, Q) 与 键向量 (Key, K) 呈现不同面向。查询向量 (Query, Q) 是"我在找什么"，键向量 (Key, K) 是"我能提供什么"。如同用问题匹配字典词条标题，这是模糊匹配，每个词条匹配程度不同。

- **缩放因子 (Scaling Factor, SF)**: 点积 (Dot Product, DP) 除以 $\sqrt{d_k}$。当 维度 (Dimension, Dim) $d_k$ 很大时，点积 (Dot Product, DP) 数值范围过大，导致下一步 软最大化 (Softmax, SM) 出现严重数值极端化。

- **缩放与软最大化关系 (Scaling-Softmax Relation, SSR)**: 不矛盾。缩放控制输入绝对范围，让 软最大化 (Softmax, SM) 工作在合理区间；软最大化 (Softmax, SM) 的放大效应是在该区间内做差异化。若不缩放，输入动辄几百上千，软最大化 (Softmax, SM) 几乎退化为 硬最大化 (Argmax, AM)，失去"注意力分配"意义。

- **值向量意义 (Value Meaning, VM)**: 解耦匹配特征与信息内容。查询向量 (Query, Q) 是问题，键向量 (Key, K) 是词条标题，值向量 (Value, V) 是词条内容。"苹果"作为 键向量 (Key, K) 时展现"名词/事物"来和"它"匹配；但匹配成功后，"它"真正需要的 值向量 (Value, V) 可能是"一种可以吃的水果"这一层语义。若用同一组参数同时做匹配和传递信息，目标会互相干扰。

- **加权求和 (Weighted Sum, WS)**: 公式：输出 = $\sum$ 权重 $\times$ 值向量 (Value, V)。"它很好吃"示例：假设"它"的注意力权重：苹果 0.70 | 它 0.10 | 很 0.05 | 好吃 0.15，则输出 = $0.70 \times V_{苹果} + 0.10 \times V_{它} + 0.05 \times V_{很} + 0.15 \times V_{好吃}$。结果主要继承"苹果"语义，同时带一点"好吃"信息。表示融合了整个句子相关内容，权重根据输入实时计算，动态变化。

- **层级差异 (Layer Differences, LD)**: 浅层 (Shallow Layer, SL) 靠近输入，关注局部（当前词附近）及高频功能词（"的""了""是"），做基础语法和短语结构识别；中层 (Middle Layer, ML) 出现有趣模式，有些 头 (Head, H) 追踪指代关系（如"它"聚焦"苹果"），有些关注动宾关系，有些展现类似"句法树"结构，与依存关系高度吻合；深层 (Deep Layer, DL) 更分散抽象，在大范围做信息整合与高层语义推理。

- **多头注意力机制 (Multi-Head Attention, MHA)**: 单次 注意力机制 (Attention, Attn) 仅建模一种关系。"它"和"苹果"的指代关系、"吃"和"苹果"的动宾关系、"后来"和上半句的时序关系，难以用一组 查询向量 (Query, Q)/键向量 (Key, K)/值向量 (Value, V) 参数同时捕捉。多头设计让模型在不同 子空间 (Subspace, Sub) 学习不同类型关系，每个 头 (Head, H) 专注一种模式。若参数集中为一个大 头 (Head, H)，虽理论表达能力更强，但实际会因关系间干扰而难学习清晰模式。
### Python 示例

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V):
    """
    Q, K, V: [batch, seq_len, head_dim]
    """
    d_k = Q.size(-1)
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / d_k ** 0.5
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output
```

## 2. Multi-Head Attention

$$
ext{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O
$$

$$
ext{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

- $W_i^Q, W_i^K, W_i^V, W^O$：可学习参数矩阵
- $h$：头数

### Python 示例

```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = torch.nn.Linear(embed_dim, embed_dim)
        self.k_proj = torch.nn.Linear(embed_dim, embed_dim)
        self.v_proj = torch.nn.Linear(embed_dim, embed_dim)
        self.out_proj = torch.nn.Linear(embed_dim, embed_dim)

    def forward(self, Q, K, V):
        B, N, _ = Q.shape
        q = self.q_proj(Q).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(K).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(V).view(B, N, self.num_heads, self.head_dim)
        attn = scaled_dot_product_attention(q, k, v)
        attn = attn.reshape(B, N, -1)
        return self.out_proj(attn)
```

## 3. Additive Attention（Bahdanau Attention）

$$
ext{score}(q, k) = v^T \tanh(W_1 q + W_2 k)
$$

$$
\alpha_i = \frac{\exp(\text{score}(q, k_i))}{\sum_j \exp(\text{score}(q, k_j))}
$$

$$
ext{Attention}(q, K, V) = \sum_i \alpha_i v_i
$$

- $q$：查询向量
- $k_i$：第 $i$ 个键向量
- $v_i$：第 $i$ 个值向量
- $W_1, W_2, v$：可学习参数

### Python 示例

```python
class AdditiveAttention(torch.nn.Module):
    def __init__(self, query_dim, key_dim, attn_dim):
        super().__init__()
        self.W1 = torch.nn.Linear(query_dim, attn_dim)
        self.W2 = torch.nn.Linear(key_dim, attn_dim)
        self.v = torch.nn.Linear(attn_dim, 1, bias=False)

    def forward(self, q, K, V):
        # q: [batch, query_dim], K: [batch, seq_len, key_dim], V: [batch, seq_len, value_dim]
        q_exp = self.W1(q).unsqueeze(1)  # [batch, 1, attn_dim]
        k_exp = self.W2(K)               # [batch, seq_len, attn_dim]
        scores = self.v(torch.tanh(q_exp + k_exp)).squeeze(-1)  # [batch, seq_len]
        attn_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attn_weights.unsqueeze(1), V).squeeze(1)
        return output
```

## 4. Self-Attention（自注意力）

自注意力是指 $Q=K=V=X$，即输入自身作为查询、键和值。

$$
ext{SelfAttention}(X) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

### Python 示例

```python
def self_attention(X):
    return scaled_dot_product_attention(X, X, X)
```

### Q / K / V 的含义与来源

在 Transformer 中，输入向量 $X$ 通过三组不同的线性映射得到：

\[
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
\]

- **Q（Query）**：表示“我想找什么信息”
- **K（Key）**：表示“我拥有什么信息特征”
- **V（Value）**：表示“真正被加权聚合的信息内容”

这种拆分使模型可以在不同子空间中学习“匹配规则”和“信息内容”。

---

### 为什么要引入 QKV（而不是直接用 X）

如果直接用同一个向量同时做匹配和信息聚合：

- 匹配关系（相似度）与内容表达强耦合
- 表达能力受限，注意力模式单一

通过 Q / K / V：

- **QK** 专注于“相关性建模”
- **V** 专注于“信息表达”
- 多头注意力可以在不同子空间学习不同关注模式

---

### Scaling（$\sqrt{d_k}$）的数学原因

假设：

- $Q_i, K_i$ 独立同分布，均值为 0，方差为 1(在进入attention前经过layernorm, 均值0方差1是合理假设)

则点积：
\[
Q \cdot K = \sum_{i=1}^{d_k} Q_i K_i
\]

其数学性质为：

- 期望：$E[Q \cdot K] = 0$
- 方差：$\text{Var}(Q \cdot K) = d_k$

随着维度 $d_k$ 增大：

- 点积分布方差线性增大
- 数值幅度变大，进入 Softmax 的极端区间

Scaling 的作用：

$$
\frac{QK^\top}{\sqrt{d_k}} \Rightarrow \text{Var} \approx 1
$$

从而稳定训练过程。
即:Q 和 K 每一维近似零均值、单位方差，点积是$d_k$个独立乘积之和，期望为 0、方差线性增长为 $d_k$，所以要除以 $\sqrt{d_k}$,来稳定 Softmax 的输入尺度

---

### 不进行 Scaling 的后果

若不除以 $\sqrt{d_k}$：

- Softmax 输入值过大
- Softmax 输出趋于 one-hot（极化）
- 大多数位置梯度接近 0

结果：

- 梯度消失
- 训练不稳定
- 深层网络中问题更严重

---

### Softmax 极化（Softmax Polarization）

Softmax 极化指输入数值差距过大时：

\[
\text{Softmax}(z_i) \approx
\begin{cases}
1 & i = \arg\max z \\
0 & \text{else}
\end{cases}
\]

影响包括：

- 注意力过度集中在少数 token
- 忽略其他潜在相关信息
- 模型泛化能力下降（overfitting to noise）
- 初始阶段训练困难，对随机初始化敏感

---

### Scaling + Softmax 的综合效果

Scaling 的核心目标不是“数值缩放”，而是：

- 控制注意力分布的熵
- 保证 Softmax 工作在“可学习区间”
- 维持合理梯度大小，提升收敛稳定性

这是 Transformer 能够稳定扩展到高维与深层结构的关键设计之一。

## 5. Masked Attention（掩码注意力）

用于自回归模型，防止信息泄漏：

$$
ext{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

### Python 示例

```python
def masked_attention(Q, K, V, mask):
    d_k = Q.size(-1)
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / d_k ** 0.5
    attn_scores = attn_scores + mask  # mask: [batch, seq_len, seq_len], 填充无效位置为 -1e9 或 -inf
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output
```

如需更多公式或推导可补充。

## 6. Grouped-Query Attention（GQA）

Grouped-Query Attention（GQA）是 Multi-Head Attention（多头注意力，MHA）的一种变体，其核心思想是：多个 Query 头共享同一组 Key / Value，从而在保持表达能力的同时显著降低显存与计算开销。设输入为 $\mathbf{X}\in\mathbb{R}^{T\times d_{\text{model}}}$，线性映射后得到

### 数学公式

$$
\mathbf{Q} = \mathbf{X}W_Q,\quad 
\mathbf{K} = \mathbf{X}W_K,\quad
\mathbf{V} = \mathbf{X}W_V
$$

其中 Query 被划分为 $H_q$ 个头，而 Key / Value 仅划分为 $H_{kv}$ 个头，且 $H_q \ge H_{kv}$。定义分组大小为

$$
g = \frac{H_q}{H_{kv}}
$$

对于第 $i$ 个 Query 头，其对应的 Key / Value 头索引为

$$
j = \left\lfloor \frac{i}{g} \right\rfloor
$$

则第 $i$ 个注意力头的计算形式为

$$
\text{head}_i
= \text{Softmax}\!\left(
\frac{\mathbf{Q}_i \mathbf{K}_j^\top}{\sqrt{d_k}}
\right)\mathbf{V}_j
$$

最终，所有 Query 头的输出进行拼接并线性映射：

$$
\text{GQA}(\mathbf{X})
= \text{Concat}(\text{head}_0,\ldots,\text{head}_{H_q-1})W_O
$$

当 $H_q = H_{kv}$ 时，GQA 退化为标准的 Multi-Head Attention；当 $H_{kv}=1$ 时，GQA 退化为 Multi-Query Attention（多查询注意力，MQA）。GQA 在推理阶段显著减少 KV cache 的大小，是现代大模型（如 LLaMA、Qwen 等）中的主流注意力设计之一。

---

### Python 示例

```python
import torch
import torch.nn.functional as F

def grouped_query_attention(Q, K, V, num_query_heads, num_kv_heads):
    """
    Q: [batch, seq_len, num_query_heads, head_dim]
    K, V: [batch, seq_len, num_kv_heads, head_dim]
    """
    batch, seq_len, _, head_dim = Q.shape
    group_size = num_query_heads // num_kv_heads
    # 将 K,V 扩展到与 Q 头数一致
    K_expanded = K.repeat_interleave(group_size, dim=2)
    V_expanded = V.repeat_interleave(group_size, dim=2)
    # 计算注意力分数
    attn_scores = torch.einsum('bqnh,bknh->bqnk', Q, K_expanded) / head_dim ** 0.5
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.einsum('bqnk,bknh->bqnh', attn_weights, V_expanded)
    return output
```

---

## 7. Flash Attention 详解（原理 + 数学 + 工程视角）

### 7.1 标准 Attention主要瓶颈

- **显存复杂度 O(N²)**
  - 需要显式构造并存储 `QK^T` 和 `Softmax(QK^T)`
- **访存成本极高**
  - Attention Matrix 太大，频繁访问 HBM
- **计算与访存未融合**
  - softmax、matmul 分多 kernel 执行，GPU 利用率低

> 实际上 **Attention 不是算不动，是存不下 + 读得慢**

---

### 7.2 Flash Attention 的核心思想（一句话）

> **不存 Attention Matrix，按块算 softmax，一边算一边归一化**

---

### 7.4 Flash Attention 的三大关键技术

#### 7.4.1 Block-wise Attention（分块计算）

- 将序列长度 N 拆成 block（如 128 × 128）
- 每次只处理一个 `Q_block × K_block`
- 中间结果不落 HBM，只放在 **SRAM / Register**

---

### 7.4.2 Online Softmax

#### 背景与动机

在 Attention 计算中，Softmax 的输入通常为一整行 score：

$$
s_j = \frac{q k_j^\top}{\sqrt{d}}
$$

传统 Softmax 的计算需要：

1. 先遍历一次求全局最大值（用于数值稳定）
2. 再遍历一次计算指数和
3. 通常还需要显式存储完整的 attention score 矩阵

这在长序列场景下会带来 **高内存占用和带宽瓶颈**，是 FlashAttention 的主要性能瓶颈之一。

---

#### Online Softmax 的核心思想

Online Softmax 是一种 **流式（Streaming）Softmax 算法**：

- 不需要提前知道全局最大值和归一化因子
- 在单次遍历中逐步更新 Softmax 所需的统计量
- 可以边计算 score，边完成归一化与加权求和

---

#### 数学定义

给定一组输入：

$$
x_1, x_2, \dots, x_n
$$

Softmax 定义为：

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^n e^{x_j}}
$$

---

#### Online Softmax 的递推形式

初始化：

$$
m_0 = -\infty,\quad l_0 = 0
$$

其中：

- $m_t$：前 $t$ 个元素的最大值（running max）
- $l_t$：前 $t$ 个元素的归一化因子（running sum）

---

#### 第 $t$ 个元素的更新步骤

**1. 更新最大值**

$$
m_t = \max(m_{t-1}, x_t)
$$

**2. 更新归一化因子**

## 1. 核心恒等变换

归一化因子递推关系的推导，基于如下指数求和项的恒等变换：

$$
\sum_{i=1}^{t} e^{x_i - m_t} = e^{m_{t-1} - m_t} \cdot \sum_{i=1}^{t-1} e^{x_i - m_{t-1}} + e^{x_t - m_t}
$$

**变换逻辑解析**：

- 等式左侧：$t$ 项指数和，所有项的指数基准统一为 $m_t$。
- 等式右侧第一项：针对前 $t-1$ 项，将指数基准从原有的 $m_{t-1}$ 转换为 $m_t$，转换系数为 $e^{m_{t-1} - m_t}$，以此保证求和项的等价性。
- 等式右侧第二项：新增的第 $t$ 项，直接以 $m_t$ 为指数基准，无需额外转换。

## 2. 归一化因子的递推公式

### 2.1 归一化因子定义

定义归一化因子 $l_t$ 为 $t$ 项指数和的结果，即：

$$
l_t = \sum_{i=1}^{t} e^{x_i - m_t}
$$

同理，前 $t-1$ 项的归一化因子 $l_{t-1}$ 定义为：

$$
l_{t-1} = \sum_{i=1}^{t-1} e^{x_i - m_{t-1}}
$$

### 2.2 最终递推公式

将 $l_t$ 与 $l_{t-1}$ 的定义代入上述恒等变换式，可直接得到归一化因子的递推公式：

$$
l_t = l_{t-1} \cdot e^{m_{t-1} - m_t} + e^{x_t - m_t}
$$

---

#### 最终 Softmax 结果

在遍历结束后，有：

$$
\text{softmax}(x_i) = \frac{e^{x_i - m_n}}{l_n}
$$

该结果在数学上与标准 Softmax **完全等价**。

---

#### Online Softmax 在 Attention 中的应用

Attention 输出定义为：

$$
\text{Attn}(q) = \sum_j \text{softmax}(s_j)\, v_j
$$

Online Softmax 可在计算 score 的同时维护输出：

$$
o_t =
\frac{
e^{m_{t-1}-m_t} \cdot l_{t-1} \cdot o_{t-1}
+
e^{s_t - m_t} \cdot v_t
}{
l_t
}
$$

其中：

- $o_t$：当前累计的 attention 输出
- 不需要显式存储全部 score 或 attention matrix

---

#### 核心优势总结

- 单次遍历完成 Softmax 计算
- 始终数值稳定（避免指数溢出）
- 内存复杂度从 $O(n^2)$ 降至 $O(n)$
- 是 FlashAttention 实现高效 Attention 的关键基础

---

#### 7.4.3 Kernel Fusion（算子融合）

- QK matmul
- softmax
- 与 V 的 matmul

👉 **一次 kernel 完成**

**结果**

- 减少 kernel launch
- 减少 HBM 读写
- GPU 利用率显著提升

---

### 7.4.4 显存与复杂度对比

| 方法            | 显存复杂度 | 计算复杂度 |
| --------------- | ---------- | ---------- |
| 标准 Attention  | O(N²)     | O(N²)     |
| Flash Attention | O(N)       | O(N²)     |

> Flash Attention **不省算力，省显存和访存**

---

### 7.5 Flash Attention 的完整计算流程

1. 将 Q、K、V 分块
2. 对每个 Q-block：
   - 依次遍历所有 K/V-block
   - 计算 `QK^T`
   - 更新 running max / sum
   - 累积 `softmax(QK^T)V`
3. 最后用全局 `sum` 归一化输出

---

### 7.6 总结

> Flash Attention 的本质是：
> **通过 block-wise + online softmax + kernel fusion，避免显式构造 attention matrix，把 attention 从 memory-bound 变成 compute-bound，从而在不改变数学结果的前提下大幅降低显存和加速计算。**
