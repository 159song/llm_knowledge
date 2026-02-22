# 反向传播中的激活保存与 Transformer 显存开销分析

---

## 一、Transformer Block 的显存开销组成

假设一个 Transformer block 含有 $N$ 个参数，使用 `float32` 精度（4 bytes）。

### 1. 显存主要组成
| 部分 | 说明 | 显存 |
|----|----|----|
| 参数本身 | Model Parameters | $m_{\text{param}} = 4N$ |
| 优化器状态 | Adam 的一阶、二阶动量 | $m_{\text{optim}} = 8N$ |
| 梯度 | Gradients | $m_{\text{grad}} = 4N$ |

➡️ **单个参数总显存：**
$$
4 + 8 + 4 = 16 \text{ bytes}
$$

---

## 二、激活（Activation）显存占用分析

### 1. 影响因素
激活显存主要取决于：
- 批量大小 $b$
- 序列长度 $s$
- 隐藏维度 $d_m$
- 注意力头数 $n_h$
- 是否使用 Flash Attention

### 2. 单个 Transformer Block 的激活显存近似公式
$$
m_{\text{act}} = \alpha \, b \, d_m \, s + \beta \, b \, n_h \, s^2
$$

其中：
- $\alpha$：线性项系数（MLP、QKV、投影等）
- $\beta$：二次项系数（Attention Score Matrix）
- $d_h = \frac{d_m}{n_h}$

---

## 三、激活显存的两部分来源

### 1. 线性项 $\alpha b d_m s$
来自以下张量：
- $(b, s, d_m)$
- $(b, s, 4d_m)$（MLP）
- $(b, n_h, s, d_h)$（QKV）

➡️ 与序列长度 **线性增长**

---

### 2. 二次项 $\beta b n_h s^2$
来自注意力分数矩阵：
- $(b, n_h, s, s)$

➡️ 与序列长度 **平方增长**，是长序列的显存瓶颈

---

## 四、Flash Attention 的关键作用

### 1. 系数取值对比
- **标准 Transformer block**：
  - $\alpha \approx 34$
  - $\beta \approx 5$
- **Flash Attention / PyTorch `scaled_dot_product_attention`**：
  - $\beta = 0$

### 2. 结论
- Flash Attention：
  - 消除 $s^2$ 级显存
  - 同时提升计算效率
- **长序列训练强烈推荐使用 Flash Attention**

---

## 五、激活显存 vs 非激活显存的比例分析

### 1. 参数规模近似
$$
N \approx 12 d_m^2
$$

### 2. 非激活显存（参数 + 梯度 + 优化器）
$$
m_{\text{others}} \approx 196 d_m^2
$$



## 六、整体结论

- **小模型 + 长序列**：激活显存是第一瓶颈
- **大模型 + 短序列**：参数与优化器状态主导显存
- 长上下文建模的核心优化方向：
  - Flash Attention
  - Activation Checkpointing
  - Sequence Parallelism
  - Ring / Block-wise Attention

👉 训练大模型时，**优化激活显存往往比减少参数更重要**。