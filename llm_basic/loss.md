# 交叉熵（Cross-Entropy）完整理解笔记

## 一、交叉熵的本质（信息论视角）

### 1. 什么是交叉熵

交叉熵衡量两个概率分布之间的差异：

$$
H(p, q) = -\sum_x p(x)\log q(x)
$$

- \(p(x)\)：真实分布  
- \(q(x)\)：模型预测分布  

当 \(q\) 越接近 \(p\)，交叉熵就越小；反之则越大。

---

### 2. 信息熵（Entropy）

信息熵表示随机变量的最小平均编码长度：

$$
H(p) = -\sum_x p(x)\log p(x)
$$

示例真实分布：

| 事件 | 概率 |
| --- | --- |
| A | 0.5 |
| B | 0.25 |
| C | 0.25 |

对应的熵为：

$$
H = -\left(
0.5\log0.5 +
0.25\log0.25 +
0.25\log0.25
\right)
$$

---

### 3. 交叉熵：用错误分布编码的代价

若真实分布是 \(p\)，但你使用错误的分布 \(q\) 来编码：

$$
H(p, q) = -\sum_x p(x)\log q(x)
$$

示例：

真实分布：
- A: 0.5  
- B: 0.25  
- C: 0.25  

错误估计分布：
- A: 0.34  
- B: 0.33  
- C: 0.33  

交叉熵为：

$$
H(p,q) =
-\left(
0.5 \log 0.34 +
0.25 \log 0.33 +
0.25 \log 0.33
\right)
$$

结论：

$$
H(p, q) > H(p)
$$

使用错误概率编码真实事件 → 需要更多比特 → 与机器学习中“惩罚错误预测”完全一致。

---

## 二、交叉熵、KL 散度与熵的关系

交叉熵可分解为：

$$
H(p, q) = H(p) + D_{\mathrm{KL}}(p\|q)
$$

其中：

- \(H(p)\)：真实分布的熵  
- \(D_{\mathrm{KL}}(p\|q)\)：分布差异  

由于 \(H(p)\) 与模型参数无关：

> **最小化交叉熵 ⇔ 最小化 KL 散度**

---

## 三、交叉熵在机器学习中的形式

### 1. 二分类（Binary Cross Entropy）

标签 \(y \in \{0,1\}\)，预测正类概率为 \(p\)：

$$
\mathrm{BCE} = -[y\log p + (1-y)\log(1-p)]
$$

---

### 2. 多分类（Softmax + One-hot）

- 真实标签：one-hot 向量 \(y_j\)  
- 预测概率：\(p_j\)

交叉熵损失：

$$
\mathrm{Loss} = -\sum_{j=1}^C y_j \log p_j
$$

由于 one-hot 的性质，只有真实类别对应的那一项有效。

**特点**
- 非负性:交叉熵损失总是非负的,当预测概率分布与真实分布完全一致时,损失为0。
- 不对称性:当预测概率偏离真实标签时,损失会显著增加,尤其是当预测概率接近0时,而真实标签为1时,损失趋向无穷大。
- 与softmax结合:在多分类任务中,交叉熵损失常与softmax激活函数结合使用,softmax将模型输出转化为概率分布
---

## 四、从最大似然估计（MLE）推导交叉熵

### 1. Softmax 分类模型

$$
p_\theta(y=j\mid x) = \frac{e^{z_j}}{\sum_k e^{z_k}}
$$

---

### 2. 最大似然目标（MLE）

最大化似然：

$$
\max_\theta \prod_{i=1}^N p_\theta(y_i\mid x_i)
$$

取对数：

$$
\max_\theta \sum_{i=1}^N \log p_\theta(y_i\mid x_i)
$$

等价于最小化负对数似然：

$$
\min_\theta -\sum_{i=1}^N \log p_\theta(y_i\mid x_i)
$$

---

### 3. 与交叉熵的完全一致性

若标签为 one-hot：

$$
p(y_i=j)=y_{i,j}
$$

负 log-likelihood：

$$
-\log p_\theta(y_i\mid x_i)
= -\sum_{j=1}^C y_{i,j}\log p_{i,j}
$$

整体损失：

$$
\mathrm{Loss}=
-\sum_{i=1}^N \sum_{j=1}^C y_{i,j}\log p_{i,j}
$$

结论：

> **交叉熵损失是由最大似然估计严格推导得到的，而非经验设定。**

---

## 五、为什么交叉熵比 MSE 更适合分类？

- 正确且自信 → Loss 很小  
- 错误但自信 → Loss 极大（强惩罚）  
- 梯度信号强、收敛更快  
- 与统计学中的 MLE 完全一致  

---

## 六、大模型训练中的 Loss 计算流程（SFT）

### 1. SFT 的核心思想

在监督微调（SFT）阶段：

- Prompt 是给定条件  
- Completion 是学习目标  

> **只对 Completion 部分计算 Loss，忽略 Prompt 部分**

---

### 2. Logits 与 Labels 对齐

- 每个位置输出一个 Logits 向量（形状 `[1, vocab_size]`）
- 每个位置对应一个目标 Token（Label）
- 本质仍是**下一个 Token 预测任务**

示例：
- Position 1  
  - Logits：模型看到 Token `704` 后的输出  
  - Label：真实下一个 Token `750`

---

### 3. 单 Token 的交叉熵 Loss

对位置 \(i\)：

1. 对 `Logits[i]` 应用 Softmax 得到 `Probs[i]`
2. 取目标 Token 对应的概率
3. 计算负对数：

$$
Loss_i = -\log(Probs[i][Labels[i]])
$$

---

### 4. Prompt 屏蔽机制

#### 方法一：Loss Mask

- 构造与输入等长的 Mask
- Prompt 位置为 `0`
- Completion 位置为 `1`

示例：

Input IDs: `[101, 704, 750, 441, 782, 689, 8043, 102]`  
Prompt Tokens: `[101, 704, 750, 441, 782, 689]`  
Completion Tokens: `[8043, 102]`  
Loss Mask: `[0, 0, 0, 0, 0, 0, 1, 1]`

每个位置的 Loss 与 Mask 相乘，Prompt 部分 Loss 被置为 0。

---

#### 方法二：Label Padding（常用）

- Prompt 对应 Label 设为忽略值（如 `-100`）

示例：

Target Labels: `[-100, -100, -100, -100, -100, -100, 8043, 102]`

深度学习框架会自动忽略这些位置的 Loss。

---

### 5. Loss 聚合

- 只对未屏蔽的 Token：
  - Loss 求和
  - 再除以有效 Token 数
- 得到样本的平均 Loss

---

### 6. 反向传播与参数更新

1. 使用最终 Loss 进行反向传播  
2. 计算可训练参数（如 LoRA 或全量参数）的梯度  
3. 优化器（如 AdamW）更新参数  
4. 提高生成正确 Completion Token 的概率  

---

## 七、整体总结

| 角度 | 含义 |
| --- | --- |
| 信息论 | 用错误分布编码真实事件 → 交叉熵越大，预测越差 |
| 统计（MLE） | 交叉熵 = 负对数似然，自然推导得到 |
| SFT 训练 | 仅让 Completion 产生学习信号，Prompt 作为条件 |
| 优化 | 梯度稳定、惩罚合理、训练效果好 |
