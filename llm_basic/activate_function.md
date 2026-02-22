# 为什么大型语言模型（LLM）都在使用 SwiGLU 作为激活函数？

在 Transformer-based Large Language Models（Transformer 架构的大型语言模型）中，**激活函数（Activation Function）**已经从早期的 ReLU、GELU，逐步演化到 **SwiGLU（Swish Gated Linear Unit，Swish 门控线性单元）**。  
这一选择并非经验巧合，而是在 **模型规模化（Scaling）、优化稳定性、表示能力与计算效率** 等多个维度上综合权衡的结果。

---

# 神经网络的激活函数（一）概述

## 1. 激活函数的基本作用

激活函数的核心目标是 **引入非线性（Non-linearity）**。  
若没有激活函数，多层神经网络的组合仍然等价于一次线性变换，无法建模复杂函数。

通用形式为：

$$
\mathbf{y} = f(\mathbf{W}\mathbf{x} + \mathbf{b})
$$

其中：

- $\mathbf{x}$：输入向量  
- $\mathbf{W}$：权重矩阵  
- $\mathbf{b}$：偏置  
- $f(\cdot)$：激活函数  

---

## 2. 激活函数的设计目标

| 目标      | 含义            |
| ------- | ------------- |
| 非线性表达能力 | 建模复杂、高维、非线性分布 |
| 梯度稳定性   | 避免梯度消失或梯度爆炸   |
| 计算效率    | 适合大规模并行计算     |
| 平滑性     | 有利于基于梯度的优化    |
| 特征选择能力  | 动态控制信息通过程度    |

---

# 神经网络的激活函数（二）Sigmoid、Softmax 和 Tanh

## 1. Sigmoid

### 数学公式

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

### 特点

- 输出范围 $(0,1)$
- 常用于二分类概率建模

### 局限

- 大正值或大负值时梯度接近 0（梯度消失）
- 输出非零中心，影响收敛速度

### 直观例子

> 类似一个“硬化的概率开关”，输入稍大就完全打开，稍小就完全关闭。

---

## 2. Tanh

### 数学公式

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

### 特点

- 输出范围 $(-1,1)$
- 零中心

### 局限

- 仍存在梯度消失问题

---

## 3. Softmax（输出层）

### 数学公式

$$
\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

说明：

- 用于 **分类输出层**
- 不用于隐藏层非线性建模

---

# 神经网络的激活函数（三）ReLU 和它的变种

## 1. ReLU（Rectified Linear Unit）

### 数学公式

$$
\text{ReLU}(x) = \max(0, x)
$$

### 优点

- 计算简单
- 正区间梯度恒定

### 缺点

- 负区间梯度为 0（Dying ReLU）
- 非平滑

---

## 2. ReLU 的常见变种

| 名称         | 数学形式                | 说明      |
| ---------- | ------------------- | ------- |
| Leaky ReLU | $\max(\alpha x, x)$ | 负区间保留梯度 |
| PReLU      | $\alpha$ 可学习        | 自适应负斜率  |
| ReLU6      | $\min(\max(0,x),6)$ | 移动端友好   |

---

# 神经网络的激活函数（四）ELU 和 SELU

## 1. ELU（Exponential Linear Unit）

### 数学公式

$$
\text{ELU}(x)=
\begin{cases}
x, & x>0 \\
\alpha(e^x-1), & x \le 0
\end{cases}
$$

### 特点

- 负区间连续且平滑
- 输出更接近零均值

---

## 2. SELU（Self-Normalizing）

### 数学公式

$$
\text{SELU}(x)=\lambda
\begin{cases}
x, & x>0 \\
\alpha(e^x-1), & x \le 0
\end{cases}
$$

### 特点

- 理论上可实现自归一化
- 对初始化和网络结构依赖强
- 不适合 Transformer 结构

---

# 神经网络的激活函数（五）门控系列：GLU、Swish 和 SwiGLU

## 1. GLU（Gated Linear Unit）

### 数学公式

$$
\text{GLU}(x) = (xW_1) \odot \sigma(xW_2)
$$

### 原理解释

- 一路负责生成信息
- 一路负责控制信息通过比例（门控）

### 局限

- Sigmoid 门容易饱和，梯度受限

---

## 2. Swish

### 数学公式

$$
\text{Swish}(x) = x \cdot \sigma(x)
$$

### 特点

- 平滑
- 非单调
- 梯度友好

### 直观理解

> 输入值越大，越容易通过；但不是简单的“开 / 关”。

---

## 3. SwiGLU（当前 LLM 主流）

### 数学公式

$$
\text{SwiGLU}(x) = (xW_1) \odot \text{Swish}(xW_2)
$$

### 与 GLU 的对比

| 项目    | GLU     | SwiGLU |
| ----- | ------- | ------ |
| 门控函数  | Sigmoid | Swish  |
| 梯度行为  | 易饱和     | 平滑稳定   |
| 表达能力  | 中等      | 更强     |
| 大模型实践 | 较少      | ✅ 主流   |

### 直观例子

> 类似一个“连续可调的阀门”，而不是二值开关。

---

## 4. 为什么 LLM 选择 SwiGLU？

1. 更强的 **特征选择能力**
2. 梯度更平滑，利于超深网络训练
3. 在相同参数量下更低的困惑度（Perplexity）
4. 与 Pre-LN Transformer + AdamW 优化器高度匹配
5. 在 FFN（Feed-Forward Network）中效果稳定可扩展

---

# 神经网络的激活函数（六）GELU 和 Mish

## 1. GELU（Gaussian Error Linear Unit）

### 数学公式

$$
\text{GELU}(x)=x\cdot\Phi(x)
$$

常用近似：

$$
0.5x\left(1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)\right)
$$

### 理解方式

> 根据输入落在高斯分布中的概率决定是否通过。

✅ BERT、GPT-2  
❌ 门控能力弱于 SwiGLU

---

## 2. Mish

### 数学公式

$$
\text{Mish}(x)=x\cdot\tanh(\ln(1+e^x))
$$

### 特点

- 极其平滑
- 梯度连续

### 局限

- 计算复杂
- 不利于超大规模 LLM 训练
