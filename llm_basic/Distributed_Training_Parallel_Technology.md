# LLM 分布式训练并行技术全景解析

> 面向 **大规模语言模型（LLM）** 的核心并行训练技术体系：**Data Parallel（数据并行）**、**Pipeline Parallel（流水线并行）**、**Tensor/Channel Parallel（通道并行）**、**Hybrid Parallel（混合并行）**

随着 LLM 参数规模突破百亿、千亿级，单机单卡已无法容纳完整模型，也无法承担训练所需的吞吐量。分布式并行（Distributed Training）成为现代 LLM 的训练基础设施。

---

# 1. 数据并行（Data Parallel，数据并行）

## 1.1 基本思想

- 多张 GPU **复制完整模型**；
- 数据集按 batch 切分为多个 **micro-batch**，不同 GPU 处理不同切片；
- 每张 GPU 独立计算 loss 和梯度；
- 利用 **All-Reduce** 对梯度求平均；
- 每张 GPU 进行一致的参数更新。

核心特点：**模型复制、数据分片、梯度同步**。

---

## 1.2 运行流程

1. 每张 GPU 拿到相同的模型副本。
2. 每张 GPU 加载不同的训练样本。
3. 前向计算 → 反向计算 → 得到梯度。
4. 梯度在所有 GPU 间 **All-Reduce** 平均。
5. 所有卡更新参数，保持一致。

---

## 1.3 优缺点

### 优点

- 实现最简单（PyTorch DDP）。
- 可直接线性扩展 batch size，适合大数据训练。

### 缺点

- **无法扩展模型大小（模型必须能塞进单卡显存）**。
- All-Reduce 成本高，通信瓶颈明显。

---

# 2. 流水线并行（Pipeline Parallel，流水线并行）

## 2.1 基本思想

- 将模型按层切分到不同 GPU，例如：
  
  GPU0：Layer 0-11
  
  GPU1：Layer 12-23
  
  GPU2：Layer 24-35
  
  GPU3：Layer 36-47

- 类似流水线工厂，每个 micro-batch 经由不同 GPU 顺序流动。

---

## 2.2 Bubble 与流水线调度

### 流水线空泡（Pipeline Bubble）

在流水线启动/收尾时，部分 GPU 会处于待机状态，导致效率损失。

### 调度策略

- **GPipe（基本流水线）**：顺序 forward → backward，Bubble 较大。  
- **1F1B（PipeDream）**：一边 forward、一边 backward，减少 Bubble。  
- **Interleaved 1F1B（Megatron）**：进一步优化 fill/drain 问题。

---

## 2.3 优缺点

### 优点

- 能训练 **超大模型（模型跨多卡存放）**。
- 与数据并行互补。

### 缺点

- Bubble 会降低吞吐。
- 实现复杂（需要 schedule/micro-batch 划分）。

---

# 3. 通道并行（Tensor Parallel，通道并行）

> 又称 **张量并行（Tensor Parallel, TP）** 或 **Megatron Parallel**  
> 本质为：**对单层内的大矩阵计算进行切分，使单层计算可跨多卡**

## 3.1 核心思想

以 Transformer 中 MLP 的权重矩阵举例：

$$
W \in \mathbb{R}^{d \times 4d}
$$

将矩阵按列切分到不同 GPU：

GPU0: W[:, 0:4d/n]

GPU1: W[:, 4d/n:8d/n]

…



类似地，Attention 的 Q, K, V、O 可以做按 head 或按列/行切分。

---

## 3.2 常见切分方式

| 切分方式                     | 原理                  | 场景                    |
| ------------------------ | ------------------- | --------------------- |
| **Column Parallel（列并行）** | 矩阵列切分               | MLP 第一层、Attention QKV |
| **Row Parallel（行并行）**    | 矩阵行切分               | MLP 第二层、Attention 输出层 |
| **Head Parallel（头并行）**   | 按 Attention Head 切分 | 多头注意力结构               |

---

## 3.3 通信模式

- GPU 内部需进行 **All-Reduce** 或 **All-Gather**
- 对通信带宽要求高，适合 **同机多卡 NVLink** 场景

---

## 3.4 优缺点

### 优点

- 在单层内部扩展并行度，使单层可以跨卡计算。
- 与 Pipeline Parallel 自然互补。

### 缺点

- 通信量大，不适合跨节点网络。

---

# 4. 混合并行（Hybrid Parallel，混合并行）

> 现代大模型（如 GPT-3、LLaMA、PaLM）几乎都采用 **3D 并行**：  
> **Data Parallel × Pipeline Parallel × Tensor Parallel**

---

## 4.1 3D 并行体系

### 示例：Megatron-LM + DeepSpeed

- **Data Parallel**：跨节点扩展 batch
- **Pipeline Parallel**：跨 GPU 扩大模型深度
- **Tensor Parallel**：跨 GPU 扩大模型宽度

整体并行度：

$$
\text{Global Parallelism} = DP \times PP \times TP
$$

例如：

- 8-way Data Parallel
- 4-way Pipeline Parallel
- 2-way Tensor Parallel

总共可支持：

$$
8 × 4 × 2 = 64 \text{ GPUs}
$$

---

## 4.2 混合并行的优势

- 可训练 **千亿级至万亿级参数 LLM**
- 精细化控制显存、通信与吞吐的平衡
- 适合集群异构、不同网络带宽

---

## 4.3 典型工业实现

| 框架                     | 使用的并行技术                  |
| ---------------------- | ------------------------ |
| **Megatron-LM**        | PP + TP（模型并行为主）          |
| **DeepSpeed**          | ZeRO + PP（数据并行为主）        |
| **Megatron-DeepSpeed** | DP × PP × TP 完整 3D 并行    |
| **PaLM (Google)**      | Data + Pipeline          |
| **GPT-3 (OpenAI)**     | Data + Pipeline + Tensor |

---

# 5. 技术对比总结

| 技术           | 扩展维度                  | 能否训练超大模型 | 通信量            | 难度  |
| ------------ | --------------------- | -------- | -------------- | --- |
| **数据并行 DP**  | batch                 | ❌        | 高              | 低   |
| **流水线并行 PP** | depth                 | ✔️       | 中              | 中   |
| **通道并行 TP**  | width                 | ✔️       | 很高（仅适合 NVLink） | 高   |
| **混合并行 3D**  | batch + depth + width | ✔️（万亿级）  | 可控             | 高   |

---

# 6. 总结

- **数据并行**：扩 batch，模型大小不变。  
- **流水线并行**：扩深度，使模型能跨多卡存储。  
- **通道并行**：扩宽度，使单层能跨多卡计算。  
- **混合并行**：三者协同，是 LLM 时代训练大模型的主流技术方案。

---
