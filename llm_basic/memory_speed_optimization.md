# 优化技术

> **kv cache, MQA,  GQA, MLA围绕 Transformer Decoder 推理阶段的核心瓶颈** 展开：  
> **Attention 的计算复杂度、KV Cache 的显存占用，以及显存带宽压力**。  
> 它们体现了一条清晰的技术演进路径：  
> **缓存优化 → 结构共享 → 分组折中 → 潜变量重构（Latent）**。

---

## 1. KV Cache（Key-Value Cache）

### 1.1 研究背景（Why）

在自回归生成（Auto-Regressive Generation）中，每一步都会对历史 token 重新计算 Self-Attention，导致：

- 重复计算历史 Key / Value
- 推理时间复杂度接近 $O(T^2)$
- GPU 显存带宽成为主要瓶颈

---

### 1.2 核心思想（What）

**KV Cache：缓存历史 token 的 Key / Value，仅计算当前 token 的 Query。**

---

### 1.3 数学形式

$$
\text{Attention}(Q_t, K_{1:t}, V_{1:t})
= \text{softmax}\left(\frac{Q_t K_{1:t}^T}{\sqrt{d_k}}\right)V_{1:t}
$$

其中：

- $K_{1:t-1}, V_{1:t-1}$ 来自 KV Cache
- $K_t, V_t$ 追加写入 Cache

### 1.4 为什么训练阶段没有kv缓存

训练阶段不需要 KV cache，是因为训练是一次性并行计算整个序列（compute-bound），而 KV cache 只对逐 token、自回归的推理阶段（memory-bound）才有意义

---


### 1.4 vLLM 的 KV Cache 技术总结

#### 1.4.1 传统 KV Cache 的存储方式及弊端

- 对每个请求为 **完整最大序列长度** 预分配连续显存，按 layer × head × seq_len 连续存储 K/V（常见于 HuggingFace / 原生 Transformer 实现）。
- 主要问题：
   - **显存浪费**：实际生成长度远小于预分配长度，padding 也占用 KV Cache。
   - **外部碎片**：请求长度不同、释放顺序随机，长时间运行显存被切碎。
   - **吞吐受限**：显存利用率低，限制 batch size 和并发。

#### 1.4.2 核心创新：PagedAttention

- 借鉴 **操作系统分页（Paging）机制**，KV Cache 被划分为固定大小的 Block（页），由统一内存池动态分配与回收。
- 不再要求为单个请求分配连续显存。

#### 1.4.3 工作机制

- KV Cache 组织：拆分为多个 KV Block，每个 Block 存储固定数量 token 的 K/V，可被不同序列按需链接；通过 Block Table 维护 token 位置到物理 Block 的映射。
- Attention 计算：根据 Block Table 聚合多个 Block，逻辑上等价于连续 KV Cache，对模型计算结果 **无影响**。

#### 1.4.4 核心优势

- **显存利用率高**：只为真实生成的 token 分配 KV Cache，几乎消除 padding 浪费。
- **碎片少**：Block 大小固定，可快速回收与复用，长时间运行仍稳定。
- **吞吐提升**：相同显存下可容纳更多并发请求和更大 batch，适合 Serving 场景。

#### 1.4.5 PagedAttention 带来的核心优势

- **高效内存共享（Prefix Sharing）**：相同前缀（如 system prompt）的请求通过 Block Table 指向同一组物理 KV Block，采用 Copy-on-Write，只有修改时才复制，最大化节省显存。
- **显著提升吞吐量**：显存浪费率可降至 **4% 以下**，相同硬件下支持更大 batch 与更多并发；实测吞吐量最高可达 HuggingFace Transformers 的 **24 倍**。
- **自动前缀缓存（Automatic Prefix Caching）**：对 KV Block 计算哈希，在全局哈希表维护 `hash → physical block` 映射，实现无需手动干预的前缀复用。
- **支持复杂采样算法**：并行采样、Beam Search 等因 KV 共享与复用可行，KV Cache 内存开销最高可降 **55%**。

#### 1.4.6 vLLM 的其他 KV Cache 优化策略

- **KV Cache 量化（Quantization）**：支持 INT8 / FP8，降低 K/V 精度以减少显存。
- **分块预填充（Chunked Prefill）**：长 Prompt 预填充切分为小块，与 decode 交错执行，平衡计算密集与内存密集阶段。
- **KV Cache 卸载（Offloading）**：不常用 KV Block 可转移到 CPU 内存，用显存换吞吐、用内存换容量，支持更长上下文或更多并发。
- **分布式推理优化**：在多 GPU 下结合张量并行 / 流水线并行，将模型权重与 KV Cache 分布在不同 GPU，为单卡释放显存。
- **调度与共享增强**：前缀共享、解码阶段动态调度 Block 分配，整体设计聚焦自回归推理效率。

#### 1.4.7 一句话总结

> vLLM 通过 PagedAttention 将 KV Cache 从「连续显存分配」改为「分页式 Block 管理」，显著减少显存浪费与碎片，从而大幅提升大模型推理的吞吐与稳定性。



---

## 2. Multi-Query-Attention（MQA，多查询注意力）

### 2.1 研究背景（Why）

标准 Multi-Head Attention（MHA）中：

- 每个 Head 都有独立的 $K,V$
- KV Cache 显存占用：
  $$O(H \cdot T \cdot d)$$

---



### 2.2 数学形式

$$
\text{Attention}_h(Q_h, K, V)
$$


---

## 3. Group-Query-Attention（GQA，分组查询注意力）

### 3.1 研究背景（Why）

MQA 的共享粒度过粗，影响模型效果；  
MHA 的显存成本又过高。

---

### 3.2 核心思想（What）

**将 Attention Heads 分组，每组共享一套 Key / Value。**

- $H$ 个 Query Heads
- $G$ 组 Key / Value
- 每组 $\frac{H}{G}$ 个 Heads

---

### 3.3 数学形式

$$
\text{Attention}_{h \in g}(Q_h, K_g, V_g)
$$


---

## 4. MLA（Multi-Head Latent Attention，多头潜变量注意力）

### 4.1 研究背景（Why）

即便使用 GQA：

- KV Cache 仍随序列长度 $T$ 线性增长
- 显存与带宽问题 **本质未解**
- 长上下文（>100K）依然不可扩展

➡ **问题本质：KV Cache 存的是“时序 token 级表示”，冗余度极高**

---

### 4.2 核心思想（What）

**MLA 不再直接缓存 Key / Value，而是缓存一个低维 Latent Representation（潜变量）。**

> **Attention 的对象从「token space」转移到「latent space」。**

---

### 4.3 结构变化（关键）

传统 Attention：
    token → K,V → Attention
MLA：
    token → Latent Encoder → Z (latent)
    Q + Z → Reconstructed K,V → Attention
其中：

- $Z$ 的维度远小于 $K,V$
- $Z$ 才是真正缓存的对象

---

### 4.4 数学描述（抽象形式）

1. Latent 编码：
   
   $$
   Z_t = f_{\text{latent}}(K_t, V_t)
   $$

2. Attention 时重构：
   
   $$
   \hat{K}, \hat{V} = g_{\text{latent}}(Z_{1:t})
   $$

3. 计算 Attention：
   
   $$
   \text{Attention}(Q_t, \hat{K}, \hat{V})
   $$


---

### 5.Gradient Accumulation（梯度累积）

#### 5.1核心思想(时间换显存)

在显存不足以支持大 batch size（批大小）时，把一个大 batch 拆成多个小 mini-batch（微批次），多次前向 + 反向累积梯度，最后再执行一次参数更新。

### 6.Gradient Checkpointing（梯度检查点）

#### 6.1核心思想(算力换显存)

前向传播时不保存所有中间激活（activation），只保存部分关键节点；反向传播时重新计算未保存的部分，从而减少显存占用。




---

## 6. 一句话总结

> **KV Cache：避免重复算**  
> **MQA / GQA：少存 KV**  
> **MLA：不存 KV，只存“信息”**