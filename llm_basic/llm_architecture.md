# LLM 架构差异概览

## 架构：Encoder–Decoder 与 Decoder-only

### 基本架构

#### Encoder–Decoder（Seq2Seq）
- 由 **Encoder + Decoder** 两部分组成
- Encoder：双向自注意力，整体理解输入
- Decoder：因果自注意力 + Cross-Attention（关注 Encoder 输出）
- 建模目标：
  $$
  p(y \mid x)
  $$
- 典型模型：Transformer（原始）、T5、BART

#### Decoder-only
- 仅包含 **Decoder**
- 使用 Masked Self-Attention
- 输入与输出拼接在同一序列中
- 建模目标：
  $$
  p(x_t \mid x_{<t})
  $$
- 典型模型：GPT 系列、LLaMA、Qwen、DeepSeek

#### Decoder 变体：Prefix Decoder vs Causal Decoder
- Prefix Decoder（如 T5 Decoder）：
  - 编码端输出作为 prefix，解码端对 prefix 做双向注意力，对生成部分做因果注意力。
  - 训练和推理都需要明确区分 prefix（条件）与生成段。
  - 适合条件生成（翻译、摘要）且保持解码端共享权重。
- Causal Decoder（标准 GPT）：
  - 全序列统一因果掩码，仅利用左侧上下文。
  - 无需区分 prefix/target，输入即上下文，训练目标单一。
  - 适合开放式生成、对话、代码、工具调用。
- 与 Encoder–Decoder 的差异：
  - Encoder–Decoder 通过 Cross-Attention 明确解耦“理解”与“生成”；Prefix Decoder 仍在单个解码器内完成条件建模；Causal Decoder 不显式区分条件与生成，依赖因果掩码和提示格式完成对齐。

---

### 能力与范式差异

#### Encoder–Decoder
- 特点：**先理解，再生成**
- 优势：
  - 全局双向建模输入
  - 适合翻译、摘要、文本到文本任务
- 局限：
  - 输入/输出边界固定
  - 不适合多轮对话和自由生成

#### Decoder-only
- 特点：**一切都是续写**
- 优势：
  - 输入/输出无边界
  - 天然支持对话、Few-shot、CoT、代码、Tool Call
  - Prompt 即任务定义
- 早期劣势：
  - 理解能力略弱（但在大规模下被抹平）

---

### 为什么现在的大模型几乎都是 Decoder-only

#### 训练目标极简
- 统一为 Next Token Prediction
- Loss 形式简单稳定：
  $$
  L = -\log p(x_t \mid x_{<t})
  $$

#### 数据利用率最高
- 不需要成对数据
- 可直接使用互联网级无监督文本
- 极度适合万亿 Token 训练

#### 推理与工程友好
- KV Cache 简单
- 无 Cross-Attention
- 长上下文与流式生成成本更低

#### Prompt = Programming
- Instruction / Example / Input / Output 可自然拼接
- Zero-shot / Few-shot / CoT 统一范式

#### Scaling Law 更友好
- 参数、数据、算力放大时能力持续提升
- 架构简单，边际收益稳定

---

### Encoder–Decoder 是否仍有价值？

仍然有，在**特定任务**中更优：

| 场景 | 更适合的架构 |
|----|----|
| 机器翻译 | Encoder–Decoder |
| 高质量摘要 | Encoder–Decoder |
| 长输入 + 短输出 | Encoder–Decoder |
| 强条件约束生成 | Encoder–Decoder |

- 常用于小模型或专用模型
- 通用大模型基本选择 Decoder-only

---

### 一句话总结

- **Encoder–Decoder**：为特定任务设计的条件生成模型  
- **Decoder-only**：将所有任务统一为语言建模的通用模型  

> 在大模型时代，  
> **能否无限吃数据，比架构是否优雅更重要**


## FFN 形态：Dense 与 MoE

### 基本原理

#### Dense Model（稠密模型）

Dense Model 是当前 Transformer 架构中最经典、最常见的形式，其核心特征是**所有参数在每个前向计算中都会被激活**。

在 Transformer 的 FFN（前馈网络）层中，Dense 模型通常形式为：
$$
\mathrm{FFN}(x) = W_2 \, \sigma(W_1 x)
$$
其中：
- $W_1, W_2$ 是全量参数矩阵  
- $\sigma(\cdot)$ 是非线性激活函数（ReLU / GELU 等）

**关键特点**：
- 每个 token 都会经过同一套完整参数
- 计算路径固定、确定
- 参数利用率 100%

#### MoE Model（Mixture of Experts，专家混合模型）

MoE 的核心思想是：**不是每个 token 都需要用到全部参数**。

MoE 将原本 Dense FFN 替换为：
- 多个并行的 Expert（专家网络，本质是多个 FFN）
- 一个 Gate（门控网络）负责路由 token

其计算过程可以抽象为：
$$
y = \sum_{i \in \text{Top-K}} g_i(x) \cdot \mathrm{Expert}_i(x)
$$
其中：
- $g_i(x)$ 是门控网络输出的路由概率
- Top-K 表示每个 token 只激活 K 个专家（如 K=1/2/4）

**关键特点**：
- 单个 token 只激活少量专家
- 总参数规模可极大扩展
- 计算开销接近 Dense，但模型容量更大

### 优势与不足对比

#### MoE 相较于 Dense 的核心优势

##### 更高的参数效率
- Dense：参数规模 ↑ ⇒ 计算量线性 ↑
- MoE：参数规模 ↑ ⇒ 计算量基本不变（只算 Top-K）

##### 更强的模型容量
- 专家可以“专精”不同模式（语义、领域、语言等）
- 提升大模型的表达能力

##### 更好的扩展性
- 非常适合超大模型（百亿 / 千亿 / 万亿参数）
- 成本可控，是大模型继续扩展的关键路径

#### Dense Model 的不足

1. **计算效率瓶颈**
   - 所有参数都参与计算，算力消耗大
2. **参数冗余**
   - 不同 token 实际需要的“能力”不同，但 Dense 强制使用全部参数
3. **扩展成本高**
   - 参数、显存、算力三者同步线性增长

#### MoE Model 的不足

##### 负载不均衡问题
- 门控网络容易偏向少数专家
- 结果：部分专家过载，部分专家“闲置”

##### 训练与系统复杂度高
- 需要额外的 Gate
- 分布式通信复杂（跨卡 / 跨节点专家）

##### 推理部署困难
- Expert 分布不均会导致延迟抖动
- 实际吞吐可能低于理论值

#### 总结对比

| 维度 | Dense Model | MoE Model |
|---|---|---|
| 参数使用 | 全量激活 | Top-K 激活 |
| 计算效率 | 参数越大越慢 | 参数可大，计算可控 |
| 模型容量 | 受算力限制 | 极强 |
| 系统复杂度 | 低 | 高 |
| 核心挑战 | 扩展成本 | 负载均衡 |

### 负载均衡

#### 为什么 MoE 必须做负载均衡？

如果不做负载均衡，会出现：
- 热点专家算力瓶颈
- 冷门专家参数浪费
- 分布式训练中节点阻塞

本质目标是：
> **让每个专家在一个 batch 内接收的 token 数量和“重要性”尽可能接近**

#### 主流 MoE 负载均衡方法概览

##### Switch Transformer：辅助损失（Auxiliary Loss）

核心思想：在主任务损失之外，引入一个“惩罚不均衡”的损失项。

形式为：
$$
L_{\text{aux}} = \alpha \sum_{j=1}^{E} f_j \cdot P_j
$$
其中：
- $f_j$：第 $j$ 个专家实际接收到的 token 比例
- $P_j$：门控网络分配给该专家的平均概率
- $E$：专家数量
- $\alpha$：权重系数

##### Z-Loss
- 约束 Gate 输出 logits 的分布
- 防止概率极端化

##### Token Dropping
- 对超载专家直接丢弃部分 token
- 简单粗暴，但可能损伤性能

#### DeepSeek-MoE 的负载均衡机制（页面重点）

根据 DeepSeek-MoE 的技术报告与开源实现，其**采用的是源自 Switch Transformer 的经典辅助损失方案**，并结合 Top-K 路由。

##### 路由方式
- Gate 为每个 token 输出对所有专家的概率
- 选择 Top-K（如 K=2 或 4）个专家
- 相比 Switch（Top-1），路由更平滑、更稳定

##### 辅助损失计算
- 在计算 $f_j$ 与 $P_j$ 时：
  - **统计所有 Top-K 被选中的专家**
- 最终总损失为：
$$
L_{\text{total}} = L_{\text{cross-entropy}} + \alpha \cdot L_{\text{aux}}
$$

##### 梯度更新机制
- $L_{\text{aux}}$ 的梯度**主要作用于门控网络**
- 作用效果：
  - 惩罚专家使用不均
  - 引导 Gate 在后续训练中更多选择“冷门专家”
  - 实现动态、自适应负载均衡

##### 负载均衡的价值
- 防止专家过载或闲置
- 提高参数利用率
- 改善分布式训练效率
- 稳定训练与推理性能

### 一句话总结

Dense 模型简单、稳定，但扩展受限；MoE 是大模型时代的“参数放大器”，而负载均衡（如 DeepSeek-MoE 的辅助损失）则是让这个放大器真正可用的关键工程与算法基础。