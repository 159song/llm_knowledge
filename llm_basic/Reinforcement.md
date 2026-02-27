# 强化学习基础

![强化学习基础概念图](image/rl.png)

**State Space(状态空间)**：智能体在环境中可能处于的所有状态的集合。

**Action Space(动作空间)**：智能体可以采取的所有可能动作的集合。比如[left,up,right]

**Policy(策略函数表示为$\pi$)**：智能体在给定状态下选择动作的策略，通常表示为从状态到动作的映射。

- $\pi(left|s_t)=0.1$表示在状态$s_t$下选择动作left的概率为0.1。
- $\pi(up|s_t)=0.2$表示在状态$s_t$下选择动作up的概率为0.2。
- $\pi(right|s_t)=0.7$表示在状态$s_t$下选择动作right的概率为0.7。

**Environment(环境)**：智能体所在的外部世界，定义了状态转移和奖励机制。

**Reward(奖励表示为$r$)**：环境对智能体采取的动作给予的反馈，评估动作的好坏。

**Trajectory(轨迹表示为$\tau$)|Episode|Rollout**：智能体在环境中经历的一系列状态、动作和奖励的序列，通常表示为$(s_0, a_0, s_1, a_1, ...)$。

**Return(回报表示为$R_t$)**：从当前时间点到游戏结束的 Reward 的累计和

**折扣回报** (Discounted Return)：引入折扣因子 $γ \in [0,1]$ 保证无限时域下回报有限

$$
G_t = \sum_{k=0}^{\infty} γ^k R_{t+k+1} = R_{t+1} + γ R_{t+2} + γ^2 R_{t+3} + \cdots
$$

> **注**：$γ$ 的作用：① 数学上保证无穷级数收敛；② 体现"近期奖励比远期奖励更重要"的直觉

## 蒙特卡洛估计(Monte Carlo Estimation)公式

用于近似计算随机变量的期望(Expectation)
若 $x$ 是服从概率分布 $p(x)$ 的随机变量，则其期望 $\mathbb{E}_{x \sim p(x)}[x]$ 可以通过从 $p(x)$ 中独立同分布地采样 $n$ 个样本 $x_1, x_2, \dots, x_n$，并取其算术平均来近似。

$$
\mathbb{E}_{x \sim p(x)}[x]
= \sum_{x} x \, p(x)
\approx \frac{1}{n} \sum_{i=1}^{n} x_i,
\quad x_i \sim p(x)
$$

- $\mathbb{E}_{x \sim p(x)}[x]$ 是期望(Expectation)的定义（对离散变量）。
- $\sum_{x} x p(x)$是期望的显式计算形式（离散情形）。
- $\frac{1}{n} \sum_{i=1}^{n} x_i$ 是**蒙特卡洛估计量(Monte Carlo estimator)**，当 $n \to \infty$ 时，依概率收敛到真实期望（由大数定律保证）。

> 注：若 $x$ 是连续变量，求和应替换为积分：$\mathbb{E}_{x \sim p(x)}[x] = \int x p(x) \, dx$，但蒙特卡洛近似形式不变。

---

## 强化学习的目标

- 训练一个 policy 神经网络$\pi$,在所有状态 S 下,给出相应的 Action,得到的 Return 的期望最大.
- 训练一个 Policy 神经网络$\pi$,在所有的 Trajectory 中,得到的 Return 的期望最大.

$$
E(R(\tau))_{\tau \sim P_\theta(\tau)} = \sum_{\tau} R(\tau) P_\theta(\tau)
$$

- 其中$P_\theta(\tau)$表示在参数为$\theta$的策略网络下,生成轨迹$\tau$的概率.
- $R(\tau)$表示轨迹$\tau$的回报.
- $\tau \sim P_\theta(\tau)$ 表示轨迹$\tau$是根据策略网络$\pi_\theta$生成的.

## 策略梯度定理(Policy Gradient Theorem)

- 强化学习中,为了最大化期望回报,我们需要计算期望回报对策略参数$\theta$的梯度.
- 策略梯度定理提供了一种方法来计算这个梯度.

---

## 策略梯度推导拆解

$$
\begin{align}
\nabla E(R(\tau))_{\tau \sim P_\theta(\tau)} 
&= \nabla \sum_{\tau} R(\tau) P_\theta(\tau) \tag{1}\\
&= \sum_{\tau} R(\tau) \nabla P_\theta(\tau) \tag{2}\\
&= \sum_{\tau} R(\tau) \nabla P_\theta(\tau) \frac{P_\theta(\tau)}{P_\theta(\tau)} \tag{3}\\
&= \sum_{\tau} P_\theta(\tau) R(\tau) \frac{\nabla P_\theta(\tau)}{P_\theta(\tau)} \tag{4}\\
&\approx \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_\theta(\tau^n)}{P_\theta(\tau^n)} \tag{5}\\
&= \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log P_\theta(\tau^n) \tag{6} \\
&= \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log \prod_{t=1}^{T_n} P_\theta(a_n^t | s_n^t) \tag{7}\\
&= \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \sum_{t=1}^{T_n} \nabla \log P_\theta(a_n^t | s_n^t) \tag{8}\\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \nabla \log P_\theta(a_n^t | s_n^t) \tag{9}\\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a_n^t | s_n^t) \tag{10} \\
\end{align}
$$

- (1): 目标函数是所有轨迹回报的期望,写成求和形式,对$\theta$求梯度.
- (2): 利用求和与梯度的线性性,把梯度移到求和内部.
- (3): 乘以并除以$P_\theta(\tau)$ (假设概率非零),为后面引入对数导数做准备.
- (4): 把$P_\theta(\tau)$放到前面,剩下的写成比值,便于看成对$\tau$分布的期望.
- (5): 用采样到的$N$条轨迹$\tau^n$做蒙特卡洛估计,把期望换成样本平均.
- (6): 在样本平均里同样使用对数导数恒等式,得到实现中常用的$R(\tau^n)\nabla \log P_\theta(\tau^n)$。
- (7): 根据轨迹概率的定义,把轨迹概率展开成各时间步动作概率的乘积.
- (8): 利用对数的乘积法则,把对数的乘积展开成各时间步对数概率的和.
- (9): 交换两层求和顺序.
- (10): 最终得到策略梯度的采样估计公式.
- $\nabla \log f(x)=\frac{\nabla f(x)}{f(x)}$

### 最终策略梯度公式(去掉梯度)

$$
\begin{align}
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a_n^t | s_n^t) 
\end{align}
$$

- 使其最大的$\theta$就是我们要求的神经网络的参数
- log 是单调递增的函数.
- 如果一个$\tau^n$得到的 Return 是大于 0 的,则增大此$\tau^n$中所有状态$s_{n}^t$下所采取动作$a_{n}^{t}$的概率 $P_\theta(a|s)$ 使其更有可能被采取.
- 如果一个$\tau^n$得到的 Return 是小于 0 的,则减小所有状态$s$下所采取动作$a$的概率 $P_\theta(a|s)$ 使其更不可能被采取.

---

## 如何训练策略网络

$$
\text{Loss} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a_n^t | s_n^t)
$$

- 神经网络的状态$s_n^t$下,采取动作$a_n^t$的概率$P_\theta(a_n^t | s_n^t)$,在根据采样策略采样 n 次得到轨迹$\tau^n$后,计算每条轨迹的回报$R(\tau^n)$,并计算 Loss.

> 通过最小化上面的 Loss 来最大化期望回报.

### 改进

一个动作只可以影响其后面的 Return 不会影响前面的 Return,不应该计算整个轨迹的回报$R(\tau^n)$,而是计算从时间步t开始到轨迹最后的回报$R_t(\tau^n)$,这样更符合实际情况.

$$
R(\tau^n) \to \sum_{t'=t}^{T_n} \gamma^{t'-t} r_{t'}^n = R_t^n
$$

- 其中$r_{t'}^n$表示在轨迹$\tau^n$的时间步$t'$获得的即时奖励(Immediate Reward).
- $\gamma$是折扣因子(Discount Factor),用于权衡未来奖励的重要性.

$$
\text{Loss} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R_t^n \log P_\theta(a_n^t | s_n^t)
$$

> $R_t^n$：每次都是**一次随机采样**，方差很大，训练不稳定。

### 进一步改进

在好的状态下任何动作都可能是好的(算法会增加所有动作的概率,学的慢),在差的状态下任何动作都可能是差的,所以我们需要减去一个基线值(Baseline),通常使用状态值函数(Value Function)作为基线.

$$
\text{Loss} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} (R_t^n - B(s_n^t)) \log P_\theta(a_n^t | s_n^t)
$$

---

## Action-Value Function（动作价值函数）

在状态 $s$ 下采取动作 $a$，遵循策略 $π$ 能获得的期望回报：

$$
Q^π(s,a) = \mathbb{E}_π[G_t | S_t=s, A_t=a] = \mathbb{E}_π\left[\sum_{k=0}^{\infty} γ^k R_{t+k+1} \bigg| S_t=s, A_t=a\right]
$$

**Q 函数的贝尔曼方程**：

$$
Q^π(s,a) = \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + γ \sum_{a'} π(a'|s') Q^π(s',a') \right]
$$

## State-Value Function（状态价值函数）

在状态 $s$ 下遵循策略 $π$ 能获得的期望回报：

$$
V^π(s) = \mathbb{E}_π[G_t | S_t=s] = \mathbb{E}_π\left[\sum_{k=0}^{\infty} γ^k R_{t+k+1} \bigg| S_t=s\right]
$$

**V 函数的贝尔曼方程**：

$$
V^π(s) = \sum_{a} π(a|s) \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + γ V^π(s') \right]
$$

## Advantage Function（优势函数）

- 定义：
  $$
  A_\theta(s, a) = Q_\theta(s, a) - V_\theta(s)
  $$
- 含义：在状态 $s$ 下执行动作 $a$，相比其他动作能带来多少**额外优势**。

## 优势函数梯度估计（策略梯度改进版）

$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta(s_n^t, a_n^t) \nabla \log P_\theta(a_n^t | s_n^t)
$$

> ✅ 使用优势函数替代原始回报 $R_t^n$，可显著**降低方差**，提升训练稳定性。

---

## 动作价值函数（动作价值函数, Action-Value Function）

$$
Q_\theta(s_t, a) = r_t + \gamma \cdot V_\theta(s_{t+1})
$$

- 表示在状态 $s_t$ 执行动作 $a$ 后获得的即时奖励 $r_t$，加上后续状态 $s_{t+1}$ 的**折扣价值**。
- 这是贝尔曼方程（Bellman Equation）的一种形式，用于估计动作价值。

## 基础优势函数（优势函数, Advantage Function）

$$
A_\theta(s_t, a) = Q_\theta(s_t, a) - V_\theta(s_t) = r_t + \gamma \cdot V_\theta(s_{t+1}) - V_\theta(s_t)
$$

- 衡量在状态 $s_t$ 下执行动作 $a$ 相比“平均表现”（即 $V_\theta(s_t)$）有多好。
- 正值表示该动作优于平均，负值则反之。

## 价值函数递归近似

$$
V_\theta(s_{t+1}) \approx r_{t+1} + \gamma \cdot V_\theta(s_{t+2})
$$

- 用下一时刻的奖励和价值来近似当前价值 —— 这是自举（bootstrapping）思想。
- 可用于构建多步优势函数。

---

## 🔁 多步优势函数（n-step Advantage）

$$
A_\theta^1(s_t, a)= r_t + \gamma \cdot V_\theta(s_{t+1}) - V_\theta(s_t)
$$

- 1步回报 + 价值函数自举 → 最基础形式（等价于基础优势函数）。

$$
A_\theta^2(s_t, a)= r_t + \gamma \cdot r_{t+1} + \gamma^2 \cdot V_\theta(s_{t+2}) - V_\theta(s_t)
$$

- 展开一步奖励，再用价值函数预测剩余部分。

$$
A_\theta^3(s_t, a)= r_t + \gamma \cdot r_{t+1} + \gamma^2 \cdot r_{t+2} + \gamma^3 \cdot V_\theta(s_{t+3}) - V_\theta(s_t)
$$

- 展开两步奖励，剩余部分由价值函数估计。

$$
A_\theta^T(s_t, a)= r_t + \gamma \cdot r_{t+1} + \gamma^2 \cdot r_{t+2} + \cdots + \gamma^T \cdot r_T - V_\theta(s_t)
$$

- **完整轨迹回报（无自举）**：展开所有未来奖励，直到终止状态 $T$。
- 此时不再依赖价值函数估计，而是使用真实累积回报（蒙特卡洛方式）。
- 随着展开步数增加（从 $A_\theta^1$ 到 $A_\theta^T$），对价值函数的依赖减少 → **偏差降低**。
- 展开越长，采样噪声积累越多 → **方差增大**。

## 价值函数误差（Temporal Difference Error）定义

$$
\delta_t^V = r_t + \gamma \cdot V_\theta(s_{t+1}) - V_\theta(s_t)
$$

$$
\delta_{t+1}^V = r_{t+1} + \gamma \cdot V_\theta(s_{t+2}) - V_\theta(s_{t+1})
$$

> 该误差衡量当前状态价值函数 $V_\theta$ 在状态 $s_t$ 的预测值与“目标值” $r_t + \gamma V_\theta(s_{t+1})$ 之间的差距，是时序差分（TD, Temporal Difference）学习的核心。

## 多步优势函数（n-step Advantage）的递推形式

利用 $\delta_t^V$ 可将优势函数重写为：

- **1步优势：**

  $$
  A_\theta^1(s_t, a) = \delta_t^V
  $$
- **2步优势：**

  $$
  A_\theta^2(s_t, a) = \delta_t^V + \gamma \delta_{t+1}^V
  $$
- **3步优势：**

  $$
  A_\theta^3(s_t, a) = \delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V
  $$
- **一般形式（k步）：**

  $$
  A_\theta^k(s_t, a) = \sum_{i=0}^{k-1} \gamma^i \delta_{t+i}^V
  $$

## 广义优势估计（Generalized Advantage Estimation, GAE）

GAE 是一种用于策略梯度方法中平衡偏差与方差的优势函数估计技术，其核心思想是**对多步优势函数进行指数衰减加权平均**。

### 1. 基本定义

$$
A_\theta^{GAE}(s_t, a) = (1 - \lambda) \left( A_\theta^1 + \lambda A_\theta^2 + \lambda^2 A_\theta^3 + \cdots \right)
$$

其中：

- $A_\theta^k$ 是 $k$ 步优势函数（如前文所述），
- $\lambda \in [0, 1]$ 是衰减系数，控制偏差-方差权衡：
  - $\lambda = 0$ → 等价于 1 步优势（高偏差、低方差），
  - $\lambda = 1$ → 等价于蒙特卡洛优势（低偏差、高方差）。

> ✅ 实践中常取 $\lambda = 0.9$ 或 $0.95$，例如：
>
> $$
> A_\theta^{GAE} = 0.1 A_\theta^1 + 0.09 A_\theta^2 + 0.081 A_\theta^3 + \cdots
> $$

---

### 2. 转化为 TD 误差形式

利用 $A_\theta^k = \sum_{i=0}^{k-1} \gamma^i \delta_{t+i}^V$，可将 GAE 重写为：

$$
A_\theta^{GAE}(s_t, a) = (1 - \lambda) \left( \delta_t^V + \lambda (\delta_t^V + \gamma \delta_{t+1}^V) + \lambda^2 (\delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V) + \cdots \right)
$$

整理后得到：

$$
= (1 - \lambda) \left( \delta_t^V (1 + \lambda + \lambda^2 + \cdots) + \gamma \delta_{t+1}^V (\lambda + \lambda^2 + \cdots) + \cdots \right)
$$

利用几何级数求和公式 $\sum_{k=0}^{\infty} \lambda^k = \frac{1}{1 - \lambda}$，最终简化为：

$$
= (1 - \lambda) \left( \delta_t^V \frac{1}{1 - \lambda} + \gamma \delta_{t+1}^V \frac{\lambda}{1 - \lambda} + \gamma^2 \delta_{t+2}^V \frac{\lambda^2}{1 - \lambda} + \cdots \right)
$$

---

### 3. 最终紧凑形式

$$
A_\theta^{GAE}(s_t, a) = \sum_{b=0}^{\infty} (\gamma \lambda)^b \, \delta_{t+b}^V
$$

> ✅ 这是最常用的实现形式：只需在 rollout 过程中累积 $(\gamma \lambda)^b \delta_{t+b}^V$ 即可高效计算 GAE。

---

## 最终

我们得到

$$
\delta_t^V = r_t + \gamma \cdot V_\theta(s_{t+1}) - V_\theta(s_t)
$$

$$
A_\theta^{GAE}(s_t, a) = \sum_{b=0}^{\infty} (\gamma \lambda)^b \, \delta_{t+b}^V
$$

$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta(s_n^t, a_n^t) \nabla \log P_\theta(a_n^t | s_n^t)
$$

$$
\text{Label} = \sum_{t'=t}^{T_n} \gamma^{t'-t} r_{t'}^n
$$

状态价值函数$V_\theta(s_t)$使用神经网络来拟合,最后一层为一个单一数值代表当前状态的价值.

---

# PPO

## On Policy 与 Off Policy

- **On Policy（现行策略采样）**学生当前“玩手机”的行为策略就是 **正在执行的策略**。老师根据学生此刻的行为（现行策略）实时批评、指导，学生也据此立刻调整自己的行为方式。→ 采样与更新使用同一策略：边做边改。
- **Off Policy（旧策略或他人策略采样）**
  学生先从别的同学“玩手机被批评”的经历或“过去自己曾经被批评”的记录中学习（旧/他人策略），老师根据这些“历史或他人”行为进行批评与建议，然后学生用这些经验来改进自己当前的行为。
  → 采样与更新使用不同策略：用旧/他人经验来优化新策略。

---

## 重要性采样（重要性采样, Importance Sampling）

$$
\begin{align*}
\mathbb{E}_{x \sim p(x)}[f(x)] &= \sum_x f(x) \cdot p(x) \\
&= \sum_x f(x) \cdot p(x) \cdot \frac{q(x)}{q(x)} \\
&= \sum_x f(x) \cdot \frac{p(x)}{q(x)} \cdot q(x) \\
&= \mathbb{E}_{x \sim q(x)} \left[ f(x) \cdot \frac{p(x)}{q(x)} \right] \\
&\approx \frac{1}{N} \sum_{n=1}^{N} f(x_n) \cdot \frac{p(x_n)}{q(x_n)}, \quad x_n \sim q(x)
\end{align*}
$$

---

## On-Policy 转换为 Off-Policy

使用参考策略 $\theta^{'}$ 替换当前策略$\theta$ ,使 On-Policy 策略梯度估计适用于 Off-Policy 场景：

$$
\begin{aligned}
&\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{\text{GAE}}(s_n^t, a_n^t) \nabla \log P_\theta(a_n^t \mid s_n^t) \\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} \nabla \log P_\theta(a_n^t \mid s_n^t) \\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} \cdot \frac{\nabla P_\theta(a_n^t \mid s_n^t)}{P_\theta(a_n^t \mid s_n^t)} \\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{\nabla P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} \\
\\
&\text{Loss} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)}
\end{aligned}
$$

其中 $\nabla \log f(x) = \frac{\nabla f(x)}{f(x)}$。

> 此方法存在较大方差,因为当新旧策略差异较大时,重要性采样比值$ \frac{P_\theta(a_n^t | s_n^t)}{P_{\theta'}(a_n^t | s_n^t)} $可能非常大或非常小,导致梯度估计不稳定.(例子:学生a玩手机被批评,但学生b根本不玩手机,老师的批评就没意义了)

## PPO（带 KL 正则项）

$$
\text{Loss}_{\text{PPO}} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} + \beta \cdot \text{KL}(P_\theta, P_{\theta'})
$$

**核心思想：**

- 使用**重要性采样**估计策略梯度。
- 加入 **KL 散度正则项** $\text{KL}(P_\theta, P_{\theta'})$，约束新策略 $P_\theta$ 与旧策略 $P_{\theta'}$ 不要偏离太远。
- $\beta$ 是正则系数，可手动调节或自适应调整。

**优点：**

- 理论上更平滑，避免策略突变。
- 适合对稳定性要求高的任务。

**缺点：**

- 需要计算 KL 散度，增加计算开销。
- $\beta$ 调参敏感，影响收敛速度和最终性能。

> 💡 这是 PPO 的原始版本，常用于早期实现或理论研究。

---

## PPO2（带 Clipping）

$$
\text{Loss}_{\text{PPO2}} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \min\left( A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)},\; \text{clip}\left( \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)},\, 1-\varepsilon,\, 1+\varepsilon \right) A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \right)
$$

**核心思想：**

- 同样使用重要性采样。
- **不加 KL 正则项**，而是用 **clipping 技术** 直接限制重要性权重的范围：

  $$
  \text{clip}\left( r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon \right) = \max\left( \min\left( r_t(\theta),\, 1+\varepsilon \right),\, 1-\varepsilon \right)
  $$

  其中 $r_t(\theta) = \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)}$
- 最终损失取“原始目标”与“裁剪后目标”的最小值，确保策略更新不会过大。

**优点：**

- 计算简单，无需额外 KL 损失。
- 实践中更稳定、高效，广泛用于现代 RL 库（如 Stable Baselines3、Ray RLlib）。
- 超参数 $\varepsilon$ 易调（通常设为 0.1~0.2）。

**缺点：**

- 对极端梯度可能过于保守，有时会抑制探索。

> 💡 这是当前主流实现方式，称为 **Clipped Surrogate Objective**，是 PPO 的标准形式。

概率通常以对数概率的形式进行计算，以提高数值稳定性：

$$
\text{Loss}_{\text{PPO2}} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \min\left( A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) r_{t}(\theta) ,\; \text{clip}\left( r_{t}(\theta) ,\, 1-\varepsilon,\, 1+\varepsilon \right) A_{\theta'}^{\text{GAE}}(s_n^t, a_n^t) \right)
$$

$$
r_{t}(\theta) = \exp\left( \log P_\theta(a_n^t \mid s_n^t) - \log P_{\theta'}(a_n^t \mid s_n^t) \right)
$$
引入预训练梯度缓解模型在公共 NLP 数据集上的退化问题 Loss：



$$\text{Loss} = \text{Loss}_{\text{PPO2}} + \alpha \cdot \text{Loss}_{\text{pretrain}}$$





## GRPO

- 用**群体相对优势**替代传统 Critic 的价值估计
- 对同一 prompt 生成 $G$ 个 response，用组内相对排序计算优势



$$
\text{Loss}_{\text{GRPO}} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \min\left( \hat{A}_{i} r_{t}(\theta) ,\; \text{clip}\left( r_{t}(\theta),\, 1-\varepsilon,\, 1+\varepsilon \right) \hat{A}_{i} \right) -\beta \cdot \text{KL}(P_\theta|| P_{\theta^{ref}})
$$

$$
\hat{A}_i = \frac{r_i - \text{mean}(\{r_1,\dots,r_G\})}{\text{std}(\{r_1,\dots,r_G\})}
$$


    - 减少一个价值网络，节省显存和计算
    - 避免 Critic 训练不稳定带来的误差传播
- 更适合大语言模型 (LLM) 的离散动作空间特性

---
