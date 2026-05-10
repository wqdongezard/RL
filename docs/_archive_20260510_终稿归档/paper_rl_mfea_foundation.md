# RL-MFEA 论文算法章节草案

## 0. 研究定位与命名说明

结合当前项目实现，需要先对论文中的算法命名做一个严谨界定。

项目代码的核心实现是 `MFEA / RL-MFEA`，其多任务机制体现在：**在多个约束优化任务之间共享一个强化学习控制器，用于动态选择进化参数动作**。因此，它与经典统一编码式 MFEA 存在相似点，也存在本质区别：

- 相似点：都试图在多任务场景中实现知识迁移；
- 区别点：经典 MFEA 的迁移载体通常是统一染色体与跨任务交配，而当前项目的迁移载体是**策略级参数控制经验**；
- 因而更准确的表述应为：**一种面向多任务约束优化的强化学习增强 MFEA 框架**，或者 **MFEA 启发的策略迁移型多任务约束优化方法**。

如果论文必须使用 MFEA 语境，建议写为：

> 本文研究一种 MFEA 启发的强化学习多任务约束优化方法。与经典 MFEA 基于统一种群和隐式基因迁移不同，本文采用跨任务共享强化学习控制器的方式，将知识迁移从“染色体层”提升到“搜索策略层”，实现多任务条件下的动态参数控制。

---

## 1. 问题定义

### 1.1 单任务约束连续优化模型

项目中的每个基准任务都被建模为单目标约束连续优化问题。对于任务 \(T_k\)，其形式化定义为：

$$
\begin{aligned}
\min_{\mathbf{x} \in \Omega_k} \quad & f_k(\mathbf{x}) \\
\text{s.t.} \quad & c_{k,j}(\mathbf{x}) \le 0, \quad j = 1,2,\dots,m_k, \\
& h_{k,\ell}(\mathbf{x}) = 0, \quad \ell = 1,2,\dots,p_k,
\end{aligned}
$$

其中：

- $
  (\mathbf{x} \in \mathbb{R}^{D_k})
  $为决策向量；
  
- $\Omega_k = [\mathbf{l}_k, \mathbf{u}_k]为变量边界；
  $
  
- $
  f_k(\mathbf{x})
  $为目标函数；

- $
  c_{k,j}(\mathbf{x})
  $为不等式约束；

- $
  h_{k,\ell}(\mathbf{x})\
  $为等式约束。

在当前项目中，这一抽象由 `ConstrainedProblem` 实现，统一约定不等式约束写成$
c(\mathbf{x}) \le 0
$，等式约束写成 $h(\mathbf{x}) = 0\
$。

### 1.2 总违约度定义

为了统一处理不等式约束与等式约束，项目定义总约束违约度为：

$$
V_k(\mathbf{x}) = \sum_{j=1}^{m_k} \max\big(c_{k,j}(\mathbf{x}), 0\big)
+ \sum_{\ell=1}^{p_k} \max\big(|h_{k,\ell}(\mathbf{x})| - \delta_k, 0\big),
$$

其中 \(\delta_k\) 是等式约束容差。

若满足

$$
V_k(\mathbf{x}) \le 10^{-12},
$$

则认为个体 \(\mathbf{x}\) 是可行解。

这种违约度设计具有两个优点：

- 不等式约束与等式约束可以统一累加；
- 即便当前种群仍处于不可行区域，也可以用违约下降趋势为搜索与强化学习提供连续反馈。

### 1.3 多任务训练目标

设任务集合为：

$$
\mathcal{T} = \{T_1, T_2, \dots, T_K\}.
$$

项目并未采用“统一种群同时求解所有任务”的经典 MFEA 流程，而是采用“**单次运行优化单个任务，但在训练阶段跨任务共享 RL 控制器**”的机制。因此，本文关注的优化对象除了单任务最优解外，还包括一个跨任务共享策略 \(\pi\)：

$$
\pi^* = \arg\max_{\pi} \mathbb{E}_{T_k \sim p(\mathcal{T})}
\left[
\sum_{t=0}^{G-1} \gamma^t r_t
\right].
$$

其中：

- $
  p(\mathcal{T})
  $

  是任务采样分布；

- r_t 是第 \(t\) 代的强化学习奖励；

- G是总代数；

- \gamma是折扣因子。

换言之，本文的多任务性体现为：**通过多任务训练学习一个可泛化的参数控制器，使其在多个约束任务上均表现良好。**

---

## 2. 理论基础

### 2.1 多任务优化中的知识迁移思想

多任务优化的核心思想是：不同优化任务之间虽然目标函数与约束形式不同，但往往共享某些潜在结构，例如：

- 早期阶段需要更强的探索能力；
- 可行率很低时应优先执行约束修复型搜索；
- 当可行解大量出现后，应逐步转向局部精细搜索。

因此，跨任务迁移不一定必须发生在个体编码层，也可以发生在**搜索控制策略层**。设共享控制器的价值函数为：

$$
Q : \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R},
$$

其中状态空间 \(\mathcal{S}\) 描述当前搜索阶段，动作空间 \(\mathcal{A}\) 描述进化参数组合。若控制器在多任务训练过程中学会如下映射：

$$
s_t \mapsto a_t,
$$

则这种映射本质上是一种跨任务可迁移的搜索经验。

### 2.2 约束优先准则

在约束优化中，仅比较目标函数值是不够的。项目采用可行优先的比较规则。对于两个个体 \(\mathbf{x}_a\) 与 \(\mathbf{x}_b\)，记其评价为：

$$
e_a = (f_a, V_a), \quad e_b = (f_b, V_b).
$$

定义 \(\mathbf{x}_a \succ \mathbf{x}_b\) 当且仅当满足下列条件之一：

$$
\mathbf{x}_a \succ \mathbf{x}_b \iff
\begin{cases}
V_a = 0,\; V_b > 0, \\
V_a = 0,\; V_b = 0,\; f_a < f_b, \\
V_a > 0,\; V_b > 0,\; V_a < V_b, \\
V_a > 0,\; V_b > 0,\; V_a = V_b,\; f_a < f_b.
\end{cases}
$$

这个规则可视为 Deb 可行性规则的一种实现形式。它的优势在于：

- 在有可行解时，搜索焦点自动转向目标值最优；
- 在无可行解时，搜索焦点自动转向违约最小；
- 不需要人为反复调节罚参数参与个体比较。

### 2.3 差分进化与局部搜索的结合

当前项目中的基线 MFEA 可视为一种“**带精英引导与局部随机修复的差分进化框架**”。它兼具：

- 差分变异带来的全局探索性；
- 精英引导带来的收敛性；
- 局部高斯扰动带来的可行域精修能力。

因此，MFEA 的搜索行为可以解释为：

$$
\text{Search} = \text{Global Exploration} + \text{Elite Guidance} + \text{Local Refinement}.
$$

### 2.4 强化学习参数控制基础

将参数控制过程视为马尔可夫决策过程：

$$
\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, r, \gamma \rangle.
$$

其中：

- 状态 \(s_t \in \mathcal{S}\) 描述当前搜索阶段；
- 动作 \(a_t \in \mathcal{A}\) 代表当前代使用的进化参数组合；
- 奖励 \(r_t\) 评价该动作是否促进了搜索质量提升；
- 环境转移由当前种群进化行为隐式决定。

本文采用表格型 Q-learning，更新公式为：

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t)
+ \alpha \left[
 r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)
\right].
$$

其核心思想是：通过多次试错，逐步建立“**在什么搜索状态下，应该采用哪一种参数组合**”的经验表。

---

## 3. 基线算法 MFEA 的算法原理

### 3.1 种群初始化

设种群规模为 \(N\)，第 \(t\) 代种群为：

$$
P^t = \{\mathbf{x}_1^t, \mathbf{x}_2^t, \dots, \mathbf{x}_N^t\}.
$$

初始化阶段，每个个体在变量边界内独立均匀采样：

$$
\mathbf{x}_i^0 \sim U(\mathbf{l}, \mathbf{u}), \quad i = 1,2,\dots,N.
$$

该过程保证了初始解对搜索空间的广泛覆盖。

### 3.2 精英集合构造

根据约束优先规则，对当前种群排序，取前 \(\rho N\) 个个体构成精英集合：

$$
\mathcal{E}^t = \operatorname{Top}_{\rho N}(P^t),
$$

其中 \(\rho \in (0,1)\) 为精英比例。

在默认实验设置中：

$$
N = 70, \quad G = 180, \quad \rho = 0.2.
$$

### 3.3 变异算子

对于每个目标个体 \(\mathbf{x}_i^t\)，随机选择互不相同的个体索引 \(r_1, r_2, r_3 \neq i\)，再从精英集合中随机选取一个精英个体 \(\mathbf{x}_e^t\)。构造变异向量：

$$
\mathbf{v}_i^t = \mathbf{x}_{r_1}^t
+ F_t \left(\mathbf{x}_{r_2}^t - \mathbf{x}_{r_3}^t\right)
+ \beta \left(\mathbf{x}_e^t - \mathbf{x}_i^t\right),
$$

其中：

- \(F_t\) 为差分缩放因子；
- \(\beta = 0.15\) 为固定精英引导系数。

这个设计同时引入了三类信息：

- 群体差分方向；
- 当前个体与精英个体的偏差方向；
- 参数 \(F_t\) 对搜索跨度的调制作用。

### 3.4 交叉算子

采用二项式交叉生成试验个体 \(\mathbf{u}_i^t\)。对每一维 \(d\)，有：

$$
u_{i,d}^t =
\begin{cases}
v_{i,d}^t, & \text{if } rand_d < CR_t \text{ or } d = d_{rand}, \\
x_{i,d}^t, & \text{otherwise},
\end{cases}
$$

其中：

- \(CR_t\) 为交叉概率；
- \(d_{rand}\) 是随机指定的一维，保证试验个体至少有一维来自变异向量。

### 3.5 局部搜索算子

为进一步提升约束修复与可行域微调能力，项目在试验个体上引入概率型局部高斯扰动。若满足

$$
rand < p_{ls,t},
$$

则执行：

$$
\mathbf{u}_i^t \leftarrow \mathbf{u}_i^t + \boldsymbol{\epsilon}_i^t,
$$

其中：

$$
\epsilon_{i,d}^t \sim \mathcal{N}\left(0, \left((u_d - l_d) \sigma_{ls,t}\right)^2\right).
$$

这里：

- \(p_{ls,t}\) 为局部搜索触发概率；
- \(\sigma_{ls,t}\) 为局部扰动尺度；
- 扰动标准差随每一维变量搜索区间线性缩放，因此具备尺度自适应性。

### 3.6 边界修复

若试验个体越界，则执行截断修复：

$$
\mathbf{u}_i^t \leftarrow \operatorname{clip}(\mathbf{u}_i^t, \mathbf{l}, \mathbf{u}).
$$

### 3.7 一对一选择机制

试验个体与父代个体按约束优先规则进行比较：

$$
\mathbf{x}_i^{t+1} =
\begin{cases}
\mathbf{u}_i^t, & \text{if } \mathbf{u}_i^t \succ \mathbf{x}_i^t, \\
\mathbf{x}_i^t, & \text{otherwise}.
\end{cases}
$$

这种选择方式属于典型的精英保留型替换，保证单个位置上的个体不会退化。

### 3.8 代际统计量

项目在每一代提取如下统计量：

1. 最优可行目标值：

$$
F_t^{best} = \min_{i:V(\mathbf{x}_i^t)=0} f(\mathbf{x}_i^t).
$$

若当前代无可行解，则记为 NaN。

2. 最小违约度：

$$
V_t^{min} = \min_{1 \le i \le N} V(\mathbf{x}_i^t).
$$

3. 评分函数：

$$
S(\mathbf{x}_i^t) =
\begin{cases}
f(\mathbf{x}_i^t), & V(\mathbf{x}_i^t)=0, \\
P + V(\mathbf{x}_i^t), & V(\mathbf{x}_i^t)>0,
\end{cases}
$$

其中 \(P\) 为大罚值，项目默认取：

$$
P = 10^6.
$$

因此，最优评分定义为：

$$
S_t^{best} = \min_{1 \le i \le N} S(\mathbf{x}_i^t).
$$

4. 种群可行率：

$$
\phi_t = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(V(\mathbf{x}_i^t)=0).
$$

这些统计量不仅用于日志输出，也为 RL 控制器提供状态与奖励构造基础。

---

## 4. RL-MFEA 的算法设计原理

### 4.1 分层架构设计

RL-MFEA 采用“进化搜索器 + 强化学习控制器”的分层结构：

- 进化搜索器负责在连续决策空间中生成候选解；
- 强化学习控制器负责根据当前搜索状态动态选择下一代的参数动作。

其本质可写为：

$$
\text{RL-MFEA} = \text{MFEA Search Kernel} + \text{RL-based Parameter Scheduler}.
$$

这种分层设计相比“RL 直接输出决策变量”更适合约束连续优化，因为：

- 决策变量维度高，直接学习难度大；
- 参数控制空间低维、离散且语义清晰；
- 进化算法天然适合处理多峰和复杂可行域。

### 4.2 动作空间设计

每个动作表示一组完整的进化参数组合：

$$
a_m = (F_m, CR_m, p_{ls,m}, \sigma_{ls,m}), \quad m = 1,2,\dots,M.
$$

在默认配置下，动作空间包含 4 种搜索模式：

1. 大步探索：

$$
a_1 = (0.95, 0.75, 0.05, 0.08)
$$

2. 均衡搜索：

$$
a_2 = (0.70, 0.90, 0.10, 0.04)
$$

3. 可行域精修：

$$
a_3 = (0.45, 0.95, 0.20, 0.02)
$$

4. 约束修复优先：

$$
a_4 = (0.55, 0.65, 0.30, 0.03)
$$

这一动作设计具有明显的可解释性：不同动作分别偏向全局搜索、平衡搜索、局部开发与可行域修复。

### 4.3 状态空间设计

项目状态由三项统计量构成：

$$
s_t = (p_t, f_t, i_t),
$$

其中：

- \(p_t\)：搜索进度；
- \(f_t\)：当前种群可行率；
- \(i_t\)：最近一代改进幅度。

#### 4.3.1 搜索进度

$$
\text{progress}_t = \frac{t}{G}.
$$

#### 4.3.2 可行率

$$
\text{feasibility}_t = \phi_t = \frac{1}{N}\sum_{i=1}^N \mathbb{I}(V(\mathbf{x}_i^t)=0).
$$

#### 4.3.3 改进幅度

设上一代最优评分为 \(S_{t-1}^{best}\)，当前代最优评分为 \(S_t^{best}\)，则原始改进幅度定义为：

$$
\Delta_t^{score} = \frac{S_{t-1}^{best} - S_t^{best}}{|S_{t-1}^{best}| + \varepsilon},
$$

其中 \(\varepsilon = 10^{-12}\)。

为了避免偶发大波动对 Q-learning 学习造成干扰，项目进一步执行截断：

$$
\widetilde{\Delta}_t^{score} = \operatorname{clip}(\Delta_t^{score}, -1, 1).
$$

### 4.4 状态离散化

由于使用表格型 Q-learning，连续状态必须映射为离散状态。定义桶化函数：

$$
\operatorname{bucket}(z; L, U, B)
= \min\left(B-1,
\left\lfloor \frac{\min(\max(z,L),U)-L}{(U-L)/B} \right\rfloor \right).
$$

于是：

$$
p_t = \operatorname{bucket}(\text{progress}_t; 0, 1, B_p),
$$

$$
f_t = \operatorname{bucket}(\phi_t; 0, 1, B_f),
$$

$$
i_t = \operatorname{bucket}(\widetilde{\Delta}_t^{score}; -1, 1, B_i).
$$

最终编码状态为：

$$
s_t = \texttt{"p"}p_t\texttt{"|f"}f_t\texttt{"|i"}i_t.
$$

项目默认参数为：

$$
B_p = 10, \quad B_f = 6, \quad B_i = 7.
$$

这种设计使不同任务、不同维度、不同目标尺度下的搜索阶段，都能被压缩到一个统一状态空间中，便于共享策略迁移。

### 4.5 奖励函数设计

RL-MFEA 的奖励由三部分线性加权组成：

- 最优评分改进；
- 最小违约下降；
- 可行率变化。

先定义最小违约改变量：

$$
\Delta_t^{viol} = \frac{V_{t-1}^{min} - V_t^{min}}{|V_{t-1}^{min}| + \varepsilon},
$$

并执行截断：

$$
\widetilde{\Delta}_t^{viol} = \operatorname{clip}(\Delta_t^{viol}, -1, 1).
$$

再定义可行率变化：

$$
\Delta_t^{fea} = \phi_t - \phi_{t-1}.
$$

最终奖励定义为：

$$
r_t = w_1 \widetilde{\Delta}_t^{score}
+ w_2 \Delta_t^{fea}
+ w_3 \widetilde{\Delta}_t^{viol}.
$$

默认权重为：

$$
w_1 = 1.0, \quad w_2 = 0.4, \quad w_3 = 0.3.
$$

这一奖励函数有三个重要意义：

1. 在尚未找到可行解时，\(\widetilde{\Delta}_t^{viol}\) 和 \(\Delta_t^{fea}\) 仍可提供有效反馈；
2. 在找到可行解后，\(\widetilde{\Delta}_t^{score}\) 将主导目标优化；
3. 奖励信号兼顾“进入可行域”和“优化目标值”两种能力，适合复杂约束问题。

### 4.6 动作选择策略

项目采用 \(\epsilon\)-greedy 策略进行动作选择：

$$
a_t =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon, \\
\arg\max_{a \in \mathcal{A}} Q(s_t, a), & \text{otherwise}.
\end{cases}
$$

训练阶段开启探索，评估阶段采用贪婪策略，即仅根据当前 \(Q\) 值选择最优动作。

### 4.7 Q-learning 更新机制

价值函数更新为：

$$
Q(s_t,a_t) \leftarrow Q(s_t,a_t)
+ \alpha \left[r_t + \gamma \max_{a'}Q(s_{t+1},a') - Q(s_t,a_t)\right].
$$

默认参数设置为：

$$
\alpha = 0.15, \quad \gamma = 0.95.
$$

探索率衰减公式为：

$$
\epsilon \leftarrow \max(\epsilon_{min}, \epsilon \cdot \eta),
$$

其中默认：

$$
\epsilon_0 = 0.30, \quad \epsilon_{min} = 0.04, \quad \eta = 0.992.
$$

### 4.8 跨任务共享训练机制

在训练阶段，项目从任务集 \(\mathcal{T}\) 中随机采样一个任务，并在该任务上完整运行一轮 RL-MFEA。对第 \(e\) 个 episode，可写为：

$$
T^{(e)} \sim \text{Uniform}(\mathcal{T}).
$$

然后在该任务上更新共享 \(Q\) 表：

$$
Q \leftarrow \mathcal{U}(Q; T^{(e)}),
$$

其中 \(\mathcal{U}(\cdot)\) 表示在单个任务 episode 上执行完整的代际交互与 TD 更新。

经过多个 episode 后，得到共享策略：

$$
Q^* \approx \arg\max_Q \mathbb{E}_{T \sim p(\mathcal{T})}[R(T;Q)].
$$

这说明项目的迁移载体并非染色体本身，而是 **Q 表中累积的参数控制经验**。

---

## 5. 算法工作流程

### 5.1 训练阶段

RL-MFEA 训练流程可概括为：

1. 初始化共享 Q 表；
2. 从多任务集合中随机抽取一个训练任务；
3. 初始化种群并编码初始状态；
4. 在每一代根据当前状态选择一个参数动作；
5. 使用该动作执行一代 MFEA 进化；
6. 依据评分改进、违约下降和可行率变化计算奖励；
7. 使用 Q-learning 更新 \(Q(s,a)\)；
8. 在 episode 结束后衰减探索率；
9. 多次重复，最终输出共享 Q 表。

### 5.2 测试阶段

在测试阶段，不再更新 Q 表，仅使用训练后的贪婪策略：

$$
a_t = \arg\max_{a \in \mathcal{A}} Q(s_t,a).
$$

然后分别在各任务、各随机种子上，对比：

- 固定参数的 MFEA；
- 动态调参的 RL-MFEA。

---

## 6. 理论分析

### 6.1 个体层面的非退化性质

由于采用一对一精英保留替换机制，对于任意个体位置 \(i\)，都有：

$$
\mathbf{x}_i^{t+1} \succeq \mathbf{x}_i^t.
$$

因此，对整个种群中按约束优先规则定义的最优个体 \(\mathbf{x}_*^t\)，可得：

$$
\mathbf{x}_*^{t+1} \succeq \mathbf{x}_*^t.
$$

这说明最优个体在比较器意义下具有非退化性。尽管这并不等价于全局最优收敛证明，但至少说明算法具备稳定的精英保留属性。

### 6.2 评分序列与学习稳定性

定义每代最优评分为 \(S_t^{best}\)。在实际问题中，由于个体替换遵循可行优先比较，而评分函数采用“大罚值 + 违约度”的平滑形式，因此严格意义上并不能直接证明 \(S_t^{best}\) 全局单调。然而，在默认罚值足够大的情况下，评分变化与比较器趋势基本一致，这使其适合作为 RL 奖励构造依据。

### 6.3 Q-learning 的适用性分析

经典 Q-learning 的收敛性要求环境平稳且所有状态动作对被充分访问。但在本文中：

- 环境由进化种群组成，具有明显非平稳性；
- 状态是对种群统计量的离散近似；
- 动作影响未来种群分布，因此转移过程复杂。

因此，本文不声称理论上的严格收敛，而将 Q-learning 视为一种**在线自适应控制机制**。其价值在于：

- 低维动作空间易于学习；
- 状态离散化降低了控制复杂度；
- 多任务共享训练提升了经验复用效率。

### 6.4 时间复杂度分析

设：

- 种群规模为 \(N\)；
- 维度为 \(D\)；
- 总代数为 \(G\)；
- 动作数为 \(M\)；
- 单次问题评估成本为 \(C_{eval}\)。

则单代 MFEA 的主要计算成本包括：

1. 精英排序：

$$
O(N \log N)
$$

2. 变异、交叉、边界修复：

$$
O(ND)
$$

3. 个体评估：

$$
O(NC_{eval})
$$

因此，单次 MFEA 运行总复杂度近似为：

$$
O\left(G(N\log N + ND + NC_{eval})\right).
$$

RL-MFEA 额外增加：

- 状态编码：\(O(1)\)；
- 动作选择：\(O(M)\)；
- Q 值更新：\(O(M)\) 或在实现上近似 \(O(1)\) 到 \(O(M)\)。

故 RL-MFEA 的总复杂度为：

$$
O\left(G(N\log N + ND + NC_{eval} + M)\right).
$$

由于 \(M\) 很小，RL 带来的额外开销通常远小于目标函数评估成本，因此整体代价可控。

### 6.5 跨任务迁移机理分析

经典 MFEA 通过统一编码种群在任务间传递隐式结构信息；本文则通过共享 Q 表传递“搜索调度知识”。其迁移机理可概括为：

$$
\text{Transfer Knowledge}
= \text{Policy over Search Modes}
\neq \text{Direct Solution Exchange}.
$$

也就是说，任务之间共享的不是候选解，而是“在某种搜索状态下，哪类参数动作更有效”的元知识。这种迁移方式具有以下优点：

- 不依赖任务维度一致性；
- 不要求统一染色体编码；
- 对不同约束结构具有更好的鲁棒性；
- 更适合将来接入异构约束测试集。

### 6.6 局限性分析

当前项目虽然具有清晰的策略迁移思想，但仍存在以下局限：

1. 状态表达较粗糙，仅使用进度、可行率和改进幅度三项统计量；
2. 动作空间为人工设计，尚未实现自动连续参数控制；
3. Q-learning 为表格法，状态规模增大后可扩展性有限；
4. 当前多任务性主要体现在控制器共享，尚未实现经典 MFEA 意义上的统一种群协同进化。

这些局限可以自然导向后续研究方向，例如：

- 用深度强化学习替代表格法；
- 引入更丰富的种群统计特征；
- 设计连续动作空间进行参数精细控制；
- 与统一编码式 MFEA 进行融合，构建双层迁移框架。

---

## 7. 伪代码

### 算法 1：RL-MFEA 多任务训练过程

```text
Algorithm 1 RL-MFEA Training on Multiple Constrained Tasks
Input:
    task set T = {T1, T2, ..., TK}
    action set A
    Q-table Q
    population size N
    generations G
    training episodes E
Output:
    learned Q-table Q

1: Initialize Q(s, a) = 0 for all visited states s and actions a
2: for episode = 1 to E do
3:     Sample a task Tk from T
4:     Initialize population P0 uniformly within bounds
5:     Evaluate P0 and compute S0_best, V0_min, phi0
6:     Encode initial state s0 = Encode(0, phi0, 0)
7:     for t = 1 to G do
8:         Select action at using epsilon-greedy policy over Q(st-1, ·)
9:         Use action at = (F, CR, pls, sigmals) to evolve one generation
10:        Obtain Pt and compute St_best, Vt_min, phit
11:        Compute reward:
              improvement = clip((St-1_best - St_best) / (|St-1_best| + eps), -1, 1)
              violation   = clip((Vt-1_min - Vt_min) / (|Vt-1_min| + eps), -1, 1)
              feasibility = phit - phit-1
              rt = w1 * improvement + w2 * feasibility + w3 * violation
12:        Encode next state st
13:        Update Q(st-1, at)
14:     end for
15:     Decay epsilon
16: end for
17: return Q
```

### 算法 2：给定动作下的一代进化过程

```text
Algorithm 2 One-Generation Evolution under Action a
Input:
    current population Pt
    evaluations Et
    action a = (F, CR, pls, sigmals)
    elite fraction rho
Output:
    next population Pt+1

1: Rank all individuals by feasibility-first rule
2: Select top rho*N individuals as elite set E_t
3: for each target individual xi in Pt do
4:     Randomly choose r1, r2, r3 != i
5:     Randomly choose xe from elite set E_t
6:     Mutation:
           vi = xr1 + F * (xr2 - xr3) + 0.15 * (xe - xi)
7:     Crossover:
           ui,j = vi,j if rand < CR or j = jrand
                  xi,j otherwise
8:     With probability pls:
           ui <- ui + N(0, ((u-l) * sigmals)^2)
9:     Repair ui by boundary clipping
10:    Evaluate ui
11:    If ui is better than xi under feasibility-first comparison:
           replace xi by ui
12: end for
13: return Pt+1
```

### 算法 3：RL-MFEA 评估流程

```text
Algorithm 3 Evaluation of RL-MFEA
Input:
    learned Q-table Q
    task set T
    random seed set S
Output:
    performance records and statistics

1: for each seed s in S do
2:     for each task Tk in T do
3:         Run baseline MFEA with fixed parameters
4:         Run RL-MFEA with greedy policy using learned Q-table
5:         Record final objective, violation, feasibility, and final score
6:     end for
7: end for
8: For each task, compute summary statistics
9: Apply paired sign test between MFEA and RL-MFEA
10: Output significance and relative improvement results
```

---

## 8. 实验设计章节草案

### 8.1 实验目的

实验主要验证以下问题：

1. 引入强化学习动态参数控制后，RL-MFEA 是否优于固定参数的 MFEA；
2. 共享 RL 控制器是否能够在多任务训练后获得稳定的跨任务收益；
3. 奖励函数中“目标改进、违约下降、可行率提升”三部分是否具有互补性；
4. RL 控制器是否能够学到具有可解释性的搜索模式切换规律。

### 8.2 基准问题

本文采用 CEC2006 全 24 个约束连续优化测试问题作为实验基准：

$$
\{g01, g02, \dots, g24\}.
$$

这些问题具有以下特点：

- 变量维度不一致；
- 含不等式约束、等式约束或二者混合；
- 可行域复杂，部分问题可行区域极窄；
- 具有代表性的约束优化难度。

### 8.3 参数设置

根据项目默认配置，实验参数设置为：

- 种群规模：\(N=70\)；
- 最大迭代代数：\(G=180\)；
- 精英比例：\(\rho = 0.2\)；
- 罚值：\(P = 10^6\)；
- 训练回合数：\(E=180\)；
- 测试随机种子数：8。

Q-learning 参数为：

$$
\alpha = 0.15, \quad \gamma = 0.95,
$$

$$
\epsilon_0 = 0.30, \quad \epsilon_{min} = 0.04, \quad \eta = 0.992.
$$

状态离散化参数为：

$$
B_p = 10, \quad B_f = 6, \quad B_i = 7.
$$

### 8.4 评价指标

项目中已实现并适合在论文中使用的评价指标包括：

1. 最终目标函数值；
2. 最终总违约度；
3. 可行率；
4. 最终评分 \(S(\mathbf{x})\)；
5. 平均相对改进率；
6. 显著性检验结果。

对于任务 \(T_k\)，若 MFEA 与 RL-MFEA 的平均最终评分分别为 \(\bar{S}_k^{MFEA}\) 与 \(\bar{S}_k^{RL}\)，则相对改进率定义为：

$$
\text{Imp}_k(\%) = \frac{\bar{S}_k^{MFEA} - \bar{S}_k^{RL}}{|\bar{S}_k^{MFEA}|} \times 100\%.
$$

若 \(\text{Imp}_k > 0\)，说明 RL-MFEA 在该任务上优于基线。

### 8.5 显著性检验

项目采用配对符号检验。对同一任务、同一随机种子下的两个算法结果做配对比较：

- 若 RL-MFEA 更优，记为 win；
- 若 MFEA 更优，记为 loss；
- 若二者相同，记为 tie。

设：

- wins 为胜出次数；
- losses 为落败次数；
- \(n = wins + losses\)。

则 rank-biserial effect size 定义为：

$$
r_{rb} = \frac{wins - losses}{n}.
$$

其中：

- \(r_{rb} > 0\) 表示 RL-MFEA 更常胜出；
- \(r_{rb} < 0\) 表示基线更常胜出。

### 8.6 消融实验建议

为了增强论文学术说服力，建议补充以下消融实验：

1. 去掉可行率奖励项：

$$
r_t = w_1 \widetilde{\Delta}_t^{score} + w_3 \widetilde{\Delta}_t^{viol}
$$

2. 去掉违约下降奖励项：

$$
r_t = w_1 \widetilde{\Delta}_t^{score} + w_2 \Delta_t^{fea}
$$

3. 去掉局部搜索动作维度，仅控制 \(F\) 与 \(CR\)；
4. 每个任务单独训练一个 Q 表，与共享 Q 表做对比；
5. 固定使用单一动作，与动态动作选择对比。

这些消融可分别验证：

- 奖励设计是否合理；
- 多任务共享训练是否有效；
- 动作空间是否真的提供了可利用的多样搜索模式。

### 8.7 可视化建议

项目当前已支持以下图形输出，建议在论文中使用：

- 各任务收敛曲线；
- RL 相对改进柱状图；
- 显著性胜负统计图。

进一步建议增加：

- 动作使用频率热图；
- 不同搜索阶段下的动作分布图；
- 可行率随代数变化曲线；
- 平均最小违约度变化曲线。

这些图有助于解释 RL 控制器学到了什么，而不只是展示最终结果。

---

## 9. 创新点总结

结合当前项目代码与方法设计，论文可提炼出以下创新点：

### 创新点 1：提出一种策略迁移型多任务约束优化框架

不同于经典 MFEA 依赖统一编码种群和跨任务交配，本文提出共享强化学习控制器的多任务约束优化框架，将知识迁移从解表示层转移到搜索策略层，从而避免了任务维度与编码一致性的强依赖。

### 创新点 2：设计了兼顾目标、可行率与违约变化的奖励函数

本文将目标优化、约束修复和可行域进入过程统一纳入奖励设计，使强化学习控制器在不可行阶段和可行阶段都能获得连续有效反馈，增强了对复杂约束问题的适应能力。

### 创新点 3：构造了具有明确语义的离散动作空间

本文不让强化学习直接输出复杂连续参数，而是构建“大步探索、均衡搜索、可行域精修、约束修复优先”等具有明确优化含义的搜索动作，从而兼顾学习稳定性与结果可解释性。

### 创新点 4：形成了可扩展的跨任务共享参数控制机制

本文方法对不同维度、不同约束结构的问题采用统一状态映射与共享控制器训练，说明策略级迁移能够在异构约束任务之间发挥作用，为今后扩展到其它测试集或工业约束优化问题提供了可复用框架。

---

## 10. 可直接写入论文的方法描述段落

下面给出一段可以直接进入论文正文的方法描述：

> 为提升多任务约束优化中进化参数设置的自适应能力，本文提出一种基于 Q-learning 的强化学习增强进化算法 RL-MFEA。该方法以 MFEA 为基础搜索内核，在每一代进化前根据当前搜索状态动态选择参数动作，从而在不同搜索阶段实现探索与开发能力的自适应切换。具体而言，本文以搜索进度、种群可行率和最近一代性能改进幅度作为强化学习状态，以若干组具有明确语义的进化参数组合作为动作，并构造由最优评分改进、最小违约下降和可行率提升共同组成的奖励函数。与经典 MFEA 依赖统一编码与隐式跨任务基因迁移不同，本文采用跨任务共享强化学习控制器的方式，将知识迁移从解空间映射为参数控制策略，从而使算法能够在多个异构约束任务之间复用搜索经验。实验在 CEC2006 全 24 个约束优化基准上开展，并通过多随机种子统计与显著性检验验证所提方法的有效性。

---

## 11. 章节结构建议

如果你要把这份内容嵌入正式论文，建议组织为如下章节：

### 第 2 章 相关理论基础

- 约束连续优化问题定义；
- 多任务优化与知识迁移思想；
- 差分进化与精英保留机制；
- Q-learning 基本原理。

### 第 3 章 RL-MFEA 算法设计

- MFEA 基线机制；
- RL 控制器建模；
- 状态空间、动作空间、奖励函数；
- 多任务共享训练机制；
- 伪代码与复杂度分析。

### 第 4 章 实验设计与结果分析

- CEC2006 数据集与参数设置；
- 对比算法与评价指标；
- 消融实验；
- 收敛分析与显著性分析。

---

## 12. 与项目实现的对应关系

为确保论文描述与代码一致，可在撰写中对应如下模块：

- 问题抽象：`src/core/problem.py`
- 约束优先比较器与动作定义：`src/algorithms/base.py`
- 基线进化逻辑：`src/algorithms/mfea.py`
- RL 控制逻辑：`src/algorithms/rl_mfea.py`
- Q-learning 智能体：`src/rl/q_agent.py`
- 状态离散化：`src/rl/state_encoder.py`
- 多任务训练与评估流程：`src/experiments/runner.py`
- 实验默认配置：`configs/cec2006_shared_main.yaml`

---

## 13. 后续可继续扩展的内容

如果后续还要继续打磨论文，建议优先补充以下几部分：

1. 更标准的“相关工作”综述；
2. 与经典 MFEA 的机制差异对比表；
3. 更正式的符号表；
4. 任务层面与总体层面的统计检验结果表格；
5. Q 表学习行为可视化分析；
6. 失败案例与局限性讨论。

这份文稿的目标不是替代最终定稿，而是为你的论文提供一份**紧贴当前项目实现、公式充分、结构完整、可直接扩写**的算法章节基础稿。
