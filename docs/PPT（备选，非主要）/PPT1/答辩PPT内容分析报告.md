# 毕业论文答辩 PPT 内容分析报告

## 一、论文侧分析

### 1. 研究问题

**核心问题**：带约束的进化多任务优化中，固定参数调度策略难以在探索、约束修复与精修阶段间自适应切换，对复杂约束场景适应性不足。

**现有方法不足**：
- 传统多任务优化在候选解层面共享知识，对异构约束任务易引发负迁移
- DE/CDE 参数敏感，但固定参数无法根据搜索阶段动态调整
- 现有 RL-EA 研究多关注训练阶段，较少系统考虑测试部署稳定性
- 表格型 Q-learning 存在状态覆盖不足问题，未见状态决策无依据

### 2. 核心方法：RL-CDE 框架

**双层架构**：
- **底层**：约束差分进化（CDE）搜索内核 — 精英引导变异 + 二项式交叉 + 概率局部搜索 + 可行优先替换 + 方向性约束修复
- **上层**：跨任务共享的 Q-learning 参数控制器 — 每代选择一组进化参数（F, CR, 局部搜索, 约束修复）

**关键技术点**：
1. **状态编码**：搜索进度(p) + 种群可行率(f) + 评分改进幅度(i) + 违约严重度(v) + 任务元特征，离散化为管道分隔字符串键
2. **动作空间**：6 种语义化动作（baseline / large_step_explore / balanced_search / feasible_region_refine / constraint_repair_first / stable_refine）
3. **阶段感知奖励**：四级复合奖励（目标改进 + 违约下降 + 可行率提升 + 档案改进），含事件型奖励/惩罚和阶段权重切换
4. **三项部署稳定机制**（首次提出）：
   - 平衡任务采样（difficulty_weighted）：基于 EMA 统计量动态调整训练任务访问频率
   - 未知状态近邻回退：Q 表近邻检索缓解状态稀疏
   - 脆弱阶段动作约束：限制安全动作子集防止可行状态退化

### 3. 实验设计

**测试集**：
- CEC2006 约束连续优化（22 题，g01–g24）
- CEC2020 RWCO 真实世界约束优化（17/18 题子集）

**实验协议**：
- 共享任务协议（训练=验证=测试）：验证策略级共享收益上限
- 显式 train/validation/test 拆分协议：验证未见任务泛化能力

**基线方法**：固定参数 CDE（同结构，参数固定）

**统计方法**：Wilcoxon signed-rank test、bootstrap 置信区间、rank-biserial 效应量、配对 sign test

### 4. 核心结论

| 实验组 | 改进/总 | 退化 | 显著更差 | 平均 PIR |
|--------|---------|------|----------|----------|
| CEC2006 共享 | 15/22 | 0 | 0 | 9.15% |
| CEC2006 拆分 | 4/5 | 0 | 0 | 49.90% |
| RWCO 共享 | 10/17 | 1 | 0 | 14.40% |
| RWCO 拆分 | 4/4 | 0 | 0 | 5.31% |

**核心创新点**：
1. 将知识迁移载体从候选解层面扩展到参数控制策略层面（共享 Q 表）
2. 首次提出三项表格型 RL 部署稳定机制
3. 阶段感知奖励 + 语义化动作空间的设计
4. 四组实验均无统计显著更差任务，验证了策略安全性

---

## 二、代码侧分析

### 1. 项目结构

```
RL/
├── scripts/                    # 入口脚本
│   ├── run_experiment.py       # 主实验入口 → ExperimentRunner
│   ├── train_rl.py             # 仅训练 RL 控制器
│   ├── run_ablation.py         # 消融实验
│   ├── validate_cec2006.py     # 公式一致性校验
│   └── reuse_qtable_evaluate.py # Q 表迁移评估
├── src/
│   ├── core/                   # 数据类型与问题抽象
│   │   ├── problem.py          # ConstrainedProblem 基类
│   │   └── types.py            # Evaluation, GenerationSnapshot, OptimizationResult
│   ├── benchmarks/             # 测试集实现
│   │   ├── cec2006.py          # CEC2006 问题
│   │   ├── cec2020_rwco.py     # CEC2020 RWCO 问题
│   │   └── registry.py         # 统一入口 build_problem/build_tasks
│   ├── algorithms/             # 优化算法
│   │   ├── base.py             # CDEAction, Optimizer ABC, ConstraintComparator
│   │   ├── cde.py             # CDEOptimizer（固定参数基线）
│   │   └── rl_cde.py          # RLCDEOptimizer（RL 控制版）
│   ├── rl/                     # RL 组件
│   │   ├── q_agent.py          # TabularQAgent（Q-learning 核心）
│   │   └── state_encoder.py    # StateEncoder（连续→离散编码）
│   ├── experiments/            # 实验编排
│   │   ├── runner.py           # ExperimentRunner（训练+评估+统计+报告）
│   │   ├── metrics.py          # 显著性检验、PIR、STR/NTR 等指标
│   │   └── report.py           # Markdown 报告 + matplotlib 图表生成
│   └── utils/                  # 配置加载、IO 工具
├── configs/                    # YAML 实验配置
│   └── ablation/               # 消融实验配置
├── outputs/                    # 实验输出（带时间戳目录）
└── tests/                      # 单元测试
```

### 2. 核心算法实现映射

| 论文方法 | 代码位置 | 关键函数/类 |
|----------|----------|-------------|
| CDE 搜索内核 | `src/algorithms/cde.py` | `evolve_one_generation()` — 单代进化（变异+交叉+局部搜索+修复+替换） |
| 方向性约束修复 | `src/algorithms/cde.py` | `_directional_repair_candidate()` — 有限差分 Jacobian 修复 |
| 精英引导变异 | `src/algorithms/cde.py:343` | `mutant = population[r1] + F*(population[r2]-population[r3]) + 0.15*(elite-population[i])` |
| epsilon 约束松弛 | `src/algorithms/cde.py` | `scheduled_constraint_tolerance()` — 逐代衰减 |
| 严格 best-so-far 档案 | `src/algorithms/cde.py` | `update_strict_archive()` — 零容差可行优先 |
| Q-learning 控制器 | `src/rl/q_agent.py` | `TabularQAgent` — epsilon-greedy + TD(0) 更新 + 近邻估计 |
| 状态编码 | `src/rl/state_encoder.py` | `StateEncoder.encode()` — 连续量分箱→管道分隔键 |
| RL-CDE 优化器 | `src/algorithms/rl_cde.py` | `RLCDEOptimizer.optimize()` — 代际耦合主循环 |
| 阶段感知奖励 | `src/algorithms/rl_cde.py` | `_compute_reward()` — 四组件 + 阶段权重 + 事件奖励 |
| 部署安全机制 | `src/algorithms/rl_cde.py` | `_select_action_info()` → `_phase_safe_action_index()` / `_heuristic_action_index()` / 近邻回退 |
| 语义化动作空间 | `src/algorithms/rl_cde.py:111-131` | 通过 `_argmax_action()` 按语义公式选择 explore/repair/refine/stable_refine 索引 |
| 平衡任务采样 | `src/experiments/runner.py` | `_sample_training_task_index()` + `_task_sampling_weights()` |
| 消融模式 | `src/algorithms/rl_cde.py:315-327` | `_select_action_info()` 中按 ablation.mode 分支 |

### 3. 关键数据流

**训练流程**：
```
ExperimentRunner.train_rl()
  → 循环 train_episodes:
    → _sample_training_task_index()  # difficulty_weighted 采样
    → RLCDEOptimizer.optimize(task, training=True)
      → 循环 generations:
        → StateEncoder.encode() → state
        → _select_action_info() → action  # epsilon-greedy + 近邻
        → evolve_one_generation(action) → population, evals, stats
        → _compute_reward() → reward
        → pending_updates.append(state, action, reward, next_state)
        → _flush_pending_updates() → agent.update()  # 窗口化 Q 更新
    → agent.decay_epsilon()
  → 保存 q_table.json
```

**评估流程**：
```
ExperimentRunner.evaluate()
  → _evaluate_split(test_tasks, seeds)
    → 对每个 seed × task:
      → CDEOptimizer.optimize() → baseline_result
      → RLCDEOptimizer.optimize(training=False) → rl_result
        → 部署期: _select_action_info() 使用 phase_safe + 近邻 + 启发式回退
  → build_statistics() → task_stats, significance
  → summarize_rl_effect() → PIR, STR, NTR, RTS, TE
  → plot_convergence(), plot_improvement_bars(), plot_significance()
  → write_dual_markdown_reports()
```

### 4. 实验脚本与复现

| 目标 | 命令 |
|------|------|
| CEC2006 全量实验 | `python scripts/run_experiment.py --config configs/cec2006_shared_main.yaml` |
| CEC2020 RWCO 实验 | `python scripts/run_experiment.py --config configs/cec2020_rwco_shared_main.yaml` |
| 消融实验 | `python scripts/run_ablation.py` |
| 跳过训练仅评估 | `python scripts/run_experiment.py --config ... --skip-training` |
| Q 表迁移评估 | `python scripts/reuse_qtable_evaluate.py --source-output-dir ...` |

---

## 三、论文-代码映射

### 核心方法 → 代码

| 论文章节 | 论文内容 | 代码文件:函数 |
|----------|----------|---------------|
| §3.2 基线 CDE | 差分变异 + 精英引导 + 交叉 + 局部搜索 + 替换 | `src/algorithms/cde.py:evolve_one_generation()` |
| §3.2 约束修复 | 方向性修复 + 随机修复 | `src/algorithms/cde.py:_directional_repair_candidate()` + `_repair_candidate()` |
| §3.3.2 状态空间 | 进度/可行率/改进/违约 + 分箱编码 | `src/rl/state_encoder.py:StateEncoder.encode()` |
| §3.3.3 动作空间 | 6 种语义动作 | `src/algorithms/rl_cde.py:111-131` (explore/repair/refine/stable_refine 索引) |
| §3.3.4 奖励函数 | 四组件 + 阶段感知 + 事件奖励 | `src/algorithms/rl_cde.py:_compute_reward()` |
| §3.4.1 平衡采样 | difficulty_weighted 采样 | `src/experiments/runner.py:_task_sampling_weights()` |
| §3.4.2 近邻回退 | Q 表近邻检索 + 启发式回退 | `src/rl/q_agent.py:estimate_values_from_neighbors()` + `src/algorithms/rl_cde.py:_heuristic_action_index()` |
| §3.4.3 脆弱阶段约束 | 阶段安全动作掩码 | `src/algorithms/rl_cde.py:_phase_safe_action_index()` |
| §3.5 代际耦合 | RL 每代选一次动作驱动 CDE | `src/algorithms/rl_cde.py:optimize()` 主循环 |
| §4.5 迁移指标 | PIR, STR, NTR, RTS, TE | `src/experiments/metrics.py` + `src/experiments/runner.py:summarize_rl_effect()` |
| §4.6 统计检验 | Wilcoxon, bootstrap, rank-biserial | `src/experiments/metrics.py:paired_significance_summary()` |

### 实验结果 → 输出

| 论文图表 | 来源脚本 | 输出位置 |
|----------|----------|----------|
| 表 5.1 四组实验协议 | `scripts/run_experiment.py` | `outputs/*/summary.json` → `task_splits`, `train_episodes` |
| 表 5.2 总体迁移效果 | `scripts/run_experiment.py` | `outputs/*/summary.json` → `rl_effect` |
| 表 5.3–5.6 任务级结果 | `scripts/run_experiment.py` | `outputs/*/raw_results.csv` + `summary.json` → `task_stats` |
| 表 5.7 消融对比 | `scripts/run_ablation.py` | `outputs/ablation_*/summary.json` |
| 图 5.1–5.4 收敛曲线 | `src/experiments/report.py:plot_convergence()` | `outputs/*/figures/convergence_*.png` |
| 图 5.5–5.11 拆分收敛 | 同上 | 同上 |
| 图 5.12 消融概览 | `src/experiments/report.py:plot_improvement_bars()` | `outputs/*/figures/improvement_*.png` |

---

## 四、PPT 框架建议（25 页）

> 页数从 22 扩展至 25，主要增加：研究改进点独立页（1）、消融实验独立页（1）、综合讨论独立页（1）。

### 第 1 页：封面
- 论文标题、作者、导师、学校、日期
- 视觉：简洁学术风格

### 第 2 页：目录
- 研究背景 → 方法 → 实验 → 总结
- 视觉：编号列表 + 图标

### 第 3–4 页：研究背景与问题
- **第 3 页**：进化多任务优化的背景 + 约束优化的挑战
  - 核心信息：多任务并存、约束耦合、固定参数适应性不足
  - 来源：§1.1 + §1.2
  - 视觉：示意图（多任务 → 共享知识 → 提升效率）
- **第 4 页**：现有方法的不足 + 本文动机
  - 核心信息：候选解迁移易负迁移、RL-EA 忽略部署稳定性、表格型 RL 状态覆盖不足
  - 来源：§1.2 + §1.3.2
  - 视觉：问题-解决方案对比表（三行：问题 → 现有方法局限 → 本文对策）

### 第 5–6 页：相关工作
- **第 5 页**：进化多任务优化 + 约束处理 + 参数控制
  - 核心信息：EMTO 发展脉络、Deb 可行优先、jDE/SaDE/JADE 等自适应方法
  - 来源：§1.2.1
  - 视觉：分类树/时间线
- **第 6 页**：RL 增强进化算法 + 本文定位
  - 核心信息：RL 用于算子选择/参数控制、Hu & Gong 单任务 RL-DE、本文扩展到多任务+部署稳定
  - 来源：§1.2.2 + §1.3.2
  - 视觉：研究定位矩阵（单任务↔多任务 × 训练↔部署），标注本文位置

### 第 7 页：研究改进点与创新点
- 核心信息：三层递进——① 框架集成（RL-DE→多任务、统一 CDE 内核）→ ② 方法改进（扩展状态编码、阶段感知奖励、语义化动作空间）→ ③ 首次提出（平衡任务采样、近邻回退、脆弱阶段约束）
- 来源：§1.3.2
- 视觉：三层金字塔/递进图，每层 1-2 句话 + 对应代码/实验证据
- 说明：答辩时评委关注"你的贡献是什么"，此页独立回答

### 第 8–9 页：RL-CDE 总体框架
- **第 8 页**：双层架构设计思路
  - 核心信息：底层 CDE + 上层 Q-learning，策略级知识迁移（非候选解级）
  - 来源：§3.1.2 + §3.1.3
  - 视觉：双层架构图（CDE 底层 ↔ RL 控制器 ↔ 多任务共享 Q 表）
- **第 9 页**：总体流程（训练 + 验证 + 测试）
  - 核心信息：训练阶段共享更新 Q 表 → 验证选模 → 测试冻结部署
  - 来源：§3.1.3 + §3.5
  - 视觉：三阶段流程图
  - 代码映射：`ExperimentRunner.run()` → `train_rl()` → `evaluate()`

### 第 10 页：CDE 搜索内核
- 核心信息：精英引导变异 + 二项式交叉 + 概率局部搜索 + 一对一替换 + 方向性约束修复 + epsilon 约束松弛 + 严格 best-so-far 档案
- 来源：§3.2
- 视觉：单代进化流程图（变异→交叉→局部搜索→修复→替换），侧栏列出约束处理要点
- 代码映射：`evolve_one_generation()` + `_directional_repair_candidate()` + `update_strict_archive()`
- 说明：CDE 是基线组件，压缩为 1 页；公式细节如有追问可翻备用页

### 第 11–12 页：RL 控制器设计
- **第 11 页**：状态空间 + 动作空间
  - 核心信息：状态 = (p, f, i, v, 任务特征) → 分箱离散化，约 46080 个离散状态；动作 = 6 种语义组合（baseline / explore / balanced / refine / repair / stable_refine）
  - 来源：§3.3.2 + §3.3.3
  - 视觉：状态编码示意图 + 动作空间语义地图（对应论文图 3.2）
  - 代码映射：`StateEncoder.encode()` + `rl_cde.py:111-131`
- **第 12 页**：阶段感知奖励函数
  - 核心信息：四组件奖励（目标改进 + 违约下降 + 可行率提升 + 档案改进）+ 两级阶段权重切换 + 事件型奖励/惩罚 + 延迟信用分配窗口
  - 来源：§3.3.4
  - 视觉：奖励机制图（对应论文图 3.3）+ 阶段切换条件表
  - 代码映射：`_compute_reward()`

### 第 13–14 页：部署稳定机制（本文首次提出）
- **第 13 页**：平衡任务采样 + 未知状态近邻回退
  - 核心信息：difficulty_weighted 采样（EMA 统计量驱动，困难任务获得更高采样权重）；Q 表近邻检索（汉明距离筛选 + 加权 Q 值估计）→ 启发式回退
  - 来源：§3.4.1 + §3.4.2
  - 视觉：采样权重计算流程 + 近邻估计示意图
  - 代码映射：`_task_sampling_weights()` + `estimate_values_from_neighbors()`
- **第 14 页**：低置信保护 + 脆弱阶段动作约束
  - 核心信息：Q 值差距 < 阈值 → 回退启发式；脆弱阶段（刚可行但不稳定）→ 安全动作子集 {baseline, refine, stable_refine}
  - 来源：§3.4.3
  - 视觉：部署期安全动作选择流程图（对应论文图 3.5）
  - 代码映射：`_phase_safe_action_index()` + `_select_action_info()`

### 第 15–16 页：实验设计
- **第 15 页**：测试集与实验协议
  - 核心信息：CEC2006（22 题）+ CEC2020 RWCO（17 题）；共享任务协议 vs 显式 train/val/test 拆分协议；四组实验配置表
  - 来源：§4.1 + 表 5.1
  - 视觉：实验协议示意图（共享/拆分对比）+ 四组实验配置汇总表
- **第 16 页**：评价指标体系
  - 核心信息：四类指标——可行性(FR, 末代可行率)、解质量(评分, RE)、迁移(PIR, STR, NTR, RTS, TE)、统计(Wilcoxon, rank-biserial, bootstrap)
  - 来源：§4.2–§4.6
  - 视觉：指标分类表（类别 | 指标 | 含义 | 方向）

### 第 17–18 页：CEC2006 实验结果
- **第 17 页**：共享任务结果
  - 核心信息：15/22 改进、0 退化、STR=68.18%、平均 PIR=9.15%、9 个显著更优
  - 来源：§5.2.1 + 表 5.3
  - 视觉：改进条形图（`task_improvements.png`）+ 代表性任务（g05, g15）收敛曲线
  - 代码映射：`outputs/CEC2006_Shared_Main_22Tasks_Improve15/`
- **第 18 页**：显式拆分结果
  - 核心信息：4/5 未见任务改进、平均 PIR=49.90%、g05/g15 可行性突破（FR: 0→87.5%）、g22 违约压降
  - 来源：§5.2.2 + 表 5.4
  - 视觉：g15/g22 收敛曲线 + 拆分协议示意图（训练 12 / 验证 5 / 测试 5）
  - 代码映射：`outputs/CEC2006_Split_Supplement_5Tasks_Improve4/`

### 第 19–20 页：CEC2020 RWCO 实验结果
- **第 19 页**：共享任务结果
  - 核心信息：10/17 改进、1 退化(非显著)、STR=58.82%、平均 PIR=14.40%、8 个显著更优
  - 来源：§5.3.1 + 表 5.5
  - 视觉：改进条形图 + rwco01/rwco04 收敛曲线（可行性突破案例）
  - 代码映射：`outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10/`
- **第 20 页**：显式拆分结果
  - 核心信息：4/4 未见任务改进、STR=100%、rwco07 违约压降(80.47→39.72)、rwco19/rwco23 细粒度改进
  - 来源：§5.3.2 + 表 5.6
  - 视觉：rwco19/rwco25 收敛曲线

### 第 21 页：消融实验
- 核心信息：五组消融变体在 CEC2020 RWCO 共享任务上的对比
  - **Fixed Action**：STR=23.53%, NTR=52.94%, 平均 PIR=-17.85% → 动态动作选择是核心
  - **Heuristic-Only**：STR=64.71% 但 RTS(51.97) < Full(52.55)，动作分布极度集中于 repair_first(42%)，缺乏"何时转向精修"的时机判断
  - **No Violation Reward**：STR=52.94%, RTS=-71.74 → 违约信号不可替代
  - **No Feasibility Reward**：STR=52.94%, RTS=27.03 → 可行率信号同样关键
  - **No Policy Guidance**：STR=70.59% 但 RTS(46.05) < Full(52.55) → 策略护栏提升稳健性
- 来源：§5.3.3 + 表 5.7–5.9
- 视觉：消融对比柱状图（STR/NTR/PIR/RTS 四指标并列）+ Heuristic-Only 动作分布饼图
- 代码映射：`outputs/ablation/cec2020-rwco/`

### 第 22 页：综合讨论
- 核心信息：
  - 四组实验均无统计显著更差任务 → 策略安全性验证
  - 两类收益场景：① 可行性突破型（g05, g15, rwco01, rwco04）② 可行域内目标改进型（g02, g07, g18）
  - 边界案例：rwco24 轻微退化(PIR=-0.74%)、g23 无改善 → 收益受任务结构约束
  - 策略级迁移 vs 候选解迁移：不依赖编码同构，对异构约束任务更友好
- 来源：§5.4
- 视觉：四组实验汇总表（改进/退化/STR/PIR/RTS）+ 收益场景分类图

### 第 23 页：总结
- 核心信息：
  - 五项工作：统一实验平台、CDE 基线、RL 参数控制器、部署稳定机制、完整评价体系
  - 核心结论：RL-CDE 在 CEC2006 与 CEC2020 RWCO 上均实现总体正迁移，显式拆分验证了泛化潜力
  - 局限：测试任务规模有限、状态编码对任务结构差异表达不足、无外部强基线对比
- 来源：§6.1
- 视觉：核心贡献总结框 + 关键数字（15/22, 4/5, 10/17, 4/4）

### 第 24 页：展望
- 未来方向：
  1. 更强泛化协议（多组独立拆分、交叉验证式任务划分）
  2. 增强状态表示（任务元特征、函数逼近型 RL 缓解状态稀疏）
  3. 连续动作空间 / 分层控制
  4. 更多外部强基线对比
  5. 实际工程场景应用验证
- 来源：§6.2
- 视觉：编号列表 + 每项 1 句话

### 第 25 页：致谢 / Q&A
- 致谢导师龚文引、实验室、同学
- 备用追问点（不放 PPT，答辩前准备）：
  - 近邻估计算法的具体距离度量（汉明距离 + 精确匹配数 + 邻近奖励）
  - Heuristic-Only 的动作分布差异（repair_first 42% vs Full 的均匀分布）
  - epsilon 约束松弛与严格档案的关系（松弛只用于父子替换，档案始终零容差）
  - 为什么选表格型 Q-learning 而非深度 RL（可解释性 + 状态空间有限 + 工程简洁性）
