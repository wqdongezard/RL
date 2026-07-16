# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

RL-CDE：基于强化学习的多任务约束连续优化算法。对比固定参数的 CDE 基线与使用表格型 Q-learning 动态选择进化参数（F、CR、局部搜索、约束修复）的 RL-CDE 变体。

测试集：CEC2006 全部 24 题（g01–g24）以及 CEC2020 RWCO 低维约束子集（rwco01、rwco03、rwco04、rwco05、rwco15–rwco17、rwco19、rwco20）。

## Python 环境

强制使用 `E:\DevelperKits\miniconda3\envs\rlmato\python.exe`，不可用 `python`、`python3` 或其他路径替代。Windows 下每次调用 Python 都需设置 UTF-8 编码：

```bash
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe <script>
```

## 常用命令

```bash
# 安装依赖
pip install -r requirements.txt

# 公式一致性校验（对照已知最优解逐题检查）
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/validate_cec2006.py

# 快速实验（小规模，用于开发调试）
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/run_experiment.py --config configs/cec2006_shared_quickstart.yaml

# 全量 CEC2006 实验（24 题）
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/run_experiment.py --config configs/cec2006_shared_main.yaml

# CEC2020 RWCO 子集实验
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/run_experiment.py --config configs/cec2020_rwco_split_quickstart.yaml

# 跳过训练，仅用已有 Q 表评估
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/run_experiment.py --config configs/cec2006_shared_main.yaml --skip-training

# 仅训练 RL 控制器（不执行完整评估）
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/train_rl.py --config configs/cec2006_split_fixed_action_repair.yaml

# 复用已有 Q 表评估（策略迁移到新任务集）
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/reuse_qtable_evaluate.py --source-output-dir outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10 --q-table best

# 运行消融实验
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/run_ablation.py

# 生成消融报告
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe scripts/generate_ablation_reports.py

# 运行测试
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe -m pytest tests/ -v

# 运行单个测试文件
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe -m pytest tests/test_cec2006_consistency.py -v

# 运行单个测试函数
PYTHONIOENCODING=utf-8 E:/DevelperKits/miniconda3/envs/rlmato/python.exe -m pytest tests/test_cec2006_consistency.py::test_function_name -v
```

## 架构

### 核心流程

`scripts/run_experiment.py` → `ExperimentRunner` → 训练 RL 智能体 → 评估两种算法 → 生成统计、图表和报告。

### 模块结构

- **`src/core/`** — `Evaluation`、`GenerationSnapshot`、`OptimizationResult` 数据类；`ConstrainedProblem` 抽象基类，定义问题接口（`evaluate`、`sample_uniform`、`clip`、不等式/等式约束）。
- **`src/benchmarks/`** — `CEC2006Problem` 和 `CEC2020RWCOProblem` 实现。`registry.py` 是统一入口：`build_problem(name)` 解析两个测试集的任务名。
- **`src/algorithms/`** — `CDEOptimizer`（固定参数基线）和 `RLCDEOptimizer`（Q-learning 控制）。两者均实现 `Optimizer` 抽象基类。`cde.py` 中的 `evolve_one_generation()` 是两者共享的单代进化逻辑。
- **`src/rl/`** — `TabularQAgent`（表格型 Q-learning，epsilon-greedy 策略，对未见状态使用邻居 Q 值估计）和 `StateEncoder`（将连续 RL 状态离散化为管道分隔的字符串键，如 `p3|f2|i1|v0`）。
- **`src/experiments/`** — `ExperimentRunner` 编排训练/评估循环，`metrics.py` 计算显著性检验（Wilcoxon、bootstrap），`report.py` 生成中英双语 Markdown 报告和 matplotlib 图表。
- **`src/utils/`** — 配置加载（YAML/JSON）和 CSV/JSON 读写工具。

### 关键设计模式

- **任务划分**：配置可使用共享任务（`task_names`）或显式的训练/验证/测试划分（`train_task_names`、`test_task_names`）。验证集划分支持训练过程中的模型选择。
- **消融模式**：`rl_cde_full`、`baseline_cde`、`rl_cde_fixed_action`、`rl_cde_heuristic_only`、`rl_cde_no_violation_reward`、`rl_cde_no_feasibility_reward`、`rl_cde_no_policy_guidance`。通过配置中的 `rl.ablation.mode` 设置。
- **策略引导**：多种部署安全机制——阶段安全动作掩码、未见状态的启发式回退、负迁移保护、基于邻居的 Q 值估计。
- **约束处理**：epsilon 级约束松弛（按计划衰减）、严格可行优先档案、基于有限差分 Jacobian 近似的方向性修复。
- **输出结构**：每次运行在 `outputs/` 下创建带时间戳的目录，包含 `raw_results.csv`、`summary.json`、`report.md`/`report_zh.md`/`report_en_md`、`figures/*.png`、`q_table.json`、`resolved_config.json`。

### 配置系统

`configs/` 下的 YAML 文件控制所有实验参数。主要节：
- `experiment.*` — 任务列表、随机种子、输出目录
- `optimizer.*` — CDE 超参数（种群大小、代数、精英比例、约束松弛）
- `rl.*` — 动作空间、Q-learning 超参数、状态编码器分箱数、奖励权重、策略引导、消融模式
- `logging.*` — 终端输出密度
- `statistics.*` — bootstrap 重采样设置

`configs/ablation/` 包含预配置的消融实验变体。

### 语言

代码注释、终端输出、报告和文档均使用中文。代码库全程使用中文 docstring 和日志信息。
