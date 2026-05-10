# RL-MFEA：强化学习优化 MFEA（CEC2006 + CEC2020 RWCO 子集）

本项目面向**单目标多任务约束连续优化**，提供完整研究流程：

- 基线：`MFEA`（固定参数）
- 增强：`RL-MFEA`（Q-learning 动态调参）
- 基准：`CEC2006` 全 24 题（`g01 ~ g24`），以及从 MTO-Platform 迁入的 `CEC2020 RWCO` 低维约束子集（`rwco01`、`rwco03`、`rwco04`、`rwco05`、`rwco15`、`rwco16`、`rwco17`、`rwco19`、`rwco20`）
- 评估：多任务多种子统计、显著性检验、中文图文报告、中文终端结论

## 1. 安装

```bash
pip install -r requirements.txt
```

## 2. 先做公式一致性校验（强烈建议）

```bash
python scripts/validate_cec2006.py
```

该脚本会基于公开已知最优解，逐题检查：

- 维度是否一致
- 目标函数值是否接近参考值
- 约束违约是否在容差内

## 3. 快速实验（小规模）

```bash
python scripts/run_experiment.py --config configs/cec2006_shared_quickstart.yaml
```

## 4. 全量实验（全24题）

```bash
python scripts/run_experiment.py --config configs/cec2006_shared_main.yaml
```

只评估（跳过训练）：

```bash
python scripts/run_experiment.py --config configs/cec2006_shared_main.yaml --skip-training
```

## 4.1 CEC2020 RWCO 子集实验

```bash
python scripts/run_experiment.py --config configs/cec2020_rwco_split_quickstart.yaml
```

该配置使用从 `MTO-Platform-1.9/MTO/Problems/Single-task/CEC20-RWCO` 迁入的单目标约束任务。筛选原则是低/中维、无外部数据文件依赖、以连续变量为主，并覆盖工程设计、化工过程和等式约束场景。

## 5. 输出内容

默认输出到 `outputs/`：

- `raw_results.csv`：原始逐任务逐种子结果
- `summary.json`：统计汇总（包含 `rl_effect` 中文结论信息）
- `report.md`：中文图文报告
- `figures/*.png`：中文图表（收敛曲线/改进率/胜负统计）
- `q_table.json`：RL 学习后的 Q 表

终端会直接输出简洁中文结论：

- 改进任务数
- 显著更优任务数
- 平均相对改进率
- RL 作用结论

## 6. 项目结构

```text
configs/
  cec2020_rwco_shared_main.yaml
  cec2020_rwco_split_main.yaml
  cec2020_rwco_split_quickstart.yaml
  cec2006_shared_main.yaml
  cec2006_shared_quickstart.yaml
  cec2006_split_fixed_action_repair.yaml
scripts/
  run_experiment.py
  train_rl.py
  validate_cec2006.py
src/
  algorithms/
  benchmarks/
    cec2006.py
    cec2020_rwco.py
    registry.py
  core/
  experiments/
  rl/
  utils/
tests/
  test_cec2006_consistency.py
  test_cec2020_rwco.py
```

## 7. 配置说明

重点参数在 `configs/*.yaml`：

- `experiment.task_names`：任务列表
- `experiment.seeds`：重复实验种子
- `optimizer.*`：MFEA 通用参数
- `rl.action_space`：RL 可选动作（即不同进化参数组合）
- `rl.q_learning`：Q-learning 超参数
- `rl.reward_weights`：奖励权重（改进/可行率/违约下降）

## 8. 备注

- 代码中的关键模块均附有中文注释，便于二次开发。
- 若你要接入其它约束优化测试集，可复用 `CECSpec + CEC2006Problem` 或 `RWCOSpec + CEC2020RWCOProblem` 的模块化结构。
- 配置中的任务名现在由 `src/benchmarks/registry.py` 统一解析，可以混用 `g01` 与 `rwco17` 等不同测试集任务。

## 9. 实时进化日志（终端）

`configs/*.yaml` 中 `logging` 段用于控制终端输出密度：

- `enabled`：是否开启日志
- `generation_interval`：每隔多少代输出一次
- `show_training_progress`：训练阶段是否输出
- `show_evaluation_progress`：评估阶段是否输出

日志会实时显示：任务、种子、当前代、最优评分、违约、可行率、动作标签，以及任务完成后的改进率。
