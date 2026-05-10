# RL-MFEA 消融实验设计

> 创建日期：2026-05-10 | 状态：待用户审阅

---

## 1. 实验目标

量化 RL-MFEA 框架中各组件的独立贡献，回答以下问题：

| 消融模式 | 研究问题 |
|----------|---------|
| `baseline-mfea` | 纯 MFEA 基线性能，RL 带来多大提升？ |
| `rl-mfea-full` | 完整方法（已有，作为对照组） |
| `rl-mfea-heuristic-only` | Q-learning 是否必要？对比固定启发式规则与学习策略 |
| `rl-mfea-no-violation-reward` | 约束违反奖励信号的贡献 |
| `rl-mfea-no-feasibility-reward` | 可行性奖励信号的贡献 |
| `rl-mfea-no-policy-guidance` | 策略安全护栏（fallback / neighbor / phase-safe）的贡献 |
| `rl-mfea-fixed-action` | 自适应动作切换的价值，固定 stable_refine 作为单一动作 |

---

## 2. 命名规范

### 2.1 模式命名（kebab-case，用于目录和报告）

| 代码模式 | 目录名 | 含义 |
|----------|--------|------|
| `baseline_mfea` | `baseline-mfea` | 纯 MFEA，无 RL 控制 |
| `rl_mfea_full` | `rl-mfea-full` | 完整 RL-MFEA |
| `rl_mfea_heuristic_only` | `rl-mfea-heuristic-only` | 仅启发式，不学习 |
| `rl_mfea_no_violation_reward` | `rl-mfea-no-violation-reward` | 去除违约奖励 |
| `rl_mfea_no_feasibility_reward` | `rl-mfea-no-feasibility-reward` | 去除可行性奖励 |
| `rl_mfea_no_policy_guidance` | `rl-mfea-no-policy-guidance` | 去除策略引导 |
| `rl_mfea_fixed_action` | `rl-mfea-fixed-action-stable-refine` | 固定为 stable_refine |

### 2.2 输出目录结构

Runner 会自动在 `output_dir` 名下创建带时间戳的子目录（如 `<timestamp>_<sanitized_name>/`）。
消融实验统一使用 `outputs/ablation/<dataset>/` 作为 `output_dir` 前缀，最终目录形如：

```
outputs/ablation/
├── cec2006/
│   ├── 20260510_120000_baseline_mfea/
│   ├── 20260424_212443_default/          ← 复制已有 rl-mfea-full
│   ├── 20260510_140000_rl_mfea_heuristic_only/
│   ├── 20260510_163000_rl_mfea_no_violation_reward/
│   ├── 20260510_190000_rl_mfea_no_feasibility_reward/
│   ├── 20260510_213000_rl_mfea_no_policy_guidance/
│   └── 20260511_000000_rl_mfea_fixed_action_stable_refine/
├── cec2020-rwco/
│   ├── 20260511_023000_baseline_mfea/
│   ├── 20260425_120000_default/          ← 复制已有 rl-mfea-full
│   ├── ... (同上 5 个模式)
│   └── 20260512_053000_rl_mfea_fixed_action_stable_refine/
└── reports/
    ├── cec2006-ablation-report.md
    ├── cec2006-ablation-report-zh.md
    ├── cec2020-rwco-ablation-report.md
    └── cec2020-rwco-ablation-report-zh.md
```

已有结果的复制：从 `outputs/CEC2006_Shared_Main_22Tasks_Improve15/` 和 `outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10/` 复制到对应位置。复制内容为整个目录（含 summary.json、policy_diagnostics.json、q_table.json、raw_results.csv 等）。

### 2.3 配置模板文件

```
configs/ablation/
├── cec2006-baseline-mfea.yaml
├── cec2006-rl-mfea-heuristic-only.yaml
├── cec2006-rl-mfea-no-violation-reward.yaml
├── cec2006-rl-mfea-no-feasibility-reward.yaml
├── cec2006-rl-mfea-no-policy-guidance.yaml
├── cec2006-rl-mfea-fixed-action-stable-refine.yaml
├── cec2020-rwco-baseline-mfea.yaml
├── cec2020-rwco-rl-mfea-heuristic-only.yaml
├── cec2020-rwco-rl-mfea-no-violation-reward.yaml
├── cec2020-rwco-rl-mfea-no-feasibility-reward.yaml
├── cec2020-rwco-rl-mfea-no-policy-guidance.yaml
└── cec2020-rwco-rl-mfea-fixed-action-stable-refine.yaml
```

---

## 3. 技术方案

### 3.1 配置生成

每个消融配置继承自对应的主配置，仅增加 `rl.ablation` 块：

```yaml
# cec2006-rl-mfea-no-policy-guidance.yaml 示例
# 继承: configs/cec2006_shared_main.yaml 全部内容
rl:
  ablation:
    mode: rl_mfea_no_policy_guidance
```

但 runner 已经能从配置文件读取 `rl.ablation.mode`，因此最简单的方式是：**复制原 config，仅追加 ablation 块**。

### 3.2 特殊处理

- **baseline-mfea**：无需 RL 训练。运行命令加 `--skip-training`。评估阶段 RL-MFEA 始终执行 baseline action。
- **rl-mfea-full**：已有结果，直接复制 `CEC2006_Shared_Main_22Tasks_Improve15` 和 `CEC2020_RWCO_Shared_Main_17Tasks_Improve10` 到对应位置。
- **rl-mfea-fixed-action-stable-refine**：需指定 `fixed_action_label: stable_refine`。

### 3.3 批量执行脚本

`scripts/run_ablation.py`：按序执行全部 12 组实验，每完成一组立即输出日志和耗时。支持断点续跑（检测已有输出目录跳过已完成实验）。

### 3.4 消融对比分析

生成两份报告（每数据集一份），包含：

1. **综合对比表**：各模式的 STR / PIR / RTS / 显著更优任务数
2. **奖励分解对比**：各模式 improvement / feasibility / violation / archive 四分量均值，定位哪个奖励信号的移除影响最大
3. **Action 分布 heatmap**：模式 × action × 阶段 的三维对比
4. **阶段行为对比**：early / middle / late 每阶段的主导 action 变化
5. **护栏贡献量化**：对比 full vs no-policy-guidance 的 fallback_rate / heuristic_rate / phase_safe_rate
6. **跨任务稳定性**：各模式在 22（或 17）个任务上的 PIR 分布箱线图

---

## 4. 执行流程

```
1. 创建 configs/ablation/ 目录和 12 个配置文件
2. 复制已有 rl-mfea-full 结果到 outputs/ablation/
3. 依次执行 10 组新实验（2 个 baseline 使用 --skip-training）
4. 验证所有实验完成（检查 summary.json 存在且合法）
5. 运行消融报告生成脚本
6. 输出最终对比报告
```

### 4.1 运行命令

```bash
python scripts/run_ablation.py --dataset cec2006
python scripts/run_ablation.py --dataset cec2020-rwco
```

### 4.2 时间估算

| 模式 | CEC2006 (22 tasks) | CEC2020 RWCO (17 tasks) |
|------|--------------------|------------------------|
| baseline-mfea | ~0.6h | ~0.7h |
| rl-mfea-full | 已有 | 已有 |
| 其余 5 个 RL 模式 | 5 × 2.5h = 12.5h | 5 × 2.8h = 14.0h |
| **合计** | **~13h** | **~15h** |

总计约 **28 小时**串行执行。

---

## 5. 验收标准

- [ ] 12 个配置文件全部生成且语法合法
- [ ] 10 组新实验成功完成，每组含 summary.json、policy_diagnostics.json、q_table.json
- [ ] 两份消融对比报告（中英文）生成，含完整的 6 类对比图表
- [ ] `baseline-mfea` 与 `rl-mfea-full` 的对比结果与已有实验报告一致（验证数据一致性）
- [ ] `rl-mfea-full` 在所有指标上不低于其他消融模式（验证消融的预期方向）

---

## 6. 风险与应对

| 风险 | 应对 |
|------|------|
| 训练时间过长，单次实验超 3h | `rl-mfea-heuristic-only` 可能最快（无 Q 更新开销），先跑它验证时间估计 |
| 磁盘空间不足 | 每实验约 5-50MB，总预计 < 1GB，但需提前确认 |
| 固定种子但 NLP 随机性导致结果不可复现 | 所有配置保留原 `base_seed` 和 `seeds`，完全可复现 |
| baseline-mfea 模式下 runner 仍要求训练 | 测试确认 `--skip-training` 在 baseline_mfea 下的行为，必要时修复 runner |
