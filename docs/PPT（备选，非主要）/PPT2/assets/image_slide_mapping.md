# 图片-页面映射表

> 每张图片在 PPT 中的使用位置，供 Executor 生成时参考。

## 论文嵌入图片 → PPT 页面

| 源文件 | 目标页 | 用途 |
|--------|--------|------|
| image_001.png | P6 | RL-CDE 总体关键算法流程 |
| image_002.png | P9 | 动作空间语义地图 |
| image_003.png | P10 | 阶段感知奖励机制 |
| image_004.png | P11 | RL 与 CDE 代际耦合机制 |
| image_005.jpeg | P12 | 部署期安全动作选择流程 |
| image_006.png | P8 | CDE 单代进化子流程 |
| image_007.png | P15/P18 | 四组实验总体结果概览 |

## chapter3 算法流程图 → PPT 页面

| 源文件 | 目标页 | 用途 |
|--------|--------|------|
| fig3_1_rl_cde_key_algorithm_flow.png | P6 | 备选：RL-CDE 总体流程（与 image_001 同内容不同风格） |
| fig3_2_rl_cde_generation_coupling.png | P11 | 备选：代际耦合 |
| fig3_3_safe_deployment_action_selection.jpg | P12 | 备选：部署期安全动作选择 |
| fig3_4_cde_single_generation_subprocess.png | P8 | 备选：CDE 单代进化 |

## chapter5 实验结果图 → PPT 页面

### CEC2006 共享任务（P15-P16）

| 源文件 | 用途 |
|--------|------|
| fig5_1_shared_overview.png | P15：CEC2006 共享实验总览 |
| fig5_1_shared_task_improvements.png | P15：任务改进条形图 |
| fig5_2_shared_cases.png | P16：代表性任务案例 |
| fig5_2_shared_paired_win_loss.png | P15：配对胜负统计 |
| fig5_3_shared_g22_best_so_far.png | P16：g22 收敛曲线 |
| fig5_4_shared_g23_best_so_far.png | P16：g23 收敛曲线 |
| fig5_13_shared_full_convergence_best_so_far.png | P16：完整收敛曲线 |

### CEC2006 拆分任务（P17）

| 源文件 | 用途 |
|--------|------|
| fig5_5_split_compare.png | P17：拆分对比 |
| fig5_5_split_initial_task_improvements.png | P17：拆分改进条形图 |
| fig5_6_split_initial_g23_best_so_far.png | P17：g23 收敛 |

### CEC2020 RWCO 共享任务（P18-P19）

| 源文件 | 用途 |
|--------|------|
| fig5_7_split_main_task_improvements.png | P18：RWCO 改进条形图 |
| fig5_8_split_main_paired_win_loss.png | P18：配对胜负 |
| fig5_9_split_main_g22_best_so_far.png | P19：g22 收敛 |
| fig5_14_split_main_full_convergence_best_so_far.png | P19：完整收敛 |

### CEC2020 RWCO 拆分任务（P20）

| 源文件 | 用途 |
|--------|------|
| fig5_10_ablation_heuristic_only_task_improvements.png | P20：拆分改进 |

### 消融实验（P21-P22）

| 源文件 | 用途 |
|--------|------|
| fig5_11_ablation_no_violation_reward_task_improvements.png | P22：No Violation 改进分布 |
| fig5_12_ablation_fixed_action_task_improvements.png | P22：Fixed Action 改进分布 |

## 需要 AI 生成的装饰性图片

| 目标页 | 内容 | 生成方式 |
|--------|------|----------|
| P3 | 三列挑战卡片 | SVG 手绘 |
| P4 | 问题-方案对比表 | SVG 表格 |
| P5 | 三层递进图 | SVG pyramid_chart |
| P7 | 三阶段流程图 | SVG process_flow |
| P13 | 实验协议示意图 | SVG 手绘 |
| P14 | 指标分类表 | SVG basic_table |
| P23 | 四组汇总表 | SVG consulting_table |
