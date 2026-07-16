# RL-CDE 毕业答辩 PPT - Design Spec

> 学术毕业答辩演示文稿 — 基于强化学习的多任务约束优化算法研究

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | RL-CDE 毕业答辩 |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 25 |
| **Design Style** | B) General Consulting + academic defense |
| **Target Audience** | 本科毕业答辩委员会（计算机/优化领域教授） |
| **Use Case** | 学士学位论文答辩 |
| **Created Date** | 2026-05-18 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | Left/Right 40px, Top 0px, Bottom 35px |
| **Content Area** | x: 40-1240, y: 70-665 |

---

## III. Visual Theme

### Theme Style

- **Style**: B) General Consulting + academic defense
- **Theme**: Light theme（白色背景 + 深蓝标题栏）
- **Tone**: 专业、严谨、学术、层次分明

### Color Scheme

基于 academic_defense 模板配色：

| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | 页面主背景 |
| **Secondary bg** | `#F5F7FA` | 卡片内部背景、信息块 |
| **Primary** | `#003366` | 标题栏背景、章节页背景、主标题 |
| **Accent** | `#0066CC` | 卡片边框、图标、次要装饰 |
| **Secondary accent** | `#CC0000` | 关键高亮、左装饰条、强调 |
| **Body text** | `#333333` | 主体文字 |
| **Secondary text** | `#666666` | 注释、说明 |
| **Tertiary text** | `#999999` | 页脚、辅助信息 |
| **Border/divider** | `#D0D7E0` | 卡片边框、分隔线 |
| **Success** | `#28A745` | 正向指标（改进、正迁移） |
| **Warning** | `#FFA500` | 警示（退化、注意） |
| **Info** | `#E8F4FC` | 关键信息栏背景、浅蓝灰 |
| **Header bg** | `#003366` | 页面标题栏深蓝背景 |
| **Left bar** | `#CC0000` | 左侧红色装饰条 |

---

## IV. Typography System

### Font Plan

**Typography direction**: 学术中文无衬线（CJK-primary sans）

**Per-role font stacks**:

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Body** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Emphasis** | — | `Arial` | `sans-serif` |
| **Code** | — | `Consolas, "Courier New"` | `monospace` |

**Per-role font stacks** (CSS strings):

- Title: `"Microsoft YaHei", Arial, sans-serif`
- Body: `"Microsoft YaHei", Arial, sans-serif`
- Emphasis: same as Body
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy

**Baseline**: Body font size = 18px（密集学术内容）

| Purpose | Ratio to body | Size | Weight |
| ------- | ------------- | ---- | ------ |
| Cover title | 3.1x | 56px | Bold |
| Chapter title | 3.1x | 56px | Bold |
| Page title | 1.6x | 28px | Bold |
| Card title | 1.2x | 22px | Bold |
| Subtitle | 1.2x | 22px | SemiBold |
| **Body** | **1x** | **18px** | **Regular** |
| Annotation | 0.78x | 14px | Regular |
| Page number | 0.67x | 12px | Regular |

---

## V. Layout Principles

### Page Structure

| Area | Position/Height | Description |
| ---- | --------------- | ----------- |
| **Header** | y=0, h=70px | 深蓝背景 + 红色左装饰条 + 页面标题 |
| **Key Message Bar** | y=70, h=50px | 核心信息摘要区（浅蓝灰背景） |
| **Content Area** | y=135, h=515px | 主内容区 |
| **Footer** | y=665, h=55px | 数据来源、节名、页码 |

### Layout Pattern Library

| Pattern | Suitable Scenarios | Pages |
| ------- | ----------------- | ----- |
| **Single column centered** | 封面、致谢 | P01, P25 |
| **Three-column cards** | 并列要点、特征列表 | P03, P12 |
| **Left-Right Split (5:5)** | 对比展示、图文并排 | P04, P06, P09 |
| **Left-Right Split (4:6)** | 图片+文字混排 | P08, P10, P11 |
| **Top-bottom split** | 流程图+说明 | P07 |
| **Table** | 数据对比、实验结果 | P13, P14, P15, P21 |
| **Card Grid** | 研究内容列表 | P05, P24 |

### Spacing Specification

| Element | Value |
| ------- | ----- |
| Safe margin from canvas edge | 40px |
| Content block gap | 24px |
| Card gap | 20px |
| Card padding | 20px |
| Card border radius | 8px |
| Icon-to-text gap | 12px |

---

## VI. Icon Usage Specification

### Source

- **Built-in icon library**: `tabler-outline`（线条风格，轻量精致）
- **Stroke width**: 2
- **Usage method**: SVG placeholder `<use data-icon="tabler-outline/icon-name" .../>`

### Recommended Icon List

| Purpose | Icon Path | Page |
| ------- | --------- | ---- |
| 研究背景/问题 | `tabler-outline/alert-circle` | P03, P04 |
| 算法/方法 | `tabler-outline/brain` | P06, P08, P09, P10 |
| 实验/测试 | `tabler-outline/chart-bar` | P15, P16, P17, P18, P19, P20 |
| 优化目标 | `tabler-outline/target` | P03, P05 |
| 参数控制 | `tabler-outline/settings` | P08, P09 |
| 创新点 | `tabler-outline/bulb` | P05 |
| 部署安全 | `tabler-outline/shield` | P12 |
| 多任务 | `tabler-outline/users` | P06, P13 |
| 验证/通过 | `tabler-outline/check` | P21, P23 |
| 改进/提升 | `tabler-outline/trending-up` | P15, P18 |
| 代码实现 | `tabler-outline/code` | P08 |
| 理论基础 | `tabler-outline/book-2` | P03, P04 |
| 搜索/探索 | `tabler-outline/search` | P09 |
| 奖励/激励 | `tabler-outline/star` | P10 |
| 锁定/冻结 | `tabler-outline/lock` | P12 |
| 信息 | `tabler-outline/info-circle` | P14 |

---

## VII. Visualization Reference List

> 本 PPT 以论文已有图表（算法流程图、实验结果图）为主，少量页面使用图表模板。

Catalog read: 71 templates

| Page | Template | Path | Summary-quote (verbatim) | Usage |
| ---- | -------- | ---- | ------------------------ | ----- |
| P03 | icon_grid | templates/charts/icon_grid.svg | "Pick for 4-9 parallel features/capabilities/services as icon cards" | 三列挑战卡片 |
| P04 | comparison_table | templates/charts/comparison_table.svg | "Pick for 2-4 plans/products compared across many feature rows (dense matrix)" | 问题-方案对比表 |
| P05 | pyramid_chart | templates/charts/pyramid_chart.svg | "Pick for 3-6 stratified hierarchy layers in flat 2D side-view" | 三层创新递进图 |
| P07 | process_flow | templates/charts/process_flow.svg | "Pick for 3-8 sequential steps connected by simple arrows" | 三阶段流程图 |
| P13 | basic_table | templates/charts/basic_table.svg | "Pick for plain tabular text/number grid, 3-8 columns" | 四组实验配置表 |
| P14 | icon_grid | templates/charts/icon_grid.svg | "Pick for 4-9 parallel features/capabilities/services as icon cards" | 指标分类卡片 |
| P23 | consulting_table | templates/charts/consulting_table.svg | "Pick for high-density tables with embedded micro bar visuals" | 四组实验汇总表 |
| P24 | vertical_list | templates/charts/vertical_list.svg | "Pick for 3-6 numbered key points each with a short description" | 总结与展望列表 |

**Runners-up considered**:

- `numbered_steps` | rejected for P07: 流程图需要连接箭头，numbered_steps 缺少箭头连接
- `grouped_bar_chart` | rejected for P15: 实验结果已有现成图表，不需要重新绑定模板
- `horizontal_bar_chart` | rejected for P23: 需要嵌入微柱状图，consulting_table 更合适

---

## VIII. Image Resource List

> 本 PPT 使用用户已有图片（论文嵌入图片 + chapter3/chapter5 实验图表），无 AI 生成需求。

| Filename | Dimensions | Purpose | Type | Acquire Via | Status |
| -------- | --------- | ------- | ---- | ----------- | ------ |
| image_001.png | ~1200x600 | RL-CDE 总体关键算法流程（图3.1） | Diagram | user | Existing |
| image_002.png | ~800x500 | 动作空间语义地图（图3.2） | Diagram | user | Existing |
| image_003.png | ~1000x400 | 阶段感知奖励机制（图3.3） | Diagram | user | Existing |
| image_004.png | ~1000x500 | RL 与 CDE 代际耦合机制（图3.4） | Diagram | user | Existing |
| image_005.jpeg | ~1000x600 | 部署期安全动作选择流程（图3.5） | Diagram | user | Existing |
| image_006.png | ~800x600 | CDE 单代进化子流程（图3.6） | Diagram | user | Existing |
| image_007.png | ~1200x400 | 四组实验总体结果（图5.1） | Diagram | user | Existing |
| fig5_1_shared_overview.png | ~1200x600 | CEC2006 共享实验总览 | Diagram | user | Existing |
| fig5_1_shared_task_improvements.png | ~1200x400 | CEC2006 任务改进条形图 | Diagram | user | Existing |
| fig5_2_shared_paired_win_loss.png | ~800x400 | CEC2006 配对胜负统计 | Diagram | user | Existing |
| fig5_3_shared_g22_best_so_far.png | ~600x400 | g22 收敛曲线 | Diagram | user | Existing |
| fig5_4_shared_g23_best_so_far.png | ~600x400 | g23 收敛曲线 | Diagram | user | Existing |
| fig5_13_shared_full_convergence_best_so_far.png | ~1200x800 | CEC2006 完整收敛曲线 | Diagram | user | Existing |
| fig5_5_split_compare.png | ~1200x400 | CEC2006 拆分对比 | Diagram | user | Existing |
| fig5_5_split_initial_task_improvements.png | ~1200x400 | CEC2006 拆分改进条形图 | Diagram | user | Existing |
| fig5_6_split_initial_g23_best_so_far.png | ~600x400 | CEC2006 拆分 g23 收敛 | Diagram | user | Existing |
| fig5_7_split_main_task_improvements.png | ~1200x400 | RWCO 任务改进条形图 | Diagram | user | Existing |
| fig5_8_split_main_paired_win_loss.png | ~800x400 | RWCO 配对胜负 | Diagram | user | Existing |
| fig5_9_split_main_g22_best_so_far.png | ~600x400 | RWCO g22 收敛曲线 | Diagram | user | Existing |
| fig5_14_split_main_full_convergence_best_so_far.png | ~1200x800 | RWCO 完整收敛曲线 | Diagram | user | Existing |
| fig5_10_ablation_heuristic_only_task_improvements.png | ~1200x400 | Heuristic-Only 改进分布 | Diagram | user | Existing |
| fig5_11_ablation_no_violation_reward_task_improvements.png | ~1200x400 | No Violation 改进分布 | Diagram | user | Existing |
| fig5_12_ablation_fixed_action_task_improvements.png | ~1200x400 | Fixed Action 改进分布 | Diagram | user | Existing |
| fig3_1_rl_cde_key_algorithm_flow.png | ~1200x600 | 备选：RL-CDE 总体流程 | Diagram | user | Existing |
| fig3_2_rl_cde_generation_coupling.png | ~1000x500 | 备选：代际耦合 | Diagram | user | Existing |
| fig3_3_safe_deployment_action_selection.svg | ~1000x600 | 备选：部署期安全动作选择 | Diagram | user | Existing |
| fig3_4_cde_single_generation_subprocess.png | ~800x600 | 备选：CDE 单代进化 | Diagram | user | Existing |

---

## IX. Content Outline

### Part 1: 开场（P01-P02）

#### P01 - Cover

- **Layout**: 封面页（01_cover.svg）
- **Title**: 基于强化学习的多任务约束优化算法研究
- **Subtitle**: 学士学位论文答辩
- **Info**: 董文卿 | 指导教师：龚文引 教授 | 中国地质大学（武汉）计算机学院 | 2026年5月

#### P02 - Table of Contents

- **Layout**: 目录页（02_toc.svg）
- **Title**: 汇报提纲
- **Content**:
  - 01 研究背景与问题
  - 02 RL-CDE 算法设计
  - 03 实验与结果分析
  - 04 总结与展望

### Part 2: 研究背景与问题（P03-P05）

#### P03 - 研究背景

- **Layout**: 三列卡片（icon_grid）
- **Title**: 研究背景与挑战
- **Key Message**: 进化多任务优化中，固定参数调度策略难以在探索、约束修复与精修阶段间自适应切换
- **Content**:
  - 多任务并存：工程优化问题常涉及多个相关任务，跨任务共享知识可提升总体效率
  - 约束耦合：不同任务可行域差异大，直接共享候选解易引发负迁移
  - 参数敏感：DE/CDE 参数随搜索阶段变化明显，固定参数难以持续保持平衡
- **Visualization**: icon_grid（三列挑战卡片）
- **Images**: 无

#### P04 - 现有方法不足与本文动机

- **Layout**: 对比表格（comparison_table）
- **Title**: 现有方法不足与本文动机
- **Key Message**: 三类局限 → 本文对策
- **Content**:
  - 问题1：候选解迁移易负迁移 → 本文：策略级迁移（共享 Q 表）
  - 问题2：RL-EA 忽略部署稳定性 → 本文：三项部署稳定机制
  - 问题3：表格型 RL 状态覆盖不足 → 本文：近邻回退 + 启发式安全动作
- **Visualization**: comparison_table（问题-方案对比表）

#### P05 - 研究改进点与创新点

- **Layout**: 递进图（pyramid_chart）
- **Title**: 研究改进点与创新点
- **Key Message**: 三层递进 — 框架集成 → 方法改进 → 原创机制
- **Content**:
  - 第一层（框架集成）：将 Hu & Gong 单任务 RL-DE 扩展到多任务场景，整合 Deb 可行优先、epsilon 约束松弛等机制
  - 第二层（方法改进）：扩展状态编码、重新设计阶段感知奖励函数、构造语义化动作空间
  - 第三层（原创机制）：平衡任务采样、未知状态近邻回退、脆弱阶段动作约束（首次提出）
- **Visualization**: pyramid_chart（三层金字塔递进图）

### Part 3: RL-CDE 算法设计（P06-P12）

#### P06 - RL-CDE 总体框架

- **Layout**: 左右分栏（4:6）— 左侧架构图，右侧文字说明
- **Title**: RL-CDE 总体框架
- **Key Message**: 底层 CDE 搜索内核 + 上层 Q-learning 参数控制器 + 多任务共享 Q 表
- **Content**:
  - 底层：固定结构但参数可变的 CDE 求解器
  - 上层：跨任务共享的 Q-learning 参数控制器
  - 迁移载体：参数控制策略（非候选解）
- **Images**: image_001.png（图3.1 RL-CDE 总体关键算法流程）| no-crop

#### P07 - 总体流程

- **Layout**: 流程图（process_flow）
- **Title**: 总体流程：训练 → 验证 → 测试
- **Key Message**: 训练阶段共享更新 Q 表 → 验证选模 → 测试冻结部署
- **Content**:
  - 训练：多任务共享 Q 表，difficulty_weighted 采样
  - 验证：从 checkpoint 中选择稳健 Q 表
  - 测试：冻结控制器，部署期安全机制
- **Visualization**: process_flow（三阶段流程图）

#### P08 - CDE 搜索内核

- **Layout**: 左右分栏（4:6）— 左侧流程图，右侧要点
- **Title**: CDE 搜索内核
- **Key Message**: 精英引导变异 + 二项式交叉 + 概率局部搜索 + 方向性约束修复
- **Content**:
  - 变异：v = x_r1 + F*(x_r2 - x_r3) + 0.15*(x_elite - x_i)
  - 交叉：二项式交叉生成试验个体
  - 修复：有限差分 Jacobian 近似 + 带阻尼最小二乘方向
  - 替换：epsilon-level 可行优先规则
- **Images**: image_006.png（图3.6 CDE 单代进化子流程）| no-crop

#### P09 - 状态空间与动作空间

- **Layout**: 左右分栏（5:5）— 左侧状态编码，右侧动作空间
- **Title**: 状态空间与动作空间设计
- **Key Message**: 状态 = (p, f, i, v) → 分箱离散化；动作 = 6 种语义化参数组合
- **Content**:
  - 状态：搜索进度(p) + 可行率(f) + 改进幅度(i) + 违约信号(v) + 任务特征
  - 离散化：约 46080 个离散状态
  - 动作：baseline / large_step_explore / balanced_search / feasible_region_refine / constraint_repair_first / stable_refine
- **Images**: image_002.png（图3.2 动作空间语义地图）| no-crop

#### P10 - 阶段感知奖励函数

- **Layout**: 左右分栏（4:6）— 左侧机制图，右侧公式与说明
- **Title**: 阶段感知奖励函数
- **Key Message**: 四组件奖励 + 两级阶段权重切换 + 事件型奖惩
- **Content**:
  - 基础奖励：目标改进 + 违约下降 + 可行率提升 + 档案改进
  - 阶段切换：档案不可行时强调约束修复；种群完全不可行时恢复目标改进权重
  - 事件奖励：首次进入可行域(+0.50)、最优违约降至阈值(+0.50)、退回不可行(-0.50)
  - 延迟信用分配：reward_update_interval 窗口化回传
- **Images**: image_003.png（图3.3 阶段感知奖励机制）| no-crop

#### P11 - 代际耦合机制

- **Layout**: 左右分栏（4:6）— 左侧耦合图，右侧要点
- **Title**: RL 与 CDE 的代际耦合
- **Key Message**: RL 每代选一次动作驱动 CDE，奖励滞后一代
- **Content**:
  - 动作作用于"代"而非"个体"
  - 奖励由动作执行完一整代进化后的群体状态变化决定
  - 训练期保留探索性，部署期关闭 Q 更新
- **Images**: image_004.png（图3.4 RL 与 CDE 的代际耦合机制）| no-crop

#### P12 - 部署稳定机制

- **Layout**: 三列卡片 + 底部流程图
- **Title**: 部署稳定机制（本文首次提出）
- **Key Message**: 三项机制使表格型 RL 控制器从"能训练"走向"能部署"
- **Content**:
  - 平衡任务采样：difficulty_weighted，EMA 统计量驱动
  - 未知状态近邻回退：汉明距离筛选 + 加权 Q 值估计 → 启发式回退
  - 脆弱阶段动作约束：安全动作子集 {baseline, refine, stable_refine}
- **Images**: image_005.jpeg（图3.5 部署期安全动作选择流程）| no-crop

### Part 4: 实验与结果分析（P13-P23）

#### P13 - 实验设计

- **Layout**: 表格（basic_table）
- **Title**: 实验设计：测试集与协议
- **Key Message**: CEC2006（22题）+ CEC2020 RWCO（17题）；共享任务 vs 显式拆分
- **Content**:
  - 四组实验配置表（任务数、训练回合、访问状态、验证选模、评估预算）
  - 共享任务协议：训练=验证=测试
  - 显式拆分协议：训练/验证/测试互不重叠
- **Visualization**: basic_table（四组实验配置表）

#### P14 - 评价指标体系

- **Layout**: 卡片网格（icon_grid）
- **Title**: 评价指标体系
- **Key Message**: 四类指标覆盖可行性、解质量、迁移效果、统计显著性
- **Content**:
  - 可行性：FR（可行率）、末代种群可行率、平均最优违约度
  - 解质量：平均最终评分、相对误差、收敛曲线
  - 迁移效果：PIR（性能提升率）、STR（成功迁移率）、NTR（负迁移率）、RTS（稳健迁移分数）
  - 统计显著性：Wilcoxon signed-rank、rank-biserial 效应量、bootstrap 置信区间

#### P15 - CEC2006 共享任务结果

- **Layout**: 左右分栏（5:5）— 左侧 KPI 卡片 + 条形图，右侧关键发现
- **Title**: CEC2006 共享任务结果
- **Key Message**: 15/22 改进、0 退化、STR=68.18%、平均 PIR=9.15%
- **Content**:
  - KPI: STR=68.18%, NTR=0.00%, 平均PIR=9.15%, 显著更优=9
  - g05/g15 可行性突破（FR: 0→100%/87.5%）
  - g02/g07/g18 可行域内目标改进
- **Images**: fig5_1_shared_task_improvements.png | no-crop

#### P16 - CEC2006 代表性任务

- **Layout**: 左右分栏（5:5）— 左侧收敛曲线，右侧数据表
- **Title**: CEC2006 代表性任务收敛分析
- **Key Message**: g05/g15 可行性突破，g22 违约压降，g02/g07 目标改进
- **Content**:
  - g05: PIR=99.48%, FR 0→100%
  - g15: PIR=87.42%, FR 0→87.5%
  - g22: PIR=30.48%, 违约 6.899e6→4.491e6
  - g07: PIR=29.56%, 可行域内改进
- **Images**: fig5_3_shared_g22_best_so_far.png, fig5_4_shared_g23_best_so_far.png | no-crop

#### P17 - CEC2006 显式拆分结果

- **Layout**: 左右分栏（5:5）— 左侧结果表，右侧收敛曲线
- **Title**: CEC2006 显式拆分结果
- **Key Message**: 4/5 未见任务改进、平均 PIR=49.90%、g22 违约压降
- **Content**:
  - 测试任务：g05, g15, g22, g23, g24
  - g05/g15: FR 0→87.5%，可行性突破
  - g22: 违约 6.899e6→9.727e5，PIR=75.03%
  - g23/g24: 无显著改善
- **Images**: fig5_5_split_compare.png | no-crop

#### P18 - CEC2020 RWCO 共享任务结果

- **Layout**: 左右分栏（5:5）— 左侧 KPI 卡片，右侧关键发现
- **Title**: CEC2020 RWCO 共享任务结果
- **Key Message**: 10/17 改进、1 退化(非显著)、STR=58.82%、8 个显著更优
- **Content**:
  - KPI: STR=58.82%, NTR=5.88%, 平均PIR=14.40%, 显著更优=8, 显著更差=0
  - rwco01: FR 0→50%, PIR=49.99%
  - rwco04: FR 37.5%→100%, PIR=100%
  - rwco24: 唯一退化 PIR=-0.74%（非显著）
- **Images**: fig5_7_split_main_task_improvements.png | no-crop

#### P19 - CEC2020 RWCO 代表性任务

- **Layout**: 左右分栏（5:5）— 左侧收敛曲线，右侧数据表
- **Title**: CEC2020 RWCO 代表性任务
- **Key Message**: rwco01/rwco04 可行性突破，rwco03 PIR=760.89%
- **Content**:
  - rwco03: PIR=760.89%, 基线完全不可行→RL 找到可行解
  - rwco04: PIR=100%, FR 37.5%→100%
  - rwco25: PIR=65.98%, FR 62.5%→87.5%
- **Images**: fig5_9_split_main_g22_best_so_far.png | no-crop

#### P20 - CEC2020 RWCO 显式拆分结果

- **Layout**: 左右分栏（5:5）— 左侧结果表，右侧收敛曲线
- **Title**: CEC2020 RWCO 显式拆分结果
- **Key Message**: 4/4 未见任务改进、STR=100%、rwco07 违约压降
- **Content**:
  - 测试任务：rwco07, rwco19, rwco23, rwco25
  - rwco07: 违约 80.47→39.72（不可行阶段压降）
  - rwco19/rwco23: 细粒度目标改进（显著）
  - rwco25: PIR=21.01%（显著）
- **Images**: fig5_14_split_main_full_convergence_best_so_far.png | no-crop

#### P21 - 消融实验 — 总体对比

- **Layout**: 表格（consulting_table）
- **Title**: 消融实验 — 总体对比
- **Key Message**: 动态动作选择是核心，违约/可行奖励缺一不可
- **Content**:
  - Fixed Action: STR=23.53%, NTR=52.94%, PIR=-17.85% → 退化严重
  - Heuristic-Only: STR=64.71% 但动作集中于 repair_first(42%)
  - No Violation Reward: RTS=-71.74 → 违约信号不可替代
  - No Feasibility Reward: RTS=27.03 → 可行率信号同样关键
  - No Policy Guidance: STR=70.59% 但 RTS < Full
- **Visualization**: consulting_table（消融对比表）

#### P22 - 消融实验 — 关键发现

- **Layout**: 左右分栏（5:5）— 左侧动作分布对比，右侧关键发现
- **Title**: 消融实验 — 关键发现
- **Key Message**: Heuristic-Only 缺乏"何时转向精修"的时机判断
- **Content**:
  - Heuristic-Only 动作分布：repair_first 42%，从未使用 feasible_region_refine 和 balanced_search
  - 完整 RL-CDE 在 rwco03 实现 760.89% PIR（质变），Heuristic-Only 仅 99.97%
  - 违约奖励缺失导致 rwco25 PIR=-306.79%（搜索方向跑偏）
- **Images**: fig5_10_ablation_heuristic_only_task_improvements.png, fig5_12_ablation_fixed_action_task_improvements.png | no-crop

#### P23 - 综合讨论

- **Layout**: 表格（consulting_table）+ 底部总结
- **Title**: 综合讨论
- **Key Message**: 四组实验均无统计显著更差任务 → 策略安全性验证
- **Content**:
  - 四组实验汇总表（改进/退化/STR/PIR/RTS）
  - 两类收益场景：① 可行性突破型（g05, g15, rwco01, rwco04）② 可行域内目标改进型（g02, g07, g18）
  - 边界案例：rwco24 轻微退化、g23 无改善 → 收益受任务结构约束
  - 策略级迁移 vs 候选解迁移：不依赖编码同构，对异构约束任务更友好
- **Visualization**: consulting_table（四组实验汇总表）

### Part 5: 总结与展望（P24-P25）

#### P24 - 总结与展望

- **Layout**: 左右分栏（5:5）— 左侧总结，右侧展望
- **Title**: 总结与展望
- **Key Message**: 五项工作 + 核心结论 + 五个未来方向
- **Content**:
  - 总结：统一实验平台、CDE 基线、RL 控制器、部署稳定机制、评价体系
  - 结论：RL-CDE 在 CEC2006 与 CEC2020 RWCO 上均实现总体正迁移
  - 局限：测试任务规模有限、状态编码对任务结构差异表达不足
  - 展望：更强泛化协议、增强状态表示、连续动作空间、外部强基线、工程应用
- **Visualization**: vertical_list（总结要点列表）

#### P25 - 致谢

- **Layout**: 结尾页（04_ending.svg）
- **Title**: 致谢
- **Content**: 感谢导师龚文引教授的悉心指导，感谢实验室同学们的帮助与支持

---

## X. Speaker Notes Requirements

- **File naming**: 匹配 SVG 名称（`01_cover.md` → `notes/01_cover.md`）
- **Content style**: formal（正式学术答辩风格）
- **Presentation purpose**: inform（向答辩委员会汇报研究成果）
- **Total duration**: 约 15-20 分钟
- **Notes structure**: 每页包含关键要点、时间提示、过渡语

---

## XI. Technical Constraints Reminder

### SVG Generation Must Follow:

1. viewBox: `0 0 1280 720`
2. Background uses `<rect>` elements
3. Text wrapping uses `<tspan>` (`<foreignObject>` FORBIDDEN)
4. Transparency uses `fill-opacity` / `stroke-opacity`; `rgba()` FORBIDDEN
5. FORBIDDEN: `mask`, `<style>`, `class`, `foreignObject`
6. FORBIDDEN: `textPath`, `animate*`, `script`
7. Text characters: write typography & symbols as raw Unicode; HTML named entities FORBIDDEN
8. `clipPath` conditionally allowed **only on `<image>` elements**

### PPT Compatibility Rules:

- `<g opacity="...">` FORBIDDEN (group opacity); set on each child element individually
- Image transparency uses overlay mask layer
- Inline styles only; external CSS and `@font-face` FORBIDDEN
