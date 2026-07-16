# cug_defense_ppt - Design Spec

> Human-readable design narrative for the graduation defense PPT of "基于强化学习的多任务约束优化算法研究".

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | cug_defense_ppt |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 26 |
| **Design Style** | B) General Consulting + academic defense |
| **Target Audience** | 学术答辩评审委员会（本科毕业论文答辩） |
| **Use Case** | 毕业论文答辩演示 |
| **Created Date** | 2026-05-24 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | left/right 64px, top 40px, bottom 40px |
| **Content Area** | 1152×640 |

---

## III. Visual Theme

### Theme Style

- **Style**: B) General Consulting + academic defense
- **Theme**: Light theme
- **Tone**: 专业、严谨、层次清晰、数据驱动

### Color Scheme

> Colors extracted from template manifest.json (fact-based).

| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | 页面背景 |
| **Primary** | `#6096E6` | 标题装饰、关键区域、图标 |
| **Accent** | `#58B6E5` | 渐变辅助、次要强调 |
| **Secondary accent** | `#56CA95` | 正向结果（改进、成功） |
| **Body text** | `#262626` | 正文主色 |
| **Secondary text** | `#595959` | 注释、说明文字 |
| **Tertiary text** | `#8C8C8C` | 页脚、页码 |
| **Border/divider** | `#E8E8E8` | 分隔线、卡片边框 |
| **Success** | `#56CA95` | 正向指标（绿色） |
| **Warning** | `#F18870` | 退化/负面指标（红色） |
| **Header bar** | `#006DB8` | 顶部装饰条 |
| **Gold accent** | `#B39B77` | 模板装饰元素 |

### Gradient Scheme

```xml
<!-- Header bar gradient -->
<linearGradient id="headerGrad" x1="0%" y1="0%" x2="100%" y2="0%">
  <stop offset="0%" stop-color="#006DB8"/>
  <stop offset="100%" stop-color="#6096E6"/>
</linearGradient>
```

---

## IV. Typography System

### Font Plan

**Typography direction**: CJK-primary concord (微软雅黑 + Arial)

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | "Microsoft YaHei" | Arial | sans-serif |
| **Body** | "Microsoft YaHei" | Arial | sans-serif |
| **Emphasis** | "Microsoft YaHei" (Bold) | Arial (Bold) | sans-serif |
| **Code** | — | Consolas | monospace |

**Per-role font stacks**:

- Title: `"Microsoft YaHei", Arial, sans-serif`
- Body: `"Microsoft YaHei", Arial, sans-serif`
- Emphasis: same as Body
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy

**Baseline**: Body font size = 20px

| Purpose | Size | Weight |
| ------- | ---- | ------ |
| Cover title (hero headline) | 52px | Bold |
| Chapter / section opener | 44px | Bold |
| Page title | 32px | Bold |
| Hero number (KPI cards) | 36px | Bold |
| Subtitle | 24px | SemiBold |
| **Body content** | **20px** | **Regular** |
| Annotation / caption | 14px | Regular |
| Page number / footnote | 12px | Regular |

---

## V. Layout Principles

### Page Structure

- **Header area**: 顶部蓝色渐变条（full-width, ~80px）+ 右上 logo 区域 + 标题区（y: 40-120）
- **Content area**: y: 130-660, 主要内容区域
- **Footer area**: y: 660-720, 日期 + 页码

### Layout Pattern Library

| Pattern | Pages |
| ------- | ----- |
| **Full-bleed + floating text** | P01 (cover), P03/P07/P10/P16/P19/P23 (chapter pages) |
| **Single column centered** | P02 (TOC), P26 (ending) |
| **Three-column cards** | P04, P05, P06, P08, P12, P13, P15 |
| **Asymmetric split (3:7)** | P11 (framework + image), P14 (reward + image) |
| **Top-bottom split** | P20, P21 (metrics top + convergence bottom) |
| **Matrix grid (2×2)** | P22 (ablation comparison) |
| **Vertical list** | P17, P18, P24, P25 |

### Spacing Specification

**Universal**:

| Element | Value |
| ------- | ----- |
| Safe margin from canvas edge | 64px |
| Content block gap | 24px |
| Icon-text gap | 10px |

---

## VI. Icon Usage Specification

### Source

- **Built-in icon library**: `tabler-outline`
- **Stroke width**: 2

### Recommended Icon List

| Purpose | Icon Path | Page |
| ------- | --------- | ---- |
| 优化问题 | `tabler-outline/target` | P04, P06 |
| 算法/进化 | `tabler-outline/bolt` | P08, P11 |
| 约束/可行 | `tabler-outline/shield` | P05, P15 |
| 多任务/协作 | `tabler-outline/users` | P04, P06 |
| 数据/图表 | `tabler-outline/chart-bar` | P17, P20, P21 |
| 创新/想法 | `tabler-outline/bulb` | P06, P24 |
| 检查/验证 | `tabler-outline/check` | P20, P21, P22 |
| 设置/参数 | `tabler-outline/settings` | P09, P12, P13 |
| 奖励/星星 | `tabler-outline/star` | P14 |
| 趋势/上升 | `tabler-outline/trending-up` | P20, P21 |
| 目录/列表 | `tabler-outline/list` | P02 |
| 总结/文件 | `tabler-outline/file-text` | P24 |
| 展望/望远镜 | `tabler-outline/eye` | P25 |

---

## VII. Visualization Reference List

> 本 deck 数据可视化页面较少，实验结果页使用 KPI 卡片 + 收敛曲线图片，消融实验使用对比表格。

Catalog read: 71 templates

| Page | Template | Path | Summary-quote (verbatim) | Usage |
| ---- | -------- | ---- | ------------------------ | ----- |
| P02 | agenda_list | `templates/charts/agenda_list.svg` | "Pick for table of contents, meeting agendas, or presentation roadmap — numbered items + brief description + duration / owner per row." | 论文答辩目录导航 |
| P22 | comparison_table | `templates/charts/comparison_table.svg` | "Pick for 2-4 plans/products compared across many feature rows (dense matrix)." | 消融实验六变体对比表 |

Runners-up considered:
- `vertical_list` | rejected for P02: TOC 需要编号+描述的导航结构，不是纯要点列表
- `grouped_bar_chart` | rejected for P22: 消融实验有多维度指标（STR/NTR/PIR/RTS），表格比柱状图更精确
- `kpi_cards` | rejected for P20/P21: 实验结果页使用用户提供的收敛曲线图片更有说服力

---

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Layout pattern | Acquire Via | Status | Reference | text_policy | page_role |
| -------- | --------- | ----- | ------- | ---- | -------------- | ----------- | ------ | --------- | ----------- | --------- |
| image01.png | — | — | RL-CDE 总体框架流程图 | Diagram | #2 left-third container | user | Existing | 论文图：RL-CDE总体关键算法流程 | | |
| image02.png | — | — | 动作空间语义地图 | Diagram | #2 left-third container | user | Existing | 论文图：动作空间语义地图 | | |
| image03.png | — | — | 部署安全动作选择流程 | Diagram | #2 left-third container | user | Existing | 论文图：部署期安全动作选择流程 | | |
| image04.jpeg | — | — | 阶段感知奖励机制 | Diagram | #2 left-third container | user | Existing | 论文图：阶段感知奖励机制 | | |
| image13.png | — | — | 消融实验总体对比概览 | Diagram | #5 top-bottom split | user | Existing | 论文图：消融实验总体对比概览 | | |

> 收敛曲线图从实验 outputs 目录选取，将在 Executor 阶段按需嵌入。

---

## IX. Content Outline

### Part 1: 封面与导航

#### Slide 01 - Cover

- **Layout**: Full-bleed background + floating text
- **Title**: 基于强化学习的多任务约束优化算法研究
- **Subtitle**: 学士学位论文答辩
- **Info**: 中国地质大学（武汉）地球科学学院 | 导师：龚文引
- **Rhythm**: anchor

#### Slide 02 - 目录

- **Layout**: Left decorative image + right numbered sections
- **Title**: 目录
- **Content**:
  - 01 研究背景与动机
  - 02 理论基础
  - 03 RL-CDE 算法设计
  - 04 实验设计
  - 05 实验结果
  - 06 总结与展望
- **Rhythm**: anchor

### Part 2: 研究背景与动机

#### Slide 03 - 章节页：研究背景与动机

- **Layout**: Chapter divider with image
- **Title**: 研究背景与动机
- **Rhythm**: anchor

#### Slide 04 - 研究背景

- **Layout**: Three-column cards
- **Title**: 研究背景
- **Content**:
  - 工程优化问题复杂化趋势（智能制造、能源调度、结构设计、路径规划）
  - 进化多任务优化：跨任务知识共享提升效率
  - 固定参数策略的局限：难以在探索、约束修复、精修间灵活切换
- **Rhythm**: dense

#### Slide 05 - 问题与挑战

- **Layout**: Three-column cards
- **Title**: 问题与挑战
- **Content**:
  - 约束优化的阶段性：早期逼近可行域 → 中后期目标改进
  - 负迁移风险：不同任务可行域可能完全不重叠
  - 表格型 Q-learning 的覆盖不足问题
- **Rhythm**: dense

#### Slide 06 - 研究目标与贡献概览

- **Layout**: Three-column cards
- **Title**: 研究目标与贡献
- **Content**:
  - 提出 RL-CDE：CDE 搜索内核 + Q-learning 参数控制器
  - 知识共享载体从候选解升级为参数控制策略
  - 三项部署稳定机制
- **Rhythm**: dense

### Part 3: 理论基础

#### Slide 07 - 章节页：理论基础

- **Layout**: Chapter divider
- **Title**: 理论基础
- **Rhythm**: anchor

#### Slide 08 - 约束差分进化（CDE）基础

- **Layout**: Three-column cards
- **Title**: 约束差分进化基础
- **Content**:
  - DE 核心：差分变异 + 二项式交叉 + 选择
  - 约束处理：可行优先规则 + ε 约束松弛
  - 参数敏感性：F、CR、局部搜索概率等影响搜索行为
- **Rhythm**: dense

#### Slide 09 - 强化学习参数控制

- **Layout**: Process flow (MDP)
- **Title**: 强化学习参数控制
- **Content**:
  - MDP 建模：状态 → 动作 → 奖励
  - Q-learning 经典形式 + ε-greedy
  - 选择表格型 RL 而非深度 RL：可解释性
- **Rhythm**: dense

### Part 4: RL-CDE 算法设计

#### Slide 10 - 章节页：RL-CDE 算法设计

- **Layout**: Chapter divider
- **Title**: RL-CDE 算法设计
- **Rhythm**: anchor

#### Slide 11 - 总体框架

- **Layout**: Asymmetric split (image left + text right)
- **Title**: RL-CDE 总体框架
- **Image**: image01.png（RL-CDE 总体关键算法流程）
- **Content**:
  - 上下两层架构：底层 CDE 求解器 + 上层 Q-learning 控制器
  - 训练：多任务共享 Q 表联合训练
  - 部署：冻结 Q 表 + 安全回退机制
- **Rhythm**: breathing

#### Slide 12 - 状态空间设计

- **Layout**: Three-column cards
- **Title**: 状态空间设计
- **Content**:
  - 低维可解释状态：搜索进度 | 可行率 | 改进幅度 | 违约信号
  - 离散化分箱：适配表格型 Q-learning
  - 扩展特征：等式约束比例、变量尺度、动作接受率
- **Rhythm**: dense

#### Slide 13 - 动作空间设计

- **Layout**: Asymmetric split (image left + text right)
- **Title**: 动作空间设计
- **Image**: image02.png（动作空间语义地图）
- **Content**:
  - 六种语义化动作
  - 每个动作对应一组八元组参数组合
- **Rhythm**: dense

#### Slide 14 - 阶段感知奖励函数

- **Layout**: Asymmetric split (image left + text right)
- **Title**: 阶段感知奖励函数
- **Image**: image04.jpeg（阶段感知奖励机制）
- **Content**:
  - 四项基础奖励：目标改进 + 违约下降 + 可行率提升 + 严格档案改进
  - 两级阶段感知权重切换
  - 事件型奖惩
- **Rhythm**: dense

#### Slide 15 - 部署稳定机制

- **Layout**: Asymmetric split (image left + text right)
- **Title**: 部署稳定机制
- **Image**: image03.png（部署期安全动作选择流程）
- **Content**:
  - 平衡任务采样（difficulty_weighted）
  - 未知状态近邻回退
  - 低置信决策保护 + 脆弱阶段动作约束
- **Rhythm**: dense

### Part 5: 实验设计

#### Slide 16 - 章节页：实验设计

- **Layout**: Chapter divider
- **Title**: 实验设计
- **Rhythm**: anchor

#### Slide 17 - 基准测试与实验协议

- **Layout**: Vertical list
- **Title**: 基准测试与实验协议
- **Content**:
  - CEC2006：22 个约束连续优化问题
  - CEC2020 RWCO：17-18 个真实世界约束优化问题
  - 两类协议：共享任务 / 显式 train-validation-test 拆分
  - 四组实验：CEC2006 共享、CEC2006 拆分、CEC2020 共享、CEC2020 拆分
- **Rhythm**: dense

#### Slide 18 - 评价指标体系

- **Layout**: Vertical list (4 categories)
- **Title**: 评价指标体系
- **Content**:
  - 可行性指标：FR、末代种群可行率、平均最优违约度
  - 解质量指标：平均最终评分、相对误差
  - 迁移指标：PIR、STR、NTR、RTS
  - 统计指标：Wilcoxon 检验、rank-biserial 效应量
- **Rhythm**: dense

### Part 6: 实验结果

#### Slide 19 - 章节页：实验结果

- **Layout**: Chapter divider
- **Title**: 实验结果
- **Rhythm**: anchor

#### Slide 20 - CEC2006 实验结果

- **Layout**: KPI cards top + image bottom
- **Title**: CEC2006 实验结果
- **Content**:
  - 共享任务：15/22 改进，0 退化，STR=68.18%，平均 PIR=9.15%
  - 显式拆分：4/5 未见任务改进，STR=80%，平均 PIR=49.90%
  - 代表性案例：g05（FR 0→100%，PIR=99.48%）、g15（FR 0→87.5%）
- **Images**: 收敛曲线图（从 outputs 选取）
- **Rhythm**: dense

#### Slide 21 - CEC2020 RWCO 实验结果

- **Layout**: KPI cards top + image bottom
- **Title**: CEC2020 RWCO 实验结果
- **Content**:
  - 共享任务：10/17 改进，1 退化，STR=58.82%，平均 PIR=14.40%
  - 显式拆分：4/4 未见任务全部改进，STR=100%
  - 代表性案例：rwco04（FR 37.5%→100%）、rwco03（PIR=760.89%）
- **Images**: 收敛曲线图（从 outputs 选取）
- **Rhythm**: dense

#### Slide 22 - 消融实验

- **Layout**: Image top + comparison table bottom
- **Title**: 消融实验
- **Image**: image13.png（消融实验总体对比概览）
- **Content**:
  - Fixed Action 退化严重（STR=23.53%，NTR=52.94%）
  - 去掉违约/可行性奖励均显著拉低性能
  - Heuristic-Only 缺乏时机判断
  - 结论：动态动作选择是核心
- **Rhythm**: dense

### Part 7: 总结与展望

#### Slide 23 - 章节页：总结与展望

- **Layout**: Chapter divider
- **Title**: 总结与展望
- **Rhythm**: anchor

#### Slide 24 - 工作总结

- **Layout**: Vertical list
- **Title**: 工作总结
- **Content**:
  - 核心贡献：RL-CDE 框架（CDE + 共享 Q-learning）
  - 三项原创机制：平衡采样、近邻回退、脆弱阶段约束
  - 关键结论：正向迁移效果明确（四组实验均无统计显著更差任务）
- **Rhythm**: dense

#### Slide 25 - 未来展望

- **Layout**: Vertical list
- **Title**: 未来展望
- **Content**:
  - 扩展实验协议外部泛化能力
  - 增强状态表示与任务表征
  - 扩展对比基线与消融深度
  - 加强理论分析与可解释性
  - 多智能体参数控制架构
- **Rhythm**: dense

#### Slide 26 - 致谢

- **Layout**: Centered text
- **Title**: 谢谢各位老师！
- **Subtitle**: 欢迎提问与指导
- **Rhythm**: anchor

---

## X. Speaker Notes Requirements

- **Filename**: match SVG names (e.g., `01_cover.md`)
- **Total duration**: ~15-20 minutes
- **Notes style**: formal academic
- **Presentation purpose**: inform + persuade (展示研究成果，说服评委方法有效)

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
8. `clipPath` conditionally allowed only on `<image>` elements

### PPT Compatibility Rules:

- `<g opacity="...">` FORBIDDEN (set on each child element individually)
- Image transparency uses overlay mask layer
- Inline styles only; external CSS and `@font-face` FORBIDDEN
