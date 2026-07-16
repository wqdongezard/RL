# Execution Lock

> Machine-readable execution contract. Executor MUST `read_file` this before every SVG page.

## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## colors
- bg: #FFFFFF
- secondary_bg: #F5F7FA
- primary: #003366
- accent: #0066CC
- secondary_accent: #CC0000
- text: #333333
- text_secondary: #666666
- text_tertiary: #999999
- border: #D0D7E0
- success: #28A745
- warning: #FFA500
- info_bg: #E8F4FC
- header_bg: #003366
- left_bar: #CC0000

## typography
- font_family: "Microsoft YaHei", Arial, sans-serif
- body_family: "Microsoft YaHei", Arial, sans-serif
- code_family: Consolas, "Courier New", monospace
- body: 18
- title: 28
- subtitle: 22
- annotation: 14
- cover_title: 56
- chapter_title: 56
- card_title: 22
- page_number: 12

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: alert-circle, brain, chart-bar, target, settings, bulb, shield, users, check, trending-up, code, book-2, search, star, lock, info-circle

## images
- image_001: sources/基于强化学习的多任务约束优化算法研究_files/image_001.png | no-crop
- image_002: sources/基于强化学习的多任务约束优化算法研究_files/image_002.png | no-crop
- image_003: sources/基于强化学习的多任务约束优化算法研究_files/image_003.png | no-crop
- image_004: sources/基于强化学习的多任务约束优化算法研究_files/image_004.png | no-crop
- image_005: sources/基于强化学习的多任务约束优化算法研究_files/image_005.jpeg | no-crop
- image_006: sources/基于强化学习的多任务约束优化算法研究_files/image_006.png | no-crop
- image_007: sources/基于强化学习的多任务约束优化算法研究_files/image_007.png | no-crop
- fig5_1_shared_overview: images/fig5_1_shared_overview.png | no-crop
- fig5_1_shared_task_improvements: images/fig5_1_shared_task_improvements.png | no-crop
- fig5_2_shared_paired_win_loss: images/fig5_2_shared_paired_win_loss.png | no-crop
- fig5_3_shared_g22_best_so_far: images/fig5_3_shared_g22_best_so_far.png | no-crop
- fig5_4_shared_g23_best_so_far: images/fig5_4_shared_g23_best_so_far.png | no-crop
- fig5_13_shared_full_convergence: images/fig5_13_shared_full_convergence_best_so_far.png | no-crop
- fig5_5_split_compare: images/fig5_5_split_compare.png | no-crop
- fig5_5_split_initial_task_improvements: images/fig5_5_split_initial_task_improvements.png | no-crop
- fig5_6_split_initial_g23: images/fig5_6_split_initial_g23_best_so_far.png | no-crop
- fig5_7_split_main_task_improvements: images/fig5_7_split_main_task_improvements.png | no-crop
- fig5_8_split_main_paired_win_loss: images/fig5_8_split_main_paired_win_loss.png | no-crop
- fig5_9_split_main_g22: images/fig5_9_split_main_g22_best_so_far.png | no-crop
- fig5_14_split_main_full_convergence: images/fig5_14_split_main_full_convergence_best_so_far.png | no-crop
- fig5_10_ablation_heuristic_only: images/fig5_10_ablation_heuristic_only_task_improvements.png | no-crop
- fig5_11_ablation_no_violation: images/fig5_11_ablation_no_violation_reward_task_improvements.png | no-crop
- fig5_12_ablation_fixed_action: images/fig5_12_ablation_fixed_action_task_improvements.png | no-crop

## page_rhythm
- P01: anchor
- P02: anchor
- P03: dense
- P04: dense
- P05: breathing
- P06: dense
- P07: breathing
- P08: dense
- P09: dense
- P10: dense
- P11: breathing
- P12: dense
- P13: dense
- P14: dense
- P15: dense
- P16: dense
- P17: dense
- P18: dense
- P19: dense
- P20: dense
- P21: dense
- P22: dense
- P23: dense
- P24: dense
- P25: anchor

## page_layouts
- P01: 01_cover
- P02: 02_toc
- P25: 04_ending

## page_charts
- P03: icon_grid
- P04: comparison_table
- P05: pyramid_chart
- P07: process_flow
- P13: basic_table
- P14: icon_grid
- P21: consulting_table
- P23: consulting_table
- P24: vertical_list

## forbidden
- Mixing icon libraries
- rgba()
- `<style>`, `class`, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<script>`, `<iframe>`, `<symbol>`+`<use>`
- `<g opacity>` (set opacity on each child element individually)
- HTML named entities in text
