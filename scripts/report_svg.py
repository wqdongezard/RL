"""从已有实验输出目录生成 SVG 图表。

用法:
    python scripts/report_svg.py outputs/CEC2006_Shared_Main_22Tasks_Improve15
    python scripts/report_svg.py outputs/CEC2006_Shared_Main_22Tasks_Improve15 outputs/CEC2020_RWCO_Split_Main_...

功能:
    1. 读取 raw_results.csv，重新计算统计量，生成矢量 SVG 柱状图（task_improvements.svg、paired_win_loss.svg）
    2. 将 figures/ 下的收敛曲线 PNG 嵌入 SVG 容器，保存到 figures_svg/ 目录
    不修改任何已有文件。
"""
from __future__ import annotations

import argparse
import base64
import struct
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 复用项目已有的指标计算
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiments.metrics import (
    AlgoStats,
    SignificanceResult,
    paired_sign_test,
    performance_improvement_rate,
)


# ── 样式 ──────────────────────────────────────────────────────────────────
def _style() -> None:
    plt.rcParams.update({
        'figure.figsize': (8, 4.8),
        'axes.grid': True,
        'grid.alpha': 0.25,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 10,
        'font.sans-serif': [
            'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
            'Arial Unicode MS', 'DejaVu Sans',
        ],
        'axes.unicode_minus': False,
    })


def _rotate_task_labels(ax, rotation: float = 35.0) -> None:
    ax.tick_params(axis='x', labelrotation=rotation)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment('right')


# ── 从 CSV 计算统计量 ─────────────────────────────────────────────────────
def _compute_task_stats(df: pd.DataFrame) -> dict[str, dict[str, AlgoStats]]:
    """按 (task, algorithm) 分组，计算 AlgoStats。"""
    baseline_label = df['algorithm'].unique()
    # 约定：名称不含 'RL' 的是 baseline
    bl = [a for a in baseline_label if 'RL' not in a.upper()]
    ch = [a for a in baseline_label if 'RL' in a.upper()]
    baseline_algo = bl[0] if bl else baseline_label[0]
    challenger_algo = ch[0] if ch else baseline_label[1]

    task_stats: dict[str, dict[str, AlgoStats]] = {}
    for task, group in df.groupby('task'):
        stats = {}
        for algo, ag in group.groupby('algorithm'):
            scores = ag['final_score'].tolist()
            violations = ag['best_violation'].tolist()
            feasible_flags = ag['feasible'].tolist()
            feas_rates = ag['final_feasible_rate'].tolist()
            obj_when_feas = ag.loc[ag['feasible'] == 1, 'best_objective'].tolist()
            rel_errors = ag['relative_error'].tolist()
            wall_times = ag['wall_clock_time_sec'].tolist()
            func_evals = ag['function_evaluations'].tolist()

            finite_scores = [s for s in scores if np.isfinite(s)]
            mean_s = float(np.mean(finite_scores)) if finite_scores else float('nan')
            std_s = float(np.std(finite_scores)) if finite_scores else float('nan')
            cv = std_s / abs(mean_s) if abs(mean_s) > 1e-15 else float('nan')

            stats[algo] = AlgoStats(
                mean_score=mean_s,
                std_score=std_s,
                score_cv=cv,
                feasible_run_rate=float(np.mean(feasible_flags)) if feasible_flags else 0.0,
                mean_final_feasible_rate=float(np.mean(feas_rates)) if feas_rates else 0.0,
                mean_best_violation=float(np.mean(violations)) if violations else float('nan'),
                max_best_violation=float(np.max(violations)) if violations else float('nan'),
                mean_objective_when_feasible=float(np.mean(obj_when_feas)) if obj_when_feas else float('nan'),
                mean_relative_error=float(np.mean(rel_errors)) if rel_errors else float('nan'),
                mean_wall_clock_time_sec=float(np.mean(wall_times)) if wall_times else float('nan'),
                mean_function_evaluations=float(np.mean(func_evals)) if func_evals else float('nan'),
            )
        task_stats[task] = stats
    return task_stats, baseline_algo, challenger_algo


def _compute_significance(
    df: pd.DataFrame, baseline_algo: str, challenger_algo: str,
) -> dict[str, SignificanceResult]:
    """逐任务做配对符号检验。"""
    significance: dict[str, SignificanceResult] = {}
    for task, group in df.groupby('task'):
        bl_scores = group.loc[group['algorithm'] == baseline_algo, 'final_score'].sort_index().tolist()
        ch_scores = group.loc[group['algorithm'] == challenger_algo, 'final_score'].sort_index().tolist()
        n = min(len(bl_scores), len(ch_scores))
        if n == 0:
            significance[task] = SignificanceResult(wins=0, losses=0, ties=0, p_value=1.0, rank_biserial=0.0)
        else:
            significance[task] = paired_sign_test(bl_scores[:n], ch_scores[:n])
    return significance


# ── SVG 柱状图 ────────────────────────────────────────────────────────────
def plot_improvement_svg(
    task_stats: dict[str, dict[str, AlgoStats]],
    baseline_algo: str,
    challenger_algo: str,
    output_path: Path,
) -> None:
    _style()
    tasks = sorted(task_stats.keys())
    improvements = []
    for task in tasks:
        baseline = float(task_stats[task][baseline_algo].mean_score)
        challenger = float(task_stats[task][challenger_algo].mean_score)
        improvements.append(performance_improvement_rate(baseline, challenger))

    fig, ax = plt.subplots()
    colors = ['#2a9d8f' if v >= 0 else '#e76f51' for v in improvements]
    ax.bar(tasks, improvements, color=colors)
    ax.axhline(0.0, color='black', linewidth=1.0)
    ax.set_ylabel('PIR (%)')
    ax.set_title('Task-Level Relative Improvement')
    _rotate_task_labels(ax)

    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(output_path, format='svg')
    plt.close(fig)


def plot_significance_svg(
    significance_map: dict[str, SignificanceResult],
    output_path: Path,
) -> None:
    _style()
    tasks = sorted(significance_map.keys())
    wins = [significance_map[t].wins for t in tasks]
    losses = [significance_map[t].losses for t in tasks]

    x = np.arange(len(tasks))
    width = 0.36

    fig, ax = plt.subplots()
    ax.bar(x - width / 2, wins, width=width, label='RL-CDE Wins', color='#1d3557')
    ax.bar(x + width / 2, losses, width=width, label='CDE Wins', color='#d62828')
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel('Paired Runs')
    ax.set_title('Paired-Seed Win/Loss Counts')
    ax.legend()
    _rotate_task_labels(ax)

    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(output_path, format='svg')
    plt.close(fig)


# ── PNG → SVG 容器嵌入 ───────────────────────────────────────────────────
def _png_dimensions(data: bytes) -> tuple[int, int]:
    """从 PNG IHDR 读取宽高。"""
    return struct.unpack('>II', data[16:24])


def wrap_png_as_svg(png_path: Path) -> str:
    data = png_path.read_bytes()
    w, h = _png_dimensions(data)
    b64 = base64.b64encode(data).decode('ascii')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'
        f'<image href="data:image/png;base64,{b64}" width="{w}" height="{h}"/>'
        f'</svg>'
    )


# ── 处理单个输出目录 ─────────────────────────────────────────────────────
def process_output_dir(output_dir: Path) -> None:
    csv_path = output_dir / 'raw_results.csv'
    figures_dir = output_dir / 'figures'
    svg_dir = output_dir / 'figures_svg'

    if not csv_path.exists():
        print(f'  跳过 {output_dir.name}：raw_results.csv 不存在')
        return

    svg_dir.mkdir(parents=True, exist_ok=True)

    # 1. 从 CSV 生成矢量柱状图
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    task_stats, baseline_algo, challenger_algo = _compute_task_stats(df)
    significance = _compute_significance(df, baseline_algo, challenger_algo)

    plot_improvement_svg(task_stats, baseline_algo, challenger_algo, svg_dir / 'task_improvements.svg')
    plot_significance_svg(significance, svg_dir / 'paired_win_loss.svg')
    print(f'  矢量柱状图已生成: {svg_dir}/')

    # 2. 收敛曲线 PNG → SVG 容器（跳过将被矢量版本替代的柱状图）
    _vector_names = {'task_improvements', 'paired_win_loss'}
    if figures_dir.exists():
        png_count = 0
        for png_file in sorted(figures_dir.glob('*.png')):
            if png_file.stem in _vector_names:
                continue
            svg_content = wrap_png_as_svg(png_file)
            svg_out = svg_dir / (png_file.stem + '.svg')
            svg_out.write_text(svg_content, encoding='utf-8')
            png_count += 1
        print(f'  收敛曲线已嵌入 SVG: {png_count} 个文件')
    else:
        print(f'  未找到 figures/ 目录，跳过收敛曲线')


# ── 主入口 ────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description='从已有实验输出生成 SVG 图表')
    parser.add_argument(
        'dirs', nargs='+', metavar='OUTPUT_DIR',
        help='outputs/ 下的实验目录路径',
    )
    args = parser.parse_args()

    for d in args.dirs:
        output_dir = Path(d)
        if not output_dir.is_absolute():
            output_dir = Path(__file__).resolve().parent.parent / output_dir
        if not output_dir.is_dir():
            print(f'目录不存在: {output_dir}')
            continue
        print(f'处理: {output_dir.name}')
        process_output_dir(output_dir)

    print('完成。')


if __name__ == '__main__':
    main()
