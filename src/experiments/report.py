from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import numpy as np

from src.core.types import GenerationSnapshot, stack_scores
from src.experiments.metrics import AlgoStats, SignificanceResult, performance_improvement_rate


CONCLUSION_TEXT = {
    'RL provides a positive multitask transfer gain with supporting statistical evidence.': {
        'zh': '强化学习（RL）带来了正向多任务迁移增益，并提供了支持性的统计证据。',
        'en': 'RL provides a positive multitask transfer gain with supporting statistical evidence.',
    },
    'RL improves the overall multitask result, but the statistical evidence is still limited.': {
        'zh': 'RL 提升了整体多任务效果，但相关统计证据仍然有限。',
        'en': 'RL improves the overall multitask result, but the statistical evidence is still limited.',
    },
    'RL is roughly neutral relative to the baseline in the current multitask setting.': {
        'zh': '在当前多任务设置下，强化学习（RL）相较于基线模型大致呈中性效果。',
        'en': 'RL is roughly neutral relative to the baseline in the current multitask setting.',
    },
    'The shared RL controller changes the search behavior, but negative transfer is still visible in the current setting.': {
        'zh': '共享强化学习控制器改变了搜索行为，但在当前设置下仍能观察到负迁移现象。',
        'en': 'The shared RL controller changes the search behavior, but negative transfer is still visible in the current setting.',
    },
    'RL shows task-dependent transfer gains, but negative transfer or weak robustness remains visible.': {
        'zh': 'RL 在部分任务上表现出迁移收益，但负迁移或稳健性不足仍然存在。',
        'en': 'RL shows task-dependent transfer gains, but negative transfer or weak robustness remains visible.',
    },
    'No comparable tasks were produced.': {
        'zh': '未生成可比较的任务。',
        'en': 'No comparable tasks were produced.',
    },
}


def _localize_conclusion(value: str, language: str) -> str:
    mapping = CONCLUSION_TEXT.get(value)
    if mapping is None:
        return value
    return mapping.get(language, value)


REPORT_TEXT = {
    'en': {
        'title': 'RL-MFEA vs MFEA Experiment Report',
        'setup': 'Setup',
        'config_file': 'Config file',
        'resolved_config': 'Resolved config',
        'config_snapshot': 'Config snapshot',
        'ablation_mode': 'Ablation mode',
        'training_episodes': 'Training episodes',
        'visited_q_states': 'Visited Q states',
        'training_wall_clock': 'Training wall-clock',
        'evaluation_wall_clock': 'Evaluation wall-clock',
        'policy_diagnostics': 'Policy diagnostics',
        'task_splits': 'Task Splits',
        'split_mode': 'Split mode',
        'train_tasks': 'Train tasks',
        'validation_tasks': 'Validation tasks',
        'test_tasks': 'Test tasks',
        'legacy_shared_tasks': 'legacy_shared_tasks',
        'explicit_split': 'explicit_split',
        'validation_model_selection': 'Validation Model Selection',
        'enabled': 'Enabled',
        'metric': 'Metric',
        'interval_episodes': 'Interval episodes',
        'validation_seeds': 'Validation seeds',
        'best_checkpoint_episode': 'Best checkpoint episode',
        'best_metric_value': 'Best metric value',
        'best_validation_average_pir': 'Best validation average PIR',
        'best_validation_significant_better': 'Best validation significant better tasks',
        'validation_summary_file': 'Validation summary file',
        'state_encoder': 'State Encoder',
        'core_bins': 'Core bins',
        'extended_bins': 'Extended bins',
        'task_meta_features': 'Task meta features',
        'approx_state_space_size': 'Approx state space size',
        'actual_visited_states': 'Actual visited states',
        'overall_rl_effect': 'Overall RL Effect',
        'improved_tasks': 'Improved tasks',
        'worse_tasks': 'Worse tasks',
        'str': 'STR',
        'ntr': 'NTR',
        'average_pir': 'Average PIR',
        'raw_average_pir': 'Raw average PIR',
        'median_pir': 'Median PIR',
        'worst_pir': 'Worst PIR',
        'best_pir': 'Best PIR',
        'robust_transfer_score': 'Robust transfer score',
        'transfer_efficiency': 'Transfer efficiency',
        'significant_better_tasks': 'Significant better tasks',
        'significant_worse_tasks': 'Significant worse tasks',
        'mean_rank_biserial': 'Mean rank-biserial',
        'mps_mfea': 'MPS (MFEA)',
        'mps_rl': 'MPS (RL-MFEA)',
        'mps_gain': 'MPS gain',
        'evidence_level': 'Evidence level',
        'paper_position': 'Paper position',
        'conclusion': 'Conclusion',
        'task_metrics': 'Task Metrics',
        'statistical_robustness': 'Statistical Robustness',
        'stability_and_cost': 'Stability And Cost',
        'notes': 'Notes',
        'figures': 'Figures',
        'task': 'Task',
        'mfea_score': 'MFEA score',
        'rl_score': 'RL score',
        'pir_pct': 'PIR (%)',
        'mfea_fr': 'MFEA FR',
        'rl_fr': 'RL FR',
        'mfea_violation': 'MFEA violation',
        'rl_violation': 'RL violation',
        'mfea_re': 'MFEA RE',
        'rl_re': 'RL RE',
        'sign_p': 'Sign p',
        'rank_biserial': 'Rank-biserial',
        'wilcoxon_p': 'Wilcoxon p',
        'mean_score_diff': 'Mean score diff (MFEA-RL)',
        'ci_score_diff': '95% CI score diff',
        'ci_pir': '95% CI PIR',
        'mfea_score_cv': 'MFEA score CV',
        'rl_score_cv': 'RL score CV',
        'mfea_final_fr': 'MFEA final FR',
        'rl_final_fr': 'RL final FR',
        'mfea_time': 'MFEA time (s)',
        'rl_time': 'RL time (s)',
        'fes': 'FEs',
        'note_1': 'FR is the feasible run rate across paired seeds.',
        'note_2': 'Final FR is the mean feasible ratio in the last population of each run.',
        'note_3': 'RE is the relative error against the known optimum when a feasible solution is found.',
        'note_4': 'Average PIR is reported as a trimmed mean with a denominator floor to avoid near-zero score and outlier inflation.',
        'note_5': 'Bootstrap intervals summarize statistical stability, not guaranteed superiority.',
        'none': 'none',
    },
    'zh': {
        'title': 'RL-MFEA 与 MFEA 实验报告',
        'setup': '实验设置',
        'config_file': '配置文件',
        'resolved_config': '解析后配置',
        'config_snapshot': '配置快照',
        'ablation_mode': '消融模式',
        'training_episodes': '训练回合数',
        'visited_q_states': 'Q 表访问状态数',
        'training_wall_clock': '训练耗时',
        'evaluation_wall_clock': '评估耗时',
        'policy_diagnostics': '策略诊断文件',
        'task_splits': '任务划分',
        'split_mode': '划分方式',
        'train_tasks': '训练任务',
        'validation_tasks': '验证任务',
        'test_tasks': '测试任务',
        'legacy_shared_tasks': '旧版共享任务',
        'explicit_split': '显式拆分',
        'validation_model_selection': '验证集选模',
        'enabled': '是否启用',
        'metric': '选择指标',
        'interval_episodes': '检查间隔回合',
        'validation_seeds': '验证种子',
        'best_checkpoint_episode': '最佳 checkpoint 回合',
        'best_metric_value': '最佳指标值',
        'best_validation_average_pir': '最佳验证平均 PIR',
        'best_validation_significant_better': '最佳验证显著更优任务数',
        'validation_summary_file': '验证摘要文件',
        'state_encoder': '状态编码器',
        'core_bins': '核心分桶',
        'extended_bins': '扩展分桶',
        'task_meta_features': '任务元特征',
        'approx_state_space_size': '近似状态空间大小',
        'actual_visited_states': '实际访问状态数',
        'overall_rl_effect': 'RL 总体效果',
        'improved_tasks': '改进任务数',
        'worse_tasks': '退化任务数',
        'str': 'STR',
        'ntr': 'NTR',
        'average_pir': '平均 PIR',
        'raw_average_pir': '原始平均 PIR',
        'median_pir': '中位 PIR',
        'worst_pir': '最差 PIR',
        'best_pir': '最佳 PIR',
        'robust_transfer_score': '稳健迁移分数',
        'transfer_efficiency': '迁移效率',
        'significant_better_tasks': '显著更优任务数',
        'significant_worse_tasks': '显著更差任务数',
        'mean_rank_biserial': '平均 rank-biserial',
        'mps_mfea': 'MPS（MFEA）',
        'mps_rl': 'MPS（RL-MFEA）',
        'mps_gain': 'MPS 增益',
        'evidence_level': '证据等级',
        'paper_position': '论文定位',
        'conclusion': '结论',
        'task_metrics': '任务指标',
        'statistical_robustness': '统计稳健性',
        'stability_and_cost': '稳定性与代价',
        'notes': '说明',
        'figures': '图表',
        'task': '任务',
        'mfea_score': 'MFEA 分数',
        'rl_score': 'RL 分数',
        'pir_pct': 'PIR（%）',
        'mfea_fr': 'MFEA FR',
        'rl_fr': 'RL FR',
        'mfea_violation': 'MFEA 违约',
        'rl_violation': 'RL 违约',
        'mfea_re': 'MFEA RE',
        'rl_re': 'RL RE',
        'sign_p': 'Sign p',
        'rank_biserial': 'Rank-biserial',
        'wilcoxon_p': 'Wilcoxon p',
        'mean_score_diff': '平均分差（MFEA-RL）',
        'ci_score_diff': '95% CI 分差',
        'ci_pir': '95% CI PIR',
        'mfea_score_cv': 'MFEA 分数 CV',
        'rl_score_cv': 'RL 分数 CV',
        'mfea_final_fr': 'MFEA 末代 FR',
        'rl_final_fr': 'RL 末代 FR',
        'mfea_time': 'MFEA 时间（s）',
        'rl_time': 'RL 时间（s）',
        'fes': '函数评估次数',
        'note_1': 'FR 表示按配对种子统计的可行运行率。',
        'note_2': 'Final FR 表示每次运行最后一代种群平均可行率的均值。',
        'note_3': 'RE 表示得到可行解时，相对已知最优值的相对误差。',
        'note_4': '平均 PIR 使用截尾均值并设置分母下限，以避免近零分数和极端任务放大总体改进。',
        'note_5': 'Bootstrap 区间反映统计稳定性，不等价于绝对优势证明。',
        'none': '无',
    },
}


def _style() -> None:
    plt.rcParams.update(
        {
            'figure.figsize': (8, 4.8),
            'axes.grid': True,
            'grid.alpha': 0.25,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'font.size': 10,
            'font.sans-serif': [
                'Microsoft YaHei',
                'SimHei',
                'Noto Sans CJK SC',
                'Arial Unicode MS',
                'DejaVu Sans',
            ],
            'axes.unicode_minus': False,
        }
    )


def _fmt_float(value: float, digits: int = 6) -> str:
    if not isfinite(float(value)):
        return 'nan'
    return f'{float(value):.{digits}g}'


def _fmt_pct(value: float, digits: int = 2) -> str:
    if not isfinite(float(value)):
        return 'nan'
    return f'{float(value):.{digits}f}'


def _fmt_interval(low: float, high: float, digits: int = 3) -> str:
    if not (isfinite(float(low)) and isfinite(float(high))):
        return 'nan'
    return f'[{float(low):.{digits}f}, {float(high):.{digits}f}]'


def _rotate_task_labels(ax, rotation: float = 35.0) -> None:
    """Rotate task labels to avoid overlap on long task names such as RWCO."""
    ax.tick_params(axis='x', labelrotation=rotation)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment('right')


def _task_list_text(task_names: List[str], text: dict) -> str:
    if not task_names:
        return text['none']
    return ', '.join(task_names)


def _prepare_convergence_series(
    histories: Dict[str, Dict[str, List[List[GenerationSnapshot]]]],
    task: str,
    field_name: str = 'best_score',
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Prepare mean/std convergence series for overview and focused panels."""
    series: dict[str, dict[str, np.ndarray]] = {}
    for algo in histories:
        runs = histories.get(algo, {}).get(task, [])
        matrix = stack_scores(runs, field_name)
        if matrix.size == 0:
            continue
        if transform is not None:
            matrix = transform(matrix)
        mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0)
        x = np.arange(1, len(mean) + 1)
        series[algo] = {
            'x': x,
            'mean': mean,
            'std': std,
        }
    return series


def _first_plateau_index(curve: np.ndarray, tolerance: float) -> int:
    """返回进入稳定平台期的最早位置。"""
    if curve.size <= 2:
        return int(curve.size)
    final_value = float(curve[-1])
    for idx in range(curve.size - 1):
        tail = curve[idx:]
        if np.all(np.abs(tail - final_value) <= tolerance):
            return idx + 1
    return int(curve.size)


def _compute_focus_window(series: dict[str, dict[str, np.ndarray]]) -> tuple[int, bool]:
    """Estimate an early effective interval when long plateaus hide convergence details."""
    if not series:
        return 0, False

    total_len = max(int(payload['mean'].size) for payload in series.values())
    if total_len <= 25:
        return total_len, False

    spans = []
    for payload in series.values():
        mean = payload['mean']
        finite = mean[np.isfinite(mean)]
        if finite.size == 0:
            continue
        spans.append(float(np.max(finite) - np.min(finite)))
    global_span = max(spans) if spans else 0.0

    plateau_points: list[int] = []
    for payload in series.values():
        mean = payload['mean']
        finite = mean[np.isfinite(mean)]
        if finite.size == 0:
            continue
        local_span = float(np.max(finite) - np.min(finite))
        scale = max(local_span, global_span, abs(float(mean[-1])), 1e-12)
        tolerance = max(1e-10, 0.02 * scale)
        plateau_points.append(_first_plateau_index(mean, tolerance))

    if not plateau_points:
        return total_len, False

    plateau_start = max(plateau_points)
    focus_end = min(total_len, max(20, int(np.ceil(plateau_start * 1.25))))
    focus_needed = focus_end < int(np.ceil(total_len * 0.75))
    return focus_end, focus_needed


def _apply_focus_ylim(ax, series: dict[str, dict[str, np.ndarray]], focus_end: int) -> None:
    """按聚焦区间内的数据重新设置 y 轴范围。"""
    if focus_end <= 0:
        return

    values = []
    for payload in series.values():
        mean = payload['mean'][:focus_end]
        std = payload['std'][:focus_end]
        if mean.size == 0:
            continue
        values.extend((mean - std).tolist())
        values.extend((mean + std).tolist())

    finite = np.asarray([value for value in values if isfinite(float(value))], dtype=float)
    if finite.size == 0:
        return

    ymin = float(np.min(finite))
    ymax = float(np.max(finite))
    span = ymax - ymin
    if span <= 1e-12:
        padding = max(1e-6, 0.05 * max(abs(ymin), abs(ymax), 1.0))
    else:
        padding = max(1e-6, 0.08 * span)
    ax.set_ylim(ymin - padding, ymax + padding)

def _plot_convergence_panel(
    ax,
    series: dict[str, dict[str, np.ndarray]],
) -> None:
    for algo, payload in series.items():
        x = payload['x']
        mean = payload['mean']
        std = payload['std']
        ax.plot(x, mean, label=algo)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)


def _plot_convergence_figure(
    series: dict[str, dict[str, np.ndarray]],
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    focus_end, focus_needed = _compute_focus_window(series)

    if focus_needed:
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(8, 6.4),
            gridspec_kw={'height_ratios': [1.0, 1.45]},
            sharex=False,
        )
        overview_ax, focus_ax = axes
        _plot_convergence_panel(overview_ax, series)
        overview_ax.set_title(f'{title} (Overview)')
        overview_ax.set_xlabel('Generation')
        overview_ax.set_ylabel(y_label)
        overview_end = max(int(payload['x'][-1]) for payload in series.values())
        overview_ax.axvspan(focus_end, overview_end, color='#999999', alpha=0.08)
        overview_ax.axvline(focus_end, color='#666666', linestyle='--', linewidth=1.0, alpha=0.8)
        overview_ax.legend()

        _plot_convergence_panel(focus_ax, series)
        focus_ax.set_title(f'{title} (Early Effective Interval)')
        focus_ax.set_xlabel('Generation')
        focus_ax.set_ylabel(y_label)
        focus_ax.set_xlim(1, focus_end)
        _apply_focus_ylim(focus_ax, series, focus_end)
        focus_ax.legend()
    else:
        fig, ax = plt.subplots()
        _plot_convergence_panel(ax, series)
        ax.set_title(title)
        ax.set_xlabel('Generation')
        ax.set_ylabel(y_label)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_convergence(
    histories: Dict[str, Dict[str, List[List[GenerationSnapshot]]]],
    output_dir: Path,
) -> List[Path]:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = sorted({task for algo_map in histories.values() for task in algo_map.keys()})
    files: List[Path] = []

    for task in tasks:
        current_path = output_dir / f'convergence_current_{task}.png'
        current_series = _prepare_convergence_series(histories, task)
        _plot_convergence_figure(
            current_series,
            title=f'{task} Current Population Convergence',
            y_label='Score',
            output_path=current_path,
        )
        files.append(current_path)

        best_so_far_series = _prepare_convergence_series(
            histories,
            task,
            field_name='archive_score',
        )
        best_so_far_path = output_dir / f'convergence_best_so_far_{task}.png'
        _plot_convergence_figure(
            best_so_far_series,
            title=f'{task} Strict Archive Best-So-Far Convergence',
            y_label='Strict Archive Score',
            output_path=best_so_far_path,
        )
        files.append(best_so_far_path)

    return files
def plot_improvement_bars(
    task_stats: Dict[str, dict],
    output_dir: Path,
) -> Path:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = sorted(task_stats.keys())
    improvements = []
    for task in tasks:
        baseline = float(task_stats[task]['MFEA'].mean_score)
        challenger = float(task_stats[task]['RL-MFEA'].mean_score)
        improvements.append(performance_improvement_rate(baseline, challenger))

    fig, ax = plt.subplots()
    colors = ['#2a9d8f' if value >= 0 else '#e76f51' for value in improvements]
    ax.bar(tasks, improvements, color=colors)
    ax.axhline(0.0, color='black', linewidth=1.0)
    ax.set_ylabel('PIR (%)')
    ax.set_title('Task-Level Relative Improvement')
    _rotate_task_labels(ax)

    path = output_dir / 'task_improvements.png'
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_significance(
    significance_map: Dict[str, SignificanceResult],
    output_dir: Path,
) -> Path:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = sorted(significance_map.keys())
    wins = [significance_map[task].wins for task in tasks]
    losses = [significance_map[task].losses for task in tasks]

    x = np.arange(len(tasks))
    width = 0.36

    fig, ax = plt.subplots()
    ax.bar(x - width / 2, wins, width=width, label='RL-MFEA Wins', color='#1d3557')
    ax.bar(x + width / 2, losses, width=width, label='MFEA Wins', color='#d62828')
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylabel('Paired Runs')
    ax.set_title('Paired-Seed Win/Loss Counts')
    ax.legend()
    _rotate_task_labels(ax)

    path = output_dir / 'paired_win_loss.png'
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _build_markdown_report(
    language: str,
    task_stats: Dict[str, Dict[str, AlgoStats]],
    significance_map: Dict[str, SignificanceResult],
    figure_paths: List[Path],
    config_path: str,
    train_episodes: int,
    q_table_size: int,
    rl_effect: dict,
    training_wall_clock_time_sec: float = 0.0,
    evaluation_wall_clock_time_sec: float = 0.0,
    task_splits: dict | None = None,
    ablation_mode: str = 'rl_mfea_full',
    validation_selection: dict | None = None,
    resolved_config_path: str | None = None,
    config_snapshot_path: str | None = None,
    state_encoder_summary: dict | None = None,
    policy_diagnostics_path: str | None = None,
    report_path: Path | None = None,
) -> str:
    text = REPORT_TEXT[language]
    lines: List[str] = []
    lines.append(f"# {text['title']}")
    lines.append('')

    lines.append(f"## {text['setup']}")
    lines.append(f"- {text['config_file']}: `{config_path}`")
    if resolved_config_path:
        lines.append(f"- {text['resolved_config']}: `{resolved_config_path}`")
    if config_snapshot_path:
        lines.append(f"- {text['config_snapshot']}: `{config_snapshot_path}`")
    lines.append(f"- {text['ablation_mode']}: `{ablation_mode}`")
    lines.append(f"- {text['training_episodes']}: `{train_episodes}`")
    lines.append(f"- {text['visited_q_states']}: `{q_table_size}`")
    lines.append(f"- {text['training_wall_clock']}: `{training_wall_clock_time_sec:.3f}s`")
    lines.append(f"- {text['evaluation_wall_clock']}: `{evaluation_wall_clock_time_sec:.3f}s`")
    if policy_diagnostics_path:
        lines.append(f"- {text['policy_diagnostics']}: `{policy_diagnostics_path}`")
    lines.append('')

    if task_splits is not None:
        lines.append(f"## {text['task_splits']}")
        split_mode_key = 'legacy_shared_tasks' if task_splits.get('legacy_shared_tasks', False) else 'explicit_split'
        lines.append(f"- {text['split_mode']}: `{text[split_mode_key]}`")
        lines.append(f"- {text['train_tasks']}: `{_task_list_text(task_splits.get('train', []), text)}`")
        lines.append(f"- {text['validation_tasks']}: `{_task_list_text(task_splits.get('validation', []), text)}`")
        lines.append(f"- {text['test_tasks']}: `{_task_list_text(task_splits.get('test', []), text)}`")
        lines.append('')

    if validation_selection is not None:
        lines.append(f"## {text['validation_model_selection']}")
        lines.append(f"- {text['enabled']}: `{validation_selection.get('enabled', False)}`")
        lines.append(f"- {text['metric']}: `{validation_selection.get('metric', 'none')}`")
        lines.append(f"- {text['interval_episodes']}: `{validation_selection.get('interval_episodes', 0)}`")
        lines.append(f"- {text['validation_seeds']}: `{validation_selection.get('seeds', [])}`")
        best_episode = validation_selection.get('best_episode')
        lines.append(f"- {text['best_checkpoint_episode']}: `{best_episode if best_episode is not None else text['none']}`")
        best_metric_value = validation_selection.get('best_metric_value')
        if best_metric_value is not None:
            lines.append(f"- {text['best_metric_value']}: `{_fmt_float(best_metric_value)}`")
        best_rl_effect = validation_selection.get('best_rl_effect') or {}
        if best_rl_effect:
            lines.append(
                f"- {text['best_validation_average_pir']}: `{best_rl_effect.get('avg_relative_improvement_pct', 0.0):.3f}%`"
            )
            lines.append(
                f"- {text['best_validation_significant_better']}: `{best_rl_effect.get('significant_better_tasks', 0)}`"
            )
        best_summary_file = validation_selection.get('best_summary_file')
        if best_summary_file:
            lines.append(f"- {text['validation_summary_file']}: `{best_summary_file}`")
        lines.append('')

    if state_encoder_summary is not None:
        lines.append(f"## {text['state_encoder']}")
        lines.append(
            f"- {text['core_bins']}: "
            + f"`p={state_encoder_summary.get('progress_bins')}, "
            + f"f={state_encoder_summary.get('feasibility_bins')}, "
            + f"i={state_encoder_summary.get('improvement_bins')}, "
            + f"v={state_encoder_summary.get('violation_bins')}`"
        )
        lines.append(
            f"- {text['extended_bins']}: "
            + f"`as={state_encoder_summary.get('action_success_bins', 1)}, "
            + f"pd={state_encoder_summary.get('diversity_bins', 1)}, "
            + f"ar={state_encoder_summary.get('archive_improvement_bins', 1)}, "
            + f"tol={state_encoder_summary.get('tolerance_bins', 1)}`"
        )
        lines.append(f"- {text['task_meta_features']}: `{state_encoder_summary.get('task_meta_features', [])}`")
        lines.append(f"- {text['approx_state_space_size']}: `{state_encoder_summary.get('approx_state_space_size', 0)}`")
        if 'actual_visited_states' in state_encoder_summary:
            lines.append(f"- {text['actual_visited_states']}: `{state_encoder_summary.get('actual_visited_states', 0)}`")
        lines.append('')

    lines.append(f"## {text['overall_rl_effect']}")
    lines.append(f"- {text['improved_tasks']}: `{rl_effect.get('improved_tasks', 0)}/{rl_effect.get('total_tasks', 0)}`")
    lines.append(f"- {text['worse_tasks']}: `{rl_effect.get('worse_tasks', 0)}`")
    lines.append(f"- {text['str']}: `{rl_effect.get('successful_transfer_rate', 0.0):.2%}`")
    lines.append(f"- {text['ntr']}: `{rl_effect.get('negative_transfer_rate', 0.0):.2%}`")
    lines.append(f"- {text['average_pir']}: `{rl_effect.get('avg_relative_improvement_pct', 0.0):.3f}%`")
    if 'raw_avg_relative_improvement_pct' in rl_effect:
        lines.append(f"- {text['raw_average_pir']}: `{rl_effect.get('raw_avg_relative_improvement_pct', 0.0):.3f}%`")
    if 'median_relative_improvement_pct' in rl_effect:
        lines.append(f"- {text['median_pir']}: `{rl_effect.get('median_relative_improvement_pct', 0.0):.3f}%`")
    lines.append(f"- {text['worst_pir']}: `{rl_effect.get('worst_relative_improvement_pct', 0.0):.3f}%`")
    lines.append(f"- {text['best_pir']}: `{rl_effect.get('best_relative_improvement_pct', 0.0):.3f}%`")
    lines.append(f"- {text['robust_transfer_score']}: `{rl_effect.get('robust_transfer_score', 0.0):.3f}`")
    lines.append(f"- {text['transfer_efficiency']}: `{rl_effect.get('transfer_efficiency_pct', 0.0):.3f}%`")
    lines.append(f"- {text['significant_better_tasks']}: `{rl_effect.get('significant_better_tasks', 0)}`")
    lines.append(f"- {text['significant_worse_tasks']}: `{rl_effect.get('significant_worse_tasks', 0)}`")
    lines.append(f"- {text['mean_rank_biserial']}: `{rl_effect.get('mean_rank_biserial', 0.0):.3f}`")
    lines.append(f"- {text['mps_mfea']}: `{rl_effect.get('multitask_performance_score', {}).get('MFEA', 0.0):.6f}`")
    lines.append(f"- {text['mps_rl']}: `{rl_effect.get('multitask_performance_score', {}).get('RL-MFEA', 0.0):.6f}`")
    lines.append(f"- {text['mps_gain']}: `{rl_effect.get('multitask_performance_score_gain', 0.0):.6f}`")
    if 'evidence_level' in rl_effect:
        lines.append(f"- {text['evidence_level']}: `{rl_effect.get('evidence_level')}`")
    if 'paper_position' in rl_effect:
        lines.append(f"- {text['paper_position']}: `{rl_effect.get('paper_position')}`")
    localized_conclusion = _localize_conclusion(str(rl_effect.get('conclusion', 'No comparable tasks were produced.')), language)
    lines.append(f"- {text['conclusion']}: **{localized_conclusion}**")
    lines.append('')

    lines.append(f"## {text['task_metrics']}")
    lines.append('')
    lines.append(
        '| '
        + ' | '.join([
            text['task'],
            text['mfea_score'],
            text['rl_score'],
            text['pir_pct'],
            text['mfea_fr'],
            text['rl_fr'],
            text['mfea_violation'],
            text['rl_violation'],
            text['mfea_re'],
            text['rl_re'],
            text['sign_p'],
            text['rank_biserial'],
        ])
        + ' |'
    )
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')

    for task in sorted(task_stats.keys()):
        baseline = task_stats[task]['MFEA']
        challenger = task_stats[task]['RL-MFEA']
        sig = significance_map[task]
        improvement = performance_improvement_rate(baseline.mean_score, challenger.mean_score)
        lines.append(
            '| '
            + task
            + f" | {_fmt_float(baseline.mean_score)}"
            + f" | {_fmt_float(challenger.mean_score)}"
            + f" | {_fmt_pct(improvement)}"
            + f" | {baseline.feasible_run_rate:.2%}"
            + f" | {challenger.feasible_run_rate:.2%}"
            + f" | {_fmt_float(baseline.mean_best_violation)}"
            + f" | {_fmt_float(challenger.mean_best_violation)}"
            + f" | {_fmt_float(baseline.mean_relative_error)}"
            + f" | {_fmt_float(challenger.mean_relative_error)}"
            + f" | {sig.p_value:.4f}"
            + f" | {sig.rank_biserial:.3f} |"
        )

    lines.append('')
    lines.append(f"## {text['statistical_robustness']}")
    lines.append('')
    lines.append(
        '| '
        + ' | '.join([
            text['task'],
            text['sign_p'],
            text['wilcoxon_p'],
            text['mean_score_diff'],
            text['ci_score_diff'],
            text['ci_pir'],
        ])
        + ' |'
    )
    lines.append('|---|---:|---:|---:|---:|---:|')
    for task in sorted(significance_map.keys()):
        sig = significance_map[task]
        lines.append(
            '| '
            + task
            + f" | {sig.p_value:.4f}"
            + f" | {_fmt_float(sig.wilcoxon_p_value)}"
            + f" | {_fmt_float(sig.bootstrap_score_diff_mean)}"
            + f" | {_fmt_interval(sig.bootstrap_score_diff_ci_low, sig.bootstrap_score_diff_ci_high)}"
            + f" | {_fmt_interval(sig.bootstrap_pir_ci_low, sig.bootstrap_pir_ci_high)} |"
        )

    lines.append('')
    lines.append(f"## {text['stability_and_cost']}")
    lines.append('')
    lines.append(
        '| '
        + ' | '.join([
            text['task'],
            text['mfea_score_cv'],
            text['rl_score_cv'],
            text['mfea_final_fr'],
            text['rl_final_fr'],
            text['mfea_time'],
            text['rl_time'],
            text['fes'],
        ])
        + ' |'
    )
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')

    for task in sorted(task_stats.keys()):
        baseline = task_stats[task]['MFEA']
        challenger = task_stats[task]['RL-MFEA']
        fes = challenger.mean_function_evaluations if isfinite(challenger.mean_function_evaluations) else baseline.mean_function_evaluations
        lines.append(
            '| '
            + task
            + f" | {_fmt_float(baseline.score_cv)}"
            + f" | {_fmt_float(challenger.score_cv)}"
            + f" | {baseline.mean_final_feasible_rate:.2%}"
            + f" | {challenger.mean_final_feasible_rate:.2%}"
            + f" | {_fmt_float(baseline.mean_wall_clock_time_sec)}"
            + f" | {_fmt_float(challenger.mean_wall_clock_time_sec)}"
            + f" | {_fmt_float(fes)} |"
        )

    lines.append('')
    lines.append(f"## {text['notes']}")
    lines.append(f"- {text['note_1']}")
    lines.append(f"- {text['note_2']}")
    lines.append(f"- {text['note_3']}")
    lines.append(f"- {text['note_4']}")
    lines.append(f"- {text['note_5']}")
    lines.append('')

    if figure_paths:
        lines.append(f"## {text['figures']}")
        for fig in figure_paths:
            rel = fig
            try:
                rel = fig.relative_to(report_path.parent if report_path is not None else Path('.'))
            except ValueError:
                rel = fig
            lines.append(f'- ![]({rel.as_posix()})')

    return '\n'.join(lines)


def write_markdown_report(
    path: Path,
    task_stats: Dict[str, Dict[str, AlgoStats]],
    significance_map: Dict[str, SignificanceResult],
    figure_paths: List[Path],
    config_path: str,
    train_episodes: int,
    q_table_size: int,
    rl_effect: dict,
    training_wall_clock_time_sec: float = 0.0,
    evaluation_wall_clock_time_sec: float = 0.0,
    task_splits: dict | None = None,
    ablation_mode: str = 'rl_mfea_full',
    validation_selection: dict | None = None,
    resolved_config_path: str | None = None,
    config_snapshot_path: str | None = None,
    state_encoder_summary: dict | None = None,
    policy_diagnostics_path: str | None = None,
    language: str = 'zh',
) -> None:
    content = _build_markdown_report(
        language=language,
        task_stats=task_stats,
        significance_map=significance_map,
        figure_paths=figure_paths,
        config_path=config_path,
        train_episodes=train_episodes,
        q_table_size=q_table_size,
        rl_effect=rl_effect,
        training_wall_clock_time_sec=training_wall_clock_time_sec,
        evaluation_wall_clock_time_sec=evaluation_wall_clock_time_sec,
        task_splits=task_splits,
        ablation_mode=ablation_mode,
        validation_selection=validation_selection,
        resolved_config_path=resolved_config_path,
        config_snapshot_path=config_snapshot_path,
        state_encoder_summary=state_encoder_summary,
        policy_diagnostics_path=policy_diagnostics_path,
        report_path=path,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')


def write_dual_markdown_reports(
    output_dir: Path,
    task_stats: Dict[str, Dict[str, AlgoStats]],
    significance_map: Dict[str, SignificanceResult],
    figure_paths: List[Path],
    config_path: str,
    train_episodes: int,
    q_table_size: int,
    rl_effect: dict,
    training_wall_clock_time_sec: float = 0.0,
    evaluation_wall_clock_time_sec: float = 0.0,
    task_splits: dict | None = None,
    ablation_mode: str = 'rl_mfea_full',
    validation_selection: dict | None = None,
    resolved_config_path: str | None = None,
    config_snapshot_path: str | None = None,
    state_encoder_summary: dict | None = None,
    policy_diagnostics_path: str | None = None,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_zh = output_dir / 'report_zh.md'
    report_en = output_dir / 'report_en.md'
    report_default = output_dir / 'report.md'

    common_kwargs = dict(
        task_stats=task_stats,
        significance_map=significance_map,
        figure_paths=figure_paths,
        config_path=config_path,
        train_episodes=train_episodes,
        q_table_size=q_table_size,
        rl_effect=rl_effect,
        training_wall_clock_time_sec=training_wall_clock_time_sec,
        evaluation_wall_clock_time_sec=evaluation_wall_clock_time_sec,
        task_splits=task_splits,
        ablation_mode=ablation_mode,
        validation_selection=validation_selection,
        resolved_config_path=resolved_config_path,
        config_snapshot_path=config_snapshot_path,
        state_encoder_summary=state_encoder_summary,
        policy_diagnostics_path=policy_diagnostics_path,
    )
    write_markdown_report(path=report_zh, language='zh', **common_kwargs)
    write_markdown_report(path=report_en, language='en', **common_kwargs)
    report_default.write_text(report_zh.read_text(encoding='utf-8'), encoding='utf-8')

    return {
        'default': report_default,
        'zh': report_zh,
        'en': report_en,
    }
