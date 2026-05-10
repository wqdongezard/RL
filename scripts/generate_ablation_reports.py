# scripts/generate_ablation_reports.py
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_LABELS = {
    'cec2006': 'CEC2006',
    'cec2020-rwco': 'CEC2020 RWCO',
}

MODE_LABELS_ZH = {
    'baseline_mfea': '纯 MFEA 基线',
    'rl_mfea_full': '完整 RL-MFEA',
    'rl_mfea_heuristic_only': '仅启发式规则',
    'rl_mfea_no_violation_reward': '去除违约奖励',
    'rl_mfea_no_feasibility_reward': '去除可行性奖励',
    'rl_mfea_no_policy_guidance': '去除策略引导',
    'rl_mfea_fixed_action': '固定动作 (stable_refine)',
}


def find_ablation_outputs(base_dir: Path) -> dict[str, Path]:
    """扫描消融输出目录，返回 {mode_name: output_dir_path} 映射。"""
    result = {}
    if not base_dir.exists():
        return result
    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        summary = child / 'summary.json'
        if not summary.exists():
            continue
        try:
            with open(summary, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        mode = data.get('ablation_mode', '')
        if mode:
            result[mode] = child
    return result


def load_all_summaries(output_dirs: dict[str, Path]) -> dict:
    """加载所有消融模式的 summary.json。"""
    summaries = {}
    for mode, dir_path in output_dirs.items():
        with open(dir_path / 'summary.json', 'r', encoding='utf-8') as f:
            summaries[mode] = json.load(f)
    return summaries


def load_all_diagnostics(output_dirs: dict[str, Path]) -> dict:
    """加载所有消融模式的 policy_diagnostics.json。"""
    diags = {}
    for mode, dir_path in output_dirs.items():
        diag_path = dir_path / 'policy_diagnostics.json'
        if diag_path.exists():
            try:
                with open(diag_path, 'r', encoding='utf-8') as f:
                    diags[mode] = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
    return diags


def build_comparison_table(summaries: dict) -> list[dict]:
    """从所有模式的 summary 中提取核心指标。"""
    rows = []
    for mode, summary in summaries.items():
        rl_effect = summary.get('rl_effect', {})
        rows.append({
            'mode': mode,
            'display': MODE_LABELS_ZH.get(mode, mode),
            'improved_tasks': rl_effect.get('improved_tasks', 0),
            'worse_tasks': rl_effect.get('worse_tasks', 0),
            'neutral_tasks': rl_effect.get('neutral_tasks', 0),
            'total_tasks': rl_effect.get('total_tasks', 0),
            'str': rl_effect.get('successful_transfer_rate', 0),
            'ntr': rl_effect.get('negative_transfer_rate', 0),
            'te_pct': rl_effect.get('transfer_efficiency_pct', 0),
            'avg_pir': rl_effect.get('avg_relative_improvement_pct', 0),
            'worst_pir': rl_effect.get('worst_relative_improvement_pct', 0),
            'sig_better': rl_effect.get('significant_better_tasks', 0),
            'sig_worse': rl_effect.get('significant_worse_tasks', 0),
            'rts': rl_effect.get('robust_transfer_score', 0),
            'train_time_sec': summary.get('training_wall_clock_time_sec', 0),
            'eval_time_sec': summary.get('evaluation_wall_clock_time_sec', 0),
        })
    return rows


def build_reward_comparison(diagnostics: dict) -> list[dict]:
    """从 policy_diagnostics 提取各模式的平均奖励分解。"""
    rows = []
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        n = len(tasks)
        avg = {'imp': 0.0, 'feas': 0.0, 'viol': 0.0, 'arch': 0.0, 'total': 0.0}
        for t in tasks.values():
            avg['imp'] += t.get('mean_reward_improvement', 0)
            avg['feas'] += t.get('mean_reward_feasibility', 0)
            avg['viol'] += t.get('mean_reward_violation', 0)
            avg['arch'] += t.get('mean_reward_archive', 0)
            avg['total'] += t.get('mean_reward_total', 0)
        for k in avg:
            avg[k] /= n
        rows.append({
            'mode': mode,
            'display': MODE_LABELS_ZH.get(mode, mode),
            'imp': avg['imp'],
            'feas': avg['feas'],
            'viol': avg['viol'],
            'arch': avg['arch'],
            'total': avg['total'],
        })
    return rows


def build_action_distribution_comparison(diagnostics: dict) -> list[dict]:
    """生成各模式 top-3 action 对比。"""
    rows = []
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        total_counts = {}
        for t in tasks.values():
            for action, count in t.get('action_counts', {}).items():
                total_counts[action] = total_counts.get(action, 0) + count
        total = sum(total_counts.values())
        sorted_actions = sorted(total_counts.items(), key=lambda x: -x[1])
        row = {'mode': mode, 'display': MODE_LABELS_ZH.get(mode, mode), 'actions': []}
        for action, count in sorted_actions[:3]:
            pct = count / total if total > 0 else 0
            row['actions'].append({'name': action, 'pct': pct, 'count': count})
        rows.append(row)
    return rows


def build_phase_comparison(diagnostics: dict) -> list[dict]:
    """构建阶段行为对比（late 阶段主导动作）。"""
    rows = []
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        late_counts = {}
        for t in tasks.values():
            late = t.get('phase_action_counts', {}).get('late', {})
            for action, count in late.items():
                late_counts[action] = late_counts.get(action, 0) + count
        total = sum(late_counts.values())
        sorted_late = sorted(late_counts.items(), key=lambda x: -x[1])[:3]
        row = {'mode': mode, 'display': MODE_LABELS_ZH.get(mode, mode), 'actions': []}
        for action, count in sorted_late:
            pct = count / total if total > 0 else 0
            row['actions'].append({'name': action, 'pct': pct})
        rows.append(row)
    return rows


def build_guard_analysis(diagnostics: dict) -> list[dict]:
    """分析策略护栏的贡献。"""
    rows = []
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        n = len(tasks)
        fallback = sum(t.get('fallback_rate', 0) for t in tasks.values()) / n
        heuristic = sum(t.get('heuristic_rate', 0) for t in tasks.values()) / n
        phase_safe = sum(t.get('phase_safe_rate', 0) for t in tasks.values()) / n
        archive_upd = sum(t.get('archive_update_rate', 0) for t in tasks.values()) / n
        diversity = sum(t.get('mean_population_diversity', 0) for t in tasks.values()) / n
        rows.append({
            'mode': mode,
            'display': MODE_LABELS_ZH.get(mode, mode),
            'fallback_rate': fallback,
            'heuristic_rate': heuristic,
            'phase_safe_rate': phase_safe,
            'archive_update_rate': archive_upd,
            'diversity': diversity,
        })
    return rows


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m}m"


def generate_report(
    dataset_key: str,
    output_dirs: dict[str, Path],
    output_path: Path,
    lang: str = 'en',
) -> None:
    """生成完整消融对比 Markdown 报告。"""
    summaries = load_all_summaries(output_dirs)
    diagnostics = load_all_diagnostics(output_dirs)

    comparison = build_comparison_table(summaries)
    reward_rows = build_reward_comparison(diagnostics)
    action_rows = build_action_distribution_comparison(diagnostics)
    phase_rows = build_phase_comparison(diagnostics)
    guard_rows = build_guard_analysis(diagnostics)

    ds_label = DATASET_LABELS.get(dataset_key, dataset_key)

    if lang == 'zh':
        report = _build_report_zh(ds_label, output_dirs, comparison, reward_rows, action_rows, phase_rows, guard_rows)
    else:
        report = _build_report_en(ds_label, output_dirs, comparison, reward_rows, action_rows, phase_rows, guard_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Report saved to: {output_path}")


def _build_report_en(ds_label, output_dirs, comparison, reward_rows, action_rows, phase_rows, guard_rows):
    lines = [
        f"# RL-MFEA Ablation Study — {ds_label}",
        "",
        f"> Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 1. Experiment Overview",
        "",
        f"- Dataset: {ds_label}",
        f"- Ablation modes: {len(output_dirs)}",
        f"- Mode list: {', '.join(output_dirs.keys())}",
        "",
        "## 2. Comprehensive Performance Comparison",
        "",
        "| Ablation Mode | STR | NTR | Avg PIR (%) | Sig Better | Sig Worse | RTS |",
        "|---------------|-----|-----|-------------|------------|-----------|-----|",
    ]
    for r in comparison:
        lines.append(
            f"| {r['mode']} | {r['str']:.2%} | {r['ntr']:.2%} | {r['avg_pir']:.2f} | "
            f"{r['sig_better']}/{r['total_tasks']} | {r['sig_worse']}/{r['total_tasks']} | {r['rts']:.2f} |"
        )

    lines += [
        "",
        "## 3. Reward Signal Decomposition",
        "",
        "Cross-task average reward components:",
        "",
        "| Ablation Mode | Improvement | Feasibility | Violation | Archive | Total |",
        "|---------------|-------------|-------------|-----------|---------|-------|",
    ]
    for r in reward_rows:
        lines.append(
            f"| {r['mode']} | {r['imp']:+.4f} | {r['feas']:+.4f} | "
            f"{r['viol']:+.4f} | {r['arch']:+.4f} | {r['total']:+.4f} |"
        )

    lines += [
        "",
        "## 4. Action Distribution Comparison",
        "",
        "Cross-task aggregated top-3 actions:",
        "",
        "| Ablation Mode | Top-1 Action | Top-2 Action | Top-3 Action |",
        "|---------------|-------------|-------------|-------------|",
    ]
    for r in action_rows:
        cells = []
        for a in r['actions']:
            cells.append(f"{a['name']} ({a['pct']:.0%})")
        while len(cells) < 3:
            cells.append('—')
        lines.append(f"| {r['mode']} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += [
        "",
        "## 5. Phase Behavior Comparison",
        "",
        "Late-phase dominant actions:",
        "",
        "| Ablation Mode | Late-Phase Top Actions |",
        "|---------------|----------------------|",
    ]
    for r in phase_rows:
        dist = ', '.join([f"{a['name']}:{a['pct']:.0%}" for a in r['actions']])
        lines.append(f"| {r['mode']} | {dist} |")

    lines += [
        "",
        "## 6. Guard Mechanism Contribution Analysis",
        "",
        "| Ablation Mode | Fallback Rate | Heuristic Rate | Phase Safe Rate | Archive Update | Diversity |",
        "|---------------|--------------|----------------|-----------------|----------------|-----------|",
    ]
    for r in guard_rows:
        lines.append(
            f"| {r['mode']} | {r['fallback_rate']:.2%} | {r['heuristic_rate']:.2%} | "
            f"{r['phase_safe_rate']:.2%} | {r['archive_update_rate']:.2%} | {r['diversity']:.4f} |"
        )

    return '\n'.join(lines)


def _build_report_zh(ds_label, output_dirs, comparison, reward_rows, action_rows, phase_rows, guard_rows):
    lines = [
        f"# RL-MFEA 消融实验报告 — {ds_label}",
        "",
        f"> 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 1. 实验概况",
        "",
        f"- 数据集：{ds_label}",
        f"- 消融模式数：{len(output_dirs)}",
        f"- 模式列表：{', '.join(output_dirs.keys())}",
        "",
        "## 2. 综合性能对比",
        "",
        "| 消融模式 | STR | NTR | 平均 PIR (%) | 显著更优 | 显著更差 | RTS |",
        "|-----------|-----|-----|-------------|---------|---------|-----|",
    ]
    for r in comparison:
        lines.append(
            f"| {r['display']} | {r['str']:.2%} | {r['ntr']:.2%} | {r['avg_pir']:.2f} | "
            f"{r['sig_better']}/{r['total_tasks']} | {r['sig_worse']}/{r['total_tasks']} | {r['rts']:.2f} |"
        )

    lines += [
        "",
        "## 3. 奖励信号分解",
        "",
        "跨任务平均各奖励分量：",
        "",
        "| 消融模式 | 改进 (Imp) | 可行性 (Feas) | 违约 (Viol) | 档案 (Archive) | 总计 |",
        "|-----------|-----------|--------------|------------|---------------|------|",
    ]
    for r in reward_rows:
        lines.append(
            f"| {r['display']} | {r['imp']:+.4f} | {r['feas']:+.4f} | "
            f"{r['viol']:+.4f} | {r['arch']:+.4f} | {r['total']:+.4f} |"
        )

    lines += [
        "",
        "## 4. 动作分布对比",
        "",
        "跨任务汇总 Top-3 动作：",
        "",
        "| 消融模式 | Top-1 动作 | Top-2 动作 | Top-3 动作 |",
        "|-----------|-----------|-----------|-----------|",
    ]
    for r in action_rows:
        cells = []
        for a in r['actions']:
            cells.append(f"{a['name']} ({a['pct']:.0%})")
        while len(cells) < 3:
            cells.append('—')
        lines.append(f"| {r['display']} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += [
        "",
        "## 5. 阶段行为对比",
        "",
        "后期（Late）阶段主导动作：",
        "",
        "| 消融模式 | Late 阶段 Top 动作 |",
        "|-----------|-------------------|",
    ]
    for r in phase_rows:
        dist = ', '.join([f"{a['name']}:{a['pct']:.0%}" for a in r['actions']])
        lines.append(f"| {r['display']} | {dist} |")

    lines += [
        "",
        "## 6. 护栏贡献分析",
        "",
        "| 消融模式 | 回退率 | 启发式率 | 阶段安全率 | 档案更新率 | 多样性 |",
        "|-----------|--------|---------|-----------|-----------|--------|",
    ]
    for r in guard_rows:
        lines.append(
            f"| {r['display']} | {r['fallback_rate']:.2%} | {r['heuristic_rate']:.2%} | "
            f"{r['phase_safe_rate']:.2%} | {r['archive_update_rate']:.2%} | {r['diversity']:.4f} |"
        )

    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='生成消融实验对比报告')
    parser.add_argument(
        '--dataset',
        choices=['cec2006', 'cec2020-rwco', 'all'],
        default='all',
        help='数据集选择（默认 all）',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=PROJECT_ROOT / 'outputs' / 'ablation' / 'reports',
        help='报告输出目录',
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=None,
        help='自定义输入目录（默认 outputs/ablation/<dataset>/）',
    )
    args = parser.parse_args()

    datasets = (
        ['cec2006', 'cec2020-rwco'] if args.dataset == 'all'
        else [args.dataset]
    )

    for ds in datasets:
        base_dir = args.input_dir or (PROJECT_ROOT / 'outputs' / 'ablation' / ds)
        print(f"\nScanning {base_dir}...")
        output_dirs = find_ablation_outputs(base_dir)
        if not output_dirs:
            print(f"  No outputs found for {ds}, skipping.")
            continue

        print(f"  Found {len(output_dirs)} modes: {', '.join(output_dirs.keys())}")

        en_report = args.output_dir / f'{ds}-ablation-report.md'
        zh_report = args.output_dir / f'{ds}-ablation-report-zh.md'

        generate_report(ds, output_dirs, en_report, lang='en')
        generate_report(ds, output_dirs, zh_report, lang='zh')

    print(f"\nAll reports saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
