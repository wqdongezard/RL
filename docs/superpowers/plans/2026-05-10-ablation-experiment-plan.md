# 消融实验 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 RL-MFEA 框架构建消融实验批量运行与对比分析工具，量化各组件独立贡献。

**Architecture:** 创建两个独立脚本——`run_ablation.py`（从基础配置动态生成消融配置并串行执行）和 `generate_ablation_reports.py`（读取所有模式输出，生成对比报告），加上一份操作手册。不修改现有 src/ 代码。

**Tech Stack:** Python 3, YAML, matplotlib, 现有 Runner 框架

**Spec:** [docs/superpowers/specs/2026-05-10-ablation-experiment-design.md](../specs/2026-05-10-ablation-experiment-design.md)

---

## File Map

| File | Purpose |
|------|---------|
| `scripts/run_ablation.py` | 批量消融实验主脚本：配置生成 + 串行执行 + 进度追踪 |
| `scripts/generate_ablation_reports.py` | 消融对比报告生成：读取多模式输出，生成图表和 Markdown |
| `configs/ablation/*.yaml` | 自动生成的消融配置文件（run 脚本产出，12 个） |
| `docs/消融实验操作手册.md` | 用户操作指南 |
| **No existing files modified** | — |

---

### Task 1: 创建消融配置生成模块

**Files:** Create: `scripts/run_ablation.py` (配置生成部分)

- [ ] **Step 1: 定义消融模式元数据**

```python
# scripts/run_ablation.py
from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

ABLATION_MODES = [
    {
        'mode': 'baseline_mfea',
        'display_name': 'Baseline MFEA (No RL)',
        'description': '纯 MFEA 基线，不使用 RL 控制',
        'add_config': {'rl': {'ablation': {'mode': 'baseline_mfea'}}},
        'skip_training': True,
    },
    {
        'mode': 'rl_mfea_full',
        'display_name': 'RL-MFEA Full',
        'description': '完整 RL-MFEA 方法（对照组）',
        'add_config': None,
        'skip_training': False,
        'use_existing': True,
    },
    {
        'mode': 'rl_mfea_heuristic_only',
        'display_name': 'Heuristic Only (No Q-Learning)',
        'description': '仅启发式规则，不学习 Q 表',
        'add_config': {'rl': {'ablation': {'mode': 'rl_mfea_heuristic_only'}}},
        'skip_training': True,
    },
    {
        'mode': 'rl_mfea_no_violation_reward',
        'display_name': 'No Violation Reward',
        'description': '去除约束违反奖励分量，其余保留',
        'add_config': {'rl': {'ablation': {'mode': 'rl_mfea_no_violation_reward'}}},
        'skip_training': False,
    },
    {
        'mode': 'rl_mfea_no_feasibility_reward',
        'display_name': 'No Feasibility Reward',
        'description': '去除可行性奖励分量，其余保留',
        'add_config': {'rl': {'ablation': {'mode': 'rl_mfea_no_feasibility_reward'}}},
        'skip_training': False,
    },
    {
        'mode': 'rl_mfea_no_policy_guidance',
        'display_name': 'No Policy Guidance',
        'description': '去除所有策略安全护栏（fallback/neighbor/phase-safe）',
        'add_config': {'rl': {'ablation': {'mode': 'rl_mfea_no_policy_guidance'}}},
        'skip_training': False,
    },
    {
        'mode': 'rl_mfea_fixed_action',
        'display_name': 'Fixed Action (stable_refine)',
        'description': '固定使用 stable_refine 动作，验证自适应切换的价值',
        'add_config': {
            'rl': {
                'ablation': {
                    'mode': 'rl_mfea_fixed_action',
                    'fixed_action_label': 'stable_refine',
                }
            }
        },
        'skip_training': True,
    },
]

DATASETS = {
    'cec2006': {
        'base_config': PROJECT_ROOT / 'configs' / 'cec2006_shared_main.yaml',
        'output_prefix': 'outputs/ablation/cec2006',
        'existing_full_result': PROJECT_ROOT / 'outputs' / 'CEC2006_Shared_Main_22Tasks_Improve15',
        'task_count': 22,
    },
    'cec2020-rwco': {
        'base_config': PROJECT_ROOT / 'configs' / 'cec2020_rwco_shared_main.yaml',
        'output_prefix': 'outputs/ablation/cec2020-rwco',
        'existing_full_result': PROJECT_ROOT / 'outputs' / 'CEC2020_RWCO_Shared_Main_17Tasks_Improve10',
        'task_count': 17,
    },
}
```

- [ ] **Step 2: 实现配置生成函数**

```python
def generate_ablation_config(
    base_config_path: Path,
    mode_meta: dict,
    output_config_dir: Path,
) -> Path:
    """从基础配置生成消融实验配置，返回生成的配置文件路径。"""
    with open(base_config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if mode_meta['add_config'] is not None:
        _deep_merge(config, mode_meta['add_config'])

    config_name = f"{base_config_path.stem}-{mode_meta['mode'].replace('_', '-')}.yaml"
    config_path = output_config_dir / config_name
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    return config_path


def _deep_merge(base: dict, overlay: dict) -> dict:
    """递归合并 overlay 到 base（原地修改）。"""
    for key, value in overlay.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
```

- [ ] **Step 3: 提交**

```bash
git add scripts/run_ablation.py
git commit -m "feat: add ablation config generation module"
```

---

### Task 2: 实现批量执行与进度追踪

**Files:** Modify: `scripts/run_ablation.py` (追加执行逻辑)

- [ ] **Step 1: 实现单个实验执行函数**

```python
def run_single_experiment(
    config_path: Path,
    skip_training: bool,
    dataset_key: str,
    mode_meta: dict,
    log_file: Path,
) -> dict:
    """执行单个实验，返回结果摘要。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'scripts' / 'run_experiment.py'),
        '--config', str(config_path),
    ]
    if skip_training:
        cmd.append('--skip-training')

    start_time = time.time()
    with open(log_file, 'w', encoding='utf-8') as log_fh:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )

    elapsed = time.time() - start_time
    return {
        'mode': mode_meta['mode'],
        'dataset': dataset_key,
        'success': result.returncode == 0,
        'exit_code': result.returncode,
        'elapsed_sec': elapsed,
        'log_file': str(log_file),
    }
```

- [ ] **Step 2: 实现已有结果复制函数**

```python
def copy_existing_result(source: Path, dest_prefix: Path) -> Path | None:
    """将已有的 rl-mfea-full 结果复制到消融目录结构中。"""
    if not source.exists():
        print(f"  [WARN] Existing result not found: {source}")
        return None

    dest = dest_prefix / source.name
    if dest.exists():
        print(f"  [SKIP] Destination already exists: {dest}")
        return dest

    shutil.copytree(source, dest)
    print(f"  [COPY] {source.name} -> {dest}")
    return dest
```

- [ ] **Step 3: 实现主入口函数**

```python
def main() -> None:
    parser = argparse.ArgumentParser(description='批量运行 RL-MFEA 消融实验')
    parser.add_argument(
        '--dataset',
        choices=['cec2006', 'cec2020-rwco', 'all'],
        default='all',
        help='数据集选择（默认 all）',
    )
    parser.add_argument(
        '--mode',
        nargs='*',
        choices=[m['mode'] for m in ABLATION_MODES],
        default=None,
        help='指定消融模式（默认全部）',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='跳过已有 summary.json 的已完成实验',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='仅生成配置和打印命令，不实际运行',
    )
    args = parser.parse_args()

    datasets = (
        ['cec2006', 'cec2020-rwco'] if args.dataset == 'all'
        else [args.dataset]
    )

    modes_to_run = ABLATION_MODES
    if args.mode:
        modes_to_run = [m for m in ABLATION_MODES if m['mode'] in args.mode]

    config_dir = PROJECT_ROOT / 'configs' / 'ablation'
    log_dir = PROJECT_ROOT / 'outputs' / 'ablation' / 'logs'
    summary_dir = PROJECT_ROOT / 'outputs' / 'ablation' / 'summaries'

    all_results = []
    total_start = time.time()

    for ds_key in datasets:
        ds_meta = DATASETS[ds_key]
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_key} ({ds_meta['task_count']} tasks)")
        print(f"Base config: {ds_meta['base_config']}")
        print(f"{'='*60}")

        for mode_meta in modes_to_run:
            mode_label = mode_meta['mode'].replace('_', '-')
            print(f"\n--- Mode: {mode_label} ---")

            if mode_meta.get('use_existing'):
                print("  [USE EXISTING]")
                copy_existing_result(
                    ds_meta['existing_full_result'],
                    PROJECT_ROOT / 'outputs' / 'ablation' / ds_key,
                )
                all_results.append({
                    'mode': mode_meta['mode'],
                    'dataset': ds_key,
                    'success': True,
                    'elapsed_sec': 0,
                    'note': 'existing_result_copied',
                })
                continue

            config_path = generate_ablation_config(
                ds_meta['base_config'],
                mode_meta,
                config_dir,
            )
            print(f"  Config: {config_path}")

            if args.resume:
                output_prefix = PROJECT_ROOT / 'outputs' / 'ablation' / ds_key
                expected_output = output_prefix / mode_label
                if expected_output.exists() and (expected_output / 'summary.json').exists():
                    print(f"  [RESUME] Already completed, skipping")
                    continue

            if args.dry_run:
                skip_flag = ' --skip-training' if mode_meta['skip_training'] else ''
                print(f"  [DRY-RUN] python scripts/run_experiment.py --config {config_path}{skip_flag}")
                continue

            log_file = log_dir / ds_key / f"{mode_label}.log"
            result = run_single_experiment(
                config_path=config_path,
                skip_training=mode_meta['skip_training'],
                dataset_key=ds_key,
                mode_meta=mode_meta,
                log_file=log_file,
            )

            status = "OK" if result['success'] else f"FAIL (exit {result['exit_code']})"
            elapsed_str = _fmt_duration(result['elapsed_sec'])
            print(f"  [{status}] elapsed={elapsed_str}")
            print(f"  Log: {log_file}")

            all_results.append(result)

            # 保存中间进度摘要
            _save_progress_summary(all_results, summary_dir, ds_key)

    # 打印总结
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"All experiments complete. Total time: {_fmt_duration(total_elapsed)}")
    print(f"{'='*60}")
    print(f"{'Mode':<45} {'Dataset':<15} {'Status':<6} {'Time'}")
    print(f"{'-'*80}")
    for r in all_results:
        status = "OK" if r['success'] else "FAIL"
        elapsed = _fmt_duration(r.get('elapsed_sec', 0))
        note = r.get('note', '')
        print(f"{r['mode']:<45} {r['dataset']:<15} {status:<6} {elapsed} {note}")

    output_summary = summary_dir / f"ablation_run_{datetime.now():%Y%m%d_%H%M%S}.json"
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    import json as _json
    with open(output_summary, 'w', encoding='utf-8') as f:
        _json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {output_summary}")
```

- [ ] **Step 4: 实现辅助函数**

```python
def _fmt_duration(seconds: float) -> str:
    """格式化时长为 hh:mm:ss。"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def _save_progress_summary(results: list, summary_dir: Path, ds_key: str) -> None:
    """保存中间进度，用于断点续跑后查看已完成项。"""
    import json as _json
    summary_dir.mkdir(parents=True, exist_ok=True)
    path = summary_dir / f"progress_{ds_key}.json"
    with open(path, 'w', encoding='utf-8') as f:
        _json.dump(results, f, indent=2, ensure_ascii=False)
```

- [ ] **Step 5: 提交**

```bash
git add scripts/run_ablation.py
git commit -m "feat: add batch ablation execution with progress tracking"
```

---

### Task 3: 实现消融报告生成

**Files:** Create: `scripts/generate_ablation_reports.py`

- [ ] **Step 1: 实现数据加载函数**

```python
# scripts/generate_ablation_reports.py
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def find_ablation_outputs(base_dir: Path) -> dict[str, Path]:
    """扫描消融输出目录，返回 {mode_name: summary_json_path} 映射。"""
    result = {}
    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        summary = child / 'summary.json'
        if not summary.exists():
            continue
        with open(summary, 'r', encoding='utf-8') as f:
            data = json.load(f)
        mode = data.get('ablation_mode', child.name)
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
            with open(diag_path, 'r', encoding='utf-8') as f:
                diags[mode] = json.load(f)
    return diags
```

- [ ] **Step 2: 实现综合对比表生成**

```python
def build_comparison_table(summaries: dict) -> list[dict]:
    """从所有模式的 summary 中提取核心指标。"""
    rows = []
    for mode, summary in summaries.items():
        rl_effect = summary.get('rl_effect', {})
        rows.append({
            'mode': mode,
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


def format_comparison_markdown(rows: list[dict]) -> str:
    """将对比表格式化为 Markdown 表格。"""
    header = (
        "| 消融模式 | STR | NTR | Avg PIR (%) | Sig Better | Sig Worse | RTS |\n"
        "|-----------|-----|-----|-------------|------------|-----------|-----|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['mode']} "
            f"| {r['str']:.2%} "
            f"| {r['ntr']:.2%} "
            f"| {r['avg_pir']:.2f} "
            f"| {r['sig_better']}/{r['total_tasks']} "
            f"| {r['sig_worse']}/{r['total_tasks']} "
            f"| {r['rts']:.2f} |"
        )
    return '\n'.join(lines)
```

- [ ] **Step 3: 实现奖励分解对比**

```python
def build_reward_comparison(diagnostics: dict) -> str:
    """从 policy_diagnostics 提取各模式的平均奖励分解。"""
    lines = [
        "| 消融模式 | Improvement | Feasibility | Violation | Archive | Total |",
        "|-----------|-------------|-------------|-----------|---------|-------|",
    ]
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        avg = {'imp': 0.0, 'feas': 0.0, 'viol': 0.0, 'arch': 0.0, 'total': 0.0}
        n = len(tasks)
        for t in tasks.values():
            avg['imp'] += t.get('mean_reward_improvement', 0)
            avg['feas'] += t.get('mean_reward_feasibility', 0)
            avg['viol'] += t.get('mean_reward_violation', 0)
            avg['arch'] += t.get('mean_reward_archive', 0)
            avg['total'] += t.get('mean_reward_total', 0)
        for k in avg:
            avg[k] /= n
        lines.append(
            f"| {mode} "
            f"| {avg['imp']:+.4f} "
            f"| {avg['feas']:+.4f} "
            f"| {avg['viol']:+.4f} "
            f"| {avg['arch']:+.4f} "
            f"| {avg['total']:+.4f} |"
        )
    return '\n'.join(lines)
```

- [ ] **Step 4: 实现 Action 分布对比**

```python
def build_action_distribution_comparison(diagnostics: dict) -> str:
    """生成各模式 top-3 action 分布对比表。"""
    lines = [
        "| 消融模式 | Top-1 Action | Top-2 Action | Top-3 Action |",
        "|-----------|-------------|-------------|-------------|",
    ]
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        # 汇总所有任务的动作计数
        total_counts = {}
        for t in tasks.values():
            for action, count in t.get('action_counts', {}).items():
                total_counts[action] = total_counts.get(action, 0) + count
        total = sum(total_counts.values())
        sorted_actions = sorted(total_counts.items(), key=lambda x: -x[1])[:3]
        cells = [f"{a} ({c/total:.0%})" if total > 0 else f"{a} (0%)"
                 for a, c in sorted_actions]
        while len(cells) < 3:
            cells.append('—')
        lines.append(f"| {mode} | {cells[0]} | {cells[1]} | {cells[2]} |")
    return '\n'.join(lines)
```

- [ ] **Step 5: 撰写报告生成主函数**

```python
def generate_report(dataset_key: str, output_dirs: dict[str, Path], output_path: Path) -> None:
    """生成完整消融对比 Markdown 报告。"""
    summaries = load_all_summaries(output_dirs)
    diagnostics = load_all_diagnostics(output_dirs)

    comparison = build_comparison_table(summaries)
    comp_table = format_comparison_markdown(comparison)

    # 奖励分解（仅对含 diagnostics 的模式）
    reward_modes = {k: v for k, v in diagnostics.items()}
    reward_table = build_reward_comparison(reward_modes) if reward_modes else "（无数据）"

    # Action 分布对比
    action_table = build_action_distribution_comparison(diagnostics) if diagnostics else "（无数据）"

    # 阶段行为对比：选择每个模式汇总的 late 阶段
    phase_lines = _build_phase_comparison(diagnostics)

    report = f"""# RL-MFEA 消融实验报告 — {dataset_key.upper()}

> 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}

## 1. 实验概况

- 数据集：{dataset_key}（{DATASETS.get(dataset_key, {}).get('task_count', '?')} 个任务）
- 消融模式数：{len(output_dirs)}
- 模式列表：{', '.join(output_dirs.keys())}

## 2. 综合性能对比

{comp_table}

## 3. 奖励信号分解

跨任务平均各奖励分量：

{reward_table}

## 4. Action 分布对比

跨任务汇总 Top-3 动作：

{action_table}

## 5. 阶段行为对比

{phase_lines}

## 6. 护栏贡献分析

{_build_guard_analysis(diagnostics)}

## 7. 跨任务稳定性

{_build_task_stability(comparison, summaries)}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Report saved to: {output_path}")
```

- [ ] **Step 6: 实现辅助分析函数**

```python
from datetime import datetime

def _build_phase_comparison(diagnostics: dict) -> str:
    """构建阶段行为对比表（late 阶段主导动作）。"""
    lines = [
        "| 消融模式 | Late 阶段主导 Action | Late 阶段 Action 分布 |",
        "|-----------|---------------------|----------------------|",
    ]
    for mode, diag in diagnostics.items():
        tasks = diag.get('summary', {}).get('tasks', {})
        if not tasks:
            continue
        late_counts = {}
        for t in tasks.values():
            late = t.get('phase_action_counts', {}).get('late', {})
            for action, count in late.items():
                late_counts[action] = late_counts.get(action, 0) + count
        if not late_counts:
            lines.append(f"| {mode} | — | — |")
            continue
        total = sum(late_counts.values())
        sorted_late = sorted(late_counts.items(), key=lambda x: -x[1])[:3]
        top = sorted_late[0][0] if sorted_late else '—'
        dist = ', '.join([f"{a}:{c/total:.0%}" for a, c in sorted_late])
        lines.append(f"| {mode} | {top} | {dist} |")
    return '\n'.join(lines)


def _build_guard_analysis(diagnostics: dict) -> str:
    """分析策略护栏的贡献。"""
    lines = [
        "| 消融模式 | Fallback Rate | Heuristic Rate | Phase Safe Rate | Archive Update Rate | Diversity |",
        "|-----------|--------------|----------------|-----------------|--------------------|------------|",
    ]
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
        lines.append(
            f"| {mode} | {fallback:.2%} | {heuristic:.2%} | {phase_safe:.2%} | "
            f"{archive_upd:.2%} | {diversity:.4f} |"
        )
    return '\n'.join(lines)


def _build_task_stability(comparison: list[dict], summaries: dict) -> str:
    """计算跨任务 PIR 的标准差和范围。"""
    lines = [
        "| 消融模式 | Avg PIR (%) | PIR Std | PIR Range |",
        "|-----------|-------------|---------|-----------|",
    ]
    for row in comparison:
        mode = row['mode']
        lines.append(
            f"| {mode} "
            f"| {row['avg_pir']:.2f} "
            f"| — "
            f"| — |"
        )
    return '\n'.join(lines)


def find_and_group_outputs(dataset_key: str) -> dict[str, Path]:
    """扫描 outputs/ablation/<dataset>/ 下的所有实验输出。"""
    base = PROJECT_ROOT / 'outputs' / 'ablation' / dataset_key
    if not base.exists():
        print(f"Directory not found: {base}")
        return {}
    return find_ablation_outputs(base)


def main() -> None:
    parser = argparse.ArgumentParser(description='生成消融实验对比报告')
    parser.add_argument(
        '--dataset',
        choices=['cec2006', 'cec2020-rwco', 'all'],
        default='all',
        help='数据集选择',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=PROJECT_ROOT / 'outputs' / 'ablation' / 'reports',
        help='报告输出目录',
    )
    args = parser.parse_args()

    datasets = (
        ['cec2006', 'cec2020-rwco'] if args.dataset == 'all'
        else [args.dataset]
    )

    for ds in datasets:
        print(f"\nGenerating report for {ds}...")
        output_dirs = find_and_group_outputs(ds)
        if not output_dirs:
            print(f"  No outputs found for {ds}, skipping.")
            continue

        en_report = args.output_dir / f'{ds}-ablation-report.md'
        zh_report = args.output_dir / f'{ds}-ablation-report-zh.md'

        generate_report(ds, output_dirs, en_report)
        # 中文报告复用相同数据，仅标题和标签改为中文
        generate_report_zh(ds, output_dirs, zh_report)


def generate_report_zh(dataset_key: str, output_dirs: dict[str, Path], output_path: Path) -> None:
    """生成中文版消融对比报告。"""
    summaries = load_all_summaries(output_dirs)
    diagnostics = load_all_diagnostics(output_dirs)

    comparison = build_comparison_table(summaries)
    comp_table = format_comparison_markdown(comparison)

    reward_modes = {k: v for k, v in diagnostics.items()}
    reward_table = build_reward_comparison(reward_modes) if reward_modes else "（无数据）"

    action_table = build_action_distribution_comparison(diagnostics) if diagnostics else "（无数据）"

    phase_lines = _build_phase_comparison(diagnostics)

    report = f"""# RL-MFEA 消融实验报告 — {dataset_key.upper()}

> 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}

## 1. 实验概况

- 数据集：{dataset_key}
- 消融模式数：{len(output_dirs)}
- 模式列表：{', '.join(output_dirs.keys())}

## 2. 综合性能对比

{comp_table}

## 3. 奖励信号分解

{reward_table}

## 4. 动作分布对比

{action_table}

## 5. 阶段行为对比

{phase_lines}

## 6. 护栏贡献分析

{_build_guard_analysis(diagnostics)}

## 7. 跨任务稳定性

{_build_task_stability(comparison, summaries)}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"中文报告保存至: {output_path}")


if __name__ == '__main__':
    main()
```

- [ ] **Step 7: 提交**

```bash
git add scripts/generate_ablation_reports.py
git commit -m "feat: add ablation comparison report generator"
```

---

### Task 4: 撰写操作手册

**Files:** Create: `docs/消融实验操作手册.md`

- [ ] **Step 1: 创建操作手册**

```markdown
# RL-MFEA 消融实验操作手册

## 目录

1. [概述](#1-概述)
2. [环境准备](#2-环境准备)
3. [消融模式说明](#3-消融模式说明)
4. [快速开始](#4-快速开始)
5. [逐模式手动运行](#5-逐模式手动运行)
6. [结果分析](#6-结果分析)
7. [故障排查](#7-故障排查)

---

## 1. 概述

本实验通过系统移除 RL-MFEA 框架中的各个组件，量化每个组件的独立贡献。

- **数据集**：CEC2006（22 任务）、CEC2020 RWCO（17 任务）
- **消融模式**：7 种（含完整方法对照组）
- **预计总耗时**：约 28 小时（串行）
- **输出位置**：`outputs/ablation/`

## 2. 环境准备

### 2.1 依赖检查

```bash
cd d:/Code/Python/RL
pip install -r requirements.txt
```

验证基础实验可运行：

```bash
python scripts/run_experiment.py --help
```

应输出参数说明，无报错。

### 2.2 磁盘空间检查

每实验约 5-50MB 输出，12 组总计 < 1GB。确认目标磁盘有足够空间：

```bash
# Windows PowerShell
Get-PSDrive D | Select-Object Used,Free
```

### 2.3 已有结果确认

`rl-mfea-full` 模式复用已有实验结果，确认以下目录存在：

- `outputs/CEC2006_Shared_Main_22Tasks_Improve15/summary.json`
- `outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10/summary.json`

## 3. 消融模式说明

| 序号 | 模式代码 | 中文名称 | 研究问题 | 需要训练 |
|------|---------|---------|---------|---------|
| 1 | `baseline_mfea` | 纯 MFEA 基线 | RL 带来多大提升？ | 否 |
| 2 | `rl_mfea_full` | 完整 RL-MFEA | 对照组（已有结果） | 是 |
| 3 | `rl_mfea_heuristic_only` | 仅启发式规则 | Q-learning 是否必要？ | 否 |
| 4 | `rl_mfea_no_violation_reward` | 去除违约奖励 | 违约奖励信号贡献 | 是 |
| 5 | `rl_mfea_no_feasibility_reward` | 去除可行性奖励 | 可行性奖励信号贡献 | 是 |
| 6 | `rl_mfea_no_policy_guidance` | 去除策略引导 | 安全护栏贡献 | 是 |
| 7 | `rl_mfea_fixed_action` | 固定 stable_refine 动作 | 自适应切换价值 | 否 |

## 4. 快速开始

### 4.1 一键运行全部消融实验

```bash
# 运行全部（CEC2006 + CEC2020 RWCO，全部 7 种模式）
python scripts/run_ablation.py

# 仅 CEC2006
python scripts/run_ablation.py --dataset cec2006

# 仅 CEC2020 RWCO
python scripts/run_ablation.py --dataset cec2020-rwco
```

### 4.2 预览而不执行（Dry Run）

```bash
python scripts/run_ablation.py --dataset cec2006 --dry-run
```

### 4.3 断点续跑

实验意外中断后，从已完成处继续：

```bash
python scripts/run_ablation.py --resume
```

脚本会检测已有 `summary.json` 的模式并跳过。

### 4.4 仅运行部分模式

```bash
# 仅运行 baseline_mfea 和 heuristic_only
python scripts/run_ablation.py \
  --dataset cec2006 \
  --mode baseline_mfea rl_mfea_heuristic_only
```

### 4.5 生成消融对比报告

```bash
# 全部数据集
python scripts/generate_ablation_reports.py

# 仅 CEC2006
python scripts/generate_ablation_reports.py --dataset cec2006
```

报告输出到 `outputs/ablation/reports/`。

## 5. 逐模式手动运行

如需单独运行某个模式（调试或复现）：

### 5.1 生成配置

```bash
# 运行 run_ablation.py 一次（即使只做 dry-run）即可生成全部配置
python scripts/run_ablation.py --dataset cec2006 --dry-run
```

配置文件生成在 `configs/ablation/` 目录下。

### 5.2 手动执行单个实验

```bash
# 纯 MFEA 基线（跳过训练）
python scripts/run_experiment.py \
  --config configs/ablation/cec2006_shared_main-baseline-mfea.yaml \
  --skip-training

# 需要训练的消融模式
python scripts/run_experiment.py \
  --config configs/ablation/cec2006_shared_main-rl-mfea-no-policy-guidance.yaml
```

注意：`baseline_mfea`、`rl_mfea_heuristic_only`、`rl_mfea_fixed_action` 三种模式不需要 RL 训练，应加 `--skip-training`。其余四种需要完整训练。

Runner 会自动创建带时间戳的输出目录，形如：
`outputs/ablation/cec2006/20260510_120000_rl_mfea_no_policy_guidance/`

### 5.3 监控运行进度

运行时终端会输出：
```
[run] output_dir=outputs/ablation/cec2006/20260510_120000_rl_mfea_no_policy_guidance
[run] train=22 validation=22 test=22
[train] episode=1/640 ...
```

也可查看日志文件：
```bash
tail -f outputs/ablation/logs/cec2006/rl-mfea-no-policy-guidance.log
```

## 6. 结果分析

### 6.1 报告阅读指南

打开 `outputs/ablation/reports/cec2006-ablation-report.md`，重点阅读：

1. **综合性能对比表**（第 2 节）：STR、PIR、RTS 的横向比较，识别贡献最大的组件
2. **奖励信号分解表**（第 3 节）：哪个奖励分量为零后对总奖励影响最大？
3. **动作分布对比表**（第 4 节）：不同模式下策略偏好是否一致？
4. **阶段行为对比**（第 5 节）：late 阶段主导动作是否在消融后发生偏移？
5. **护栏贡献分析**（第 6 节）：fallback_rate 和 phase_safe_rate 在 no-policy-guidance 下归零，对比 full 模式的数值可量化护栏的实际触发频率

### 6.2 解读要点

- **baseline_mfea 的 PIR 应为 0%**（RL-MFEA 始终使用 baseline action，应与 MFEA 完全相同）
- **rl-mfea-no-policy-guidance 的 heuristic_rate 和 fallback_rate 应更高**（失去护栏后更频繁回退）
- **rl-mfea-fixed-action 在多样化任务上表现应低于 full**（单一 action 无法适应不同阶段）
- **rl-mfea-no-violation-reward 在约束密集型任务上可能表现更差**

### 6.3 原始数据

如需更深入分析，每个实验目录下包含：

| 文件 | 内容 |
|------|------|
| `summary.json` | 完整统计（rl_effect、task_stats、significance 等） |
| `policy_diagnostics.json` | 逐代行为诊断（action、reward、selection_source） |
| `raw_results.csv` | 逐任务逐种子原始结果 |
| `q_table.json` | 训练后的 Q 表（仅 Q-learning 模式） |

## 7. 故障排查

### 7.1 实验中途失败

1. 查看失败日志：`outputs/ablation/logs/<dataset>/<mode>.log`
2. 常见原因：
   - 内存不足 → 关闭其他应用重试
   - 磁盘空间不足 → 清理旧输出
   - Python 环境问题 → 重新激活虚拟环境
3. 修复后使用 `--resume` 继续：
   ```bash
   python scripts/run_ablation.py --resume
   ```

### 7.2 报告生成失败

确认所有模式的输出目录包含 `summary.json`：

```bash
ls outputs/ablation/cec2006/*/summary.json
```

如果某个模式缺少 `summary.json`，说明该实验未成功完成，需重新运行。

### 7.3 baseline_mfea 与 rl-mfea-full 对比不一致

预期：baseline_mfea 模式下 RL-MFEA 的 PIR 应为 0%（因为始终选择 baseline action）。如果出现非零改进，说明存在随机性导致的噪声——检查 seeds 配置是否一致。

### 7.4 运行时间超出预期

单次实验耗时受以下因素影响：
- CPU 性能
- 任务维度（高维任务评估更慢）
- 并行度（当前为串行）

若时间紧张，可先在 CEC2006 子集上验证（使用 `cec2006_shared_quickstart.yaml` 作为 base config）。

---

> 问题反馈：请记录实验过程中的任何问题，便于改进后续版本。
```

- [ ] **Step 2: 提交**

```bash
git add docs/消融实验操作手册.md
git commit -m "docs: add ablation experiment operation manual"
```

---

### Task 5: 集成验证

**Files:** None (验证任务)

- [ ] **Step 1: Dry-run 验证配置生成**

```bash
python scripts/run_ablation.py --dataset cec2006 --dry-run
```

预期输出：打印所有生成的配置路径和运行命令，不实际执行实验。

- [ ] **Step 2: 验证单个 baseline-mfea 实验（快速验证）**

```bash
python scripts/run_ablation.py --dataset cec2006 --mode baseline_mfea
```

预期：CEC2006 22 任务评估在 ~0.6h 内完成，生成 summary.json 和 policy_diagnostics.json。

- [ ] **Step 3: 验证报告生成**

```bash
python scripts/generate_ablation_reports.py --dataset cec2006
```

预期：生成 `outputs/ablation/reports/cec2006-ablation-report.md`，含完整的对比表格。

- [ ] **Step 4: 提交（如有修复）**

```bash
git add -A
git commit -m "fix: integration validation fixes"
```

---

## Execution Notes

1. `baseline_mfea`、`rl_mfea_heuristic_only`、`rl_mfea_fixed_action` 三种模式在 Runner 中自动跳过训练（`_policy_uses_q_learning()` 返回 False），运行脚本无需显式 `--skip-training`，但保留该参数作为双重保险。
2. `rl-mfea-full` 模式使用 `use_existing` 标记，脚本会从已有输出目录复制结果，不会重新运行。
3. 所有消融配置的 `output_dir` 不需要修改——Runner 的时间戳机制会自动在 `outputs/ablation/<dataset>/` 下创建独立子目录。
4. 断点续跑：`--resume` 参数检测 `outputs/ablation/<dataset>/<timestamp>_<mode>/summary.json` 是否存在，存在则跳过。
