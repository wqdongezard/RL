from __future__ import annotations

import argparse
import json as _json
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
        'base_config': 'configs/cec2006_shared_main.yaml',
        'output_prefix': 'outputs/ablation/cec2006',
        'existing_full_result': 'outputs/CEC2006_Shared_Main_22Tasks_Improve15',
        'task_count': 22,
    },
    'cec2020-rwco': {
        'base_config': 'configs/cec2020_rwco_shared_main.yaml',
        'output_prefix': 'outputs/ablation/cec2020-rwco',
        'existing_full_result': 'outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10',
        'task_count': 17,
    },
}


def _deep_merge(base: dict, overlay: dict) -> dict:
    """递归合并 overlay 到 base（原地修改）。"""
    for key, value in overlay.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def generate_ablation_config(
    base_config_path: Path,
    mode_meta: dict,
    output_config_dir: Path,
    dataset_key: str,
) -> Path:
    """从基础配置生成消融实验配置，返回生成的配置文件路径。"""
    with open(base_config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if mode_meta['add_config'] is not None:
        _deep_merge(config, mode_meta['add_config'])

    # Fix: force absolute output_dir so runner's _resolve_output_dir
    # takes the early absolute-path return, avoiding the bug where it
    # resolves relative to configs/ablation/ instead of the project root.
    config['experiment']['output_dir'] = str(
        PROJECT_ROOT / 'outputs' / 'ablation' / dataset_key / mode_meta['mode'].replace('_', '-')
    )

    config_name = f"{base_config_path.stem}-{mode_meta['mode'].replace('_', '-')}.yaml"
    config_path = output_config_dir / config_name
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    return config_path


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
    summary_dir.mkdir(parents=True, exist_ok=True)
    path = summary_dir / f"progress_{ds_key}.json"
    with open(path, 'w', encoding='utf-8') as f:
        _json.dump(results, f, indent=2, ensure_ascii=False)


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

    print(f"  Running (log: {log_file})...", flush=True)
    start_time = time.time()
    process = None
    try:
        with open(log_file, 'w', encoding='utf-8') as log_fh:
            process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log_fh.write(line)
                log_fh.flush()
                print(f"  {line.rstrip()}", flush=True)
            process.wait(timeout=14400)
            result = subprocess.CompletedProcess(
                args=cmd,
                returncode=process.returncode or 0,
                stdout='',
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
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        if process is not None:
            process.kill()
            process.wait()
        print(f"  [TIMEOUT] after {_fmt_duration(elapsed)}", flush=True)
        return {
            'mode': mode_meta['mode'],
            'dataset': dataset_key,
            'success': False,
            'exit_code': -1,
            'elapsed_sec': elapsed,
            'log_file': str(log_file),
        }
    except KeyboardInterrupt:
        print(f"  [CANCELLED] stopping experiment...", flush=True)
        if process is not None:
            process.kill()
            process.wait()
        raise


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
                    PROJECT_ROOT / ds_meta['existing_full_result'],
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
                PROJECT_ROOT / ds_meta['base_config'],
                mode_meta,
                config_dir,
                ds_key,
            )
            print(f"  Config: {config_path}")

            if args.resume:
                output_prefix = PROJECT_ROOT / 'outputs' / 'ablation' / ds_key
                if output_prefix.exists():
                    found = False
                    for subdir in sorted(output_prefix.iterdir(), reverse=True):
                        if not subdir.is_dir():
                            continue
                        summary_path = subdir / 'summary.json'
                        if not summary_path.exists():
                            continue
                        try:
                            with open(summary_path, 'r', encoding='utf-8') as f:
                                data = _json.load(f)
                            if data.get('ablation_mode') == mode_meta['mode']:
                                found = True
                                print(f"  [RESUME] Found completed: {subdir.name}")
                                break
                        except Exception:
                            continue
                    if found:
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
            _save_progress_summary(all_results, summary_dir, ds_key)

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
    with open(output_summary, 'w', encoding='utf-8') as f:
        _json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {output_summary}")


if __name__ == '__main__':
    main()
