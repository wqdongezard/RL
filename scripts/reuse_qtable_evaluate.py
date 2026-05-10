from __future__ import annotations

"""复用已有 Q 表并跳过训练的评估脚本。

使用示例：
1. 复用旧输出目录中的最优 Q 表，按原配置重新评估
   E:\DevelperKits\miniconda3\envs\rlmato\python.exe scripts\reuse_qtable_evaluate.py ^
     --source-output-dir outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10 ^
     --q-table best

2. 复用旧输出目录中的 Q 表，但用新的配置评估未知任务
   E:\DevelperKits\miniconda3\envs\rlmato\python.exe scripts\reuse_qtable_evaluate.py ^
     --source-output-dir outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10 ^
     --q-table best ^
     --config configs/cec2020_rwco_split_main.yaml

3. 显式指定某个 Q 表文件，并指定新的输出父目录
   E:\DevelperKits\miniconda3\envs\rlmato\python.exe scripts\reuse_qtable_evaluate.py ^
     --source-output-dir outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10 ^
     --q-table-path outputs/CEC2020_RWCO_Shared_Main_17Tasks_Improve10/q_table.json ^
     --config configs/cec2020_rwco_split_main.yaml ^
     --output-root outputs

参数说明：
- --source-output-dir: 旧实验输出目录，至少要包含 Q 表文件
- --config: 新配置文件；指定后可把已有策略迁移到未知任务集
- --q-table: 选择加载 best/final/auto
- --q-table-path: 手工指定 Q 表 JSON，优先级高于 --q-table
- --output-root: 新输出目录的父目录
"""

import argparse
import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.runner import ExperimentRunner
from src.utils.config import load_config, load_json, save_json, resolve_config_path


def _resolve_source_dir(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _normalize_shared_split(config: dict, source_dir: Path) -> dict:
    normalized = copy.deepcopy(config)
    exp = normalized.setdefault('experiment', {})

    summary = load_json(source_dir / 'summary.json', default={})
    task_splits = summary.get('task_splits', {}) if isinstance(summary, dict) else {}
    legacy_shared_tasks = bool(task_splits.get('legacy_shared_tasks', False))

    if not legacy_shared_tasks:
        return normalized

    shared_tasks = exp.get('task_names') or task_splits.get('test') or task_splits.get('train') or []
    exp['task_names'] = list(shared_tasks)
    exp['train_task_names'] = []
    exp['validation_task_names'] = []
    exp['test_task_names'] = []
    return normalized


def _resolve_q_table_path(source_dir: Path, choice: str, explicit_path: str | None) -> Path:
    if explicit_path:
        q_path = Path(explicit_path)
        if not q_path.is_absolute():
            q_path = (PROJECT_ROOT / q_path).resolve()
        return q_path

    if choice == 'best':
        return source_dir / 'best_validation_q_table.json'
    if choice == 'final':
        return source_dir / 'q_table.json'

    best_path = source_dir / 'best_validation_q_table.json'
    if best_path.exists():
        return best_path
    return source_dir / 'q_table.json'


def _load_runtime_config(source_dir: Path, override_config: str | None) -> tuple[dict, Path]:
    if override_config:
        config_path = resolve_config_path(override_config)
        config = load_config(config_path)
        return config, config_path

    resolved_config_path = source_dir / 'resolved_config.json'
    if not resolved_config_path.exists():
        raise FileNotFoundError(f'未找到 resolved_config.json: {resolved_config_path}')
    config = load_json(resolved_config_path, default={})
    if not isinstance(config, dict):
        raise ValueError(f'配置文件内容无效: {resolved_config_path}')
    return config, resolved_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description='复用已有 Q 表，跳过训练，仅重新评估并生成新报告')
    parser.add_argument(
        '--source-output-dir',
        required=True,
        help='已有实验输出目录，需包含 Q 表文件；未指定 --config 时还需包含 resolved_config.json',
    )
    parser.add_argument(
        '--config',
        default='',
        help='新的 YAML/JSON 配置路径。指定后，将使用该配置中的任务集评估未知任务',
    )
    parser.add_argument(
        '--q-table',
        choices=['auto', 'best', 'final'],
        default='auto',
        help='Q 表来源：auto 优先 best_validation_q_table.json，否则回退 q_table.json',
    )
    parser.add_argument(
        '--q-table-path',
        default='',
        help='显式指定 Q 表 JSON 路径；指定后会覆盖 --q-table 选择',
    )
    parser.add_argument(
        '--output-root',
        default='',
        help='新输出目录的父目录；默认沿用新配置中的 experiment.output_dir，未指定 --config 时默认为旧输出目录的父目录',
    )
    args = parser.parse_args()

    source_dir = _resolve_source_dir(args.source_output_dir)
    config, config_path = _load_runtime_config(source_dir, args.config or None)
    config = _normalize_shared_split(config, source_dir)

    exp = config.setdefault('experiment', {})
    if args.output_root:
        output_root = Path(args.output_root)
        if not output_root.is_absolute():
            output_root = (PROJECT_ROOT / output_root).resolve()
        exp['output_dir'] = str(output_root)
    elif not args.config:
        exp['output_dir'] = str(source_dir.parent)

    q_table_path = _resolve_q_table_path(
        source_dir=source_dir,
        choice=args.q_table,
        explicit_path=args.q_table_path or None,
    )
    if not q_table_path.exists():
        raise FileNotFoundError(f'未找到 Q 表文件: {q_table_path}')

    payload = load_json(q_table_path, default={})
    if not isinstance(payload, dict) or 'action_size' not in payload:
        raise ValueError(f'Q 表内容无效: {q_table_path}')

    runner = ExperimentRunner(config=config, config_path=str(config_path))
    runner._restore_agent(payload)
    outputs = runner.run(skip_training=True)

    metadata = {
        'source_output_dir': str(source_dir),
        'runtime_config': str(config_path),
        'loaded_q_table': str(q_table_path),
        'generated_output_dir': str(outputs.report_md.parent),
        'mode': 'skip_training_evaluation_only',
    }
    save_json(Path(outputs.report_md.parent) / 'reuse_qtable_eval_metadata.json', metadata)

    print('评估完成。')
    print(f'来源输出目录: {source_dir}')
    print(f'运行配置: {config_path}')
    print(f'加载 Q 表: {q_table_path}')
    print(f'新输出目录: {outputs.report_md.parent}')
    print(f'汇总结果: {outputs.summary_json}')
    print(f'中文报告: {outputs.report_zh_md}')
    print(f'元信息: {Path(outputs.report_md.parent) / "reuse_qtable_eval_metadata.json"}')


if __name__ == '__main__':
    main()
