from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.runner import ExperimentRunner
from src.utils.config import load_config, load_json, resolve_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description='运行 MFEA 与 RL-MFEA 多任务对比实验')
    parser.add_argument(
        '--config',
        default='configs/cec2006_split_main.yaml',
        help='YAML/JSON 配置文件路径',
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='跳过 RL 训练，仅用现有 Q 表评估',
    )
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    runner = ExperimentRunner(config=config, config_path=str(config_path))
    outputs = runner.run(skip_training=args.skip_training)

    summary = load_json(outputs.summary_json, default={})
    rl_effect = summary.get('rl_effect', {}) if isinstance(summary, dict) else {}

    print('实验完成。')
    print(f'输出目录: {outputs.report_md.parent}')
    print(f'原始结果: {outputs.raw_csv}')
    print(f'汇总结果: {outputs.summary_json}')
    print(f'默认报告: {outputs.report_md}')
    print(f'中文报告: {outputs.report_zh_md}')
    print(f'英文报告: {outputs.report_en_md}')
    print(f'Q表文件: {outputs.q_table_json}')
    print(f'解析配置: {outputs.resolved_config_json}')
    if outputs.diagnostics_json is not None:
        print(f'策略诊断: {outputs.diagnostics_json}')

    print('\nRL作用简报：')
    print('- 改进任务数: ' + f"{rl_effect.get('improved_tasks', 0)}/{rl_effect.get('total_tasks', 0)}")
    print('- 显著更优任务数: ' + f"{rl_effect.get('significant_better_tasks', 0)}")
    print('- 平均相对改进: ' + f"{rl_effect.get('avg_relative_improvement_pct', 0.0):.3f}%")
    print('- 最差任务改进: ' + f"{rl_effect.get('worst_relative_improvement_pct', 0.0):.3f}%")
    print('- 稳健迁移分数: ' + f"{rl_effect.get('robust_transfer_score', 0.0):.3f}")
    print('- 结论: ' + str(rl_effect.get('conclusion', '暂无结论')))


if __name__ == '__main__':
    main()
