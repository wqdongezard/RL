from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.runner import ExperimentRunner
from src.utils.config import load_config, resolve_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="仅训练 RL 控制器（不执行完整评估）")
    parser.add_argument(
        "--config",
        default="configs/cec2006_split_fixed_action_repair.yaml",
        help="配置文件路径",
    )
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    runner = ExperimentRunner(config=config, config_path=str(config_path))
    runner.train_rl()

    print("RL 训练完成。")
    print(f"Q表文件: {runner.q_table_path}")


if __name__ == "__main__":
    main()
