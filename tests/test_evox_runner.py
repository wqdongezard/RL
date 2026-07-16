import tempfile
import unittest
from pathlib import Path

from src.utils.config import load_json

from src.experiments.runner import ExperimentRunner


def minimal_config(output_dir: str) -> dict:
    return {
        "experiment": {
            "task_names": ["g06"],
            "seeds": [0],
            "output_dir": output_dir,
        },
        "optimizer": {
            "pop_size": 8,
            "generations": 2,
        },
        "rl": {
            "train_episodes": 0,
            "action_space": [],
        },
        "logging": {"enabled": False},
    }


class EvoXRunnerTest(unittest.TestCase):
    def test_runner_defaults_to_numpy_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ExperimentRunner(minimal_config(directory), str(Path(directory) / "config.yaml"))
        self.assertEqual(runner.optimizer_backend, "numpy")

    def test_runner_rejects_unknown_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            config = minimal_config(directory)
            config["optimizer"]["backend"] = "invalid"
            with self.assertRaisesRegex(ValueError, "optimizer.backend"):
                ExperimentRunner(config, str(Path(directory) / "config.yaml"))

    def test_runner_selects_evox_optimizers(self):
        with tempfile.TemporaryDirectory() as directory:
            config = minimal_config(directory)
            config["optimizer"].update({"backend": "evox", "device": "cpu"})
            runner = ExperimentRunner(config, str(Path(directory) / "config.yaml"))
        self.assertEqual(runner.cde_optimizer.name, "EvoX-CDE")
        self.assertEqual(runner.rl_optimizer.name, "EvoX-RL-CDE")

    def test_evox_run_writes_backend_to_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            config = minimal_config(directory)
            config["optimizer"].update({"backend": "evox", "device": "cpu"})
            outputs = ExperimentRunner(config, str(Path(directory) / "config.yaml")).run()
            summary = load_json(outputs.summary_json)
        self.assertEqual(summary["optimizer_backend"], "evox")


if __name__ == "__main__":
    unittest.main()
