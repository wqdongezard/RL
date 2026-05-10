import shutil
import unittest
from pathlib import Path

from src.experiments.runner import ExperimentRunner
from src.utils.config import load_json


class RunnerProtocolCase(unittest.TestCase):
    def _base_config(self, output_dir: str) -> dict:
        return {
            'experiment': {
                'name': 'test_protocol',
                'output_dir': output_dir,
                'task_names': ['g01', 'g02'],
                'seeds': [0],
                'validation_seeds': [0],
                'base_seed': 123,
                'infeasible_penalty': 1_000_000.0,
            },
            'statistics': {
                'bootstrap_resamples': 32,
                'bootstrap_seed': 321,
            },
            'optimizer': {
                'pop_size': 8,
                'generations': 2,
                'elite_fraction': 0.25,
                'constraint_relaxation_quantile': 0.25,
                'constraint_relaxation_ratio': 0.5,
                'constraint_relaxation_power': 2.0,
                'baseline_action': {
                    'label': 'baseline',
                    'F': 0.65,
                    'CR': 0.9,
                    'local_search_prob': 0.1,
                    'local_search_sigma': 0.04,
                },
            },
            'rl': {
                'train_episodes': 0,
                'task_sampling': 'balanced',
                'q_table_file': 'q_table.json',
                'load_existing_q_table': False,
                'include_baseline_action': True,
                'ablation': {
                    'mode': 'rl_mfea_full',
                },
                'model_selection': {
                    'enabled': False,
                    'metric': 'avg_relative_improvement_pct',
                    'interval_episodes': 2,
                    'seeds': [0],
                },
                'q_learning': {
                    'learning_rate': 0.15,
                    'gamma': 0.95,
                    'epsilon': 0.3,
                    'epsilon_min': 0.04,
                    'epsilon_decay': 0.99,
                },
                'state_encoder': {
                    'progress_bins': 4,
                    'feasibility_bins': 3,
                    'improvement_bins': 3,
                    'violation_bins': 3,
                    'violation_log_lower': -12.0,
                    'violation_log_upper': 8.0,
                    'task_meta_features': [],
                },
                'reward_weights': {
                    'improvement': 1.0,
                    'feasibility': 0.4,
                    'violation': 0.3,
                },
                'policy_guidance': {
                    'fallback_on_unseen': True,
                    'min_q_gap': 0.05,
                    'enable_phase_safe_mask': True,
                },
                'action_space': [
                    {
                        'label': 'repair',
                        'F': 0.45,
                        'CR': 0.8,
                        'local_search_prob': 0.2,
                        'local_search_sigma': 0.01,
                    }
                ],
            },
            'logging': {
                'enabled': False,
                'show_training_progress': False,
                'show_evaluation_progress': False,
            },
        }

    def _case_dir(self, case_name: str) -> Path:
        root = Path(__file__).resolve().parent / '_tmp_runner_protocol' / case_name
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(root, ignore_errors=True))
        return root

    def test_legacy_split_resolution(self):
        case_dir = self._case_dir('legacy')
        config = self._base_config(str(case_dir / 'outputs'))
        runner = ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))
        self.assertTrue(runner.task_splits.legacy_shared_tasks)
        self.assertEqual(runner.task_splits.train, ['g01', 'g02'])
        self.assertEqual(runner.task_splits.validation, ['g01', 'g02'])
        self.assertEqual(runner.task_splits.test, ['g01', 'g02'])

    def test_explicit_split_resolution(self):
        case_dir = self._case_dir('explicit')
        config = self._base_config(str(case_dir / 'outputs'))
        config['experiment']['train_task_names'] = ['g01']
        config['experiment']['validation_task_names'] = ['g02']
        config['experiment']['test_task_names'] = ['g03']
        runner = ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))
        self.assertFalse(runner.task_splits.legacy_shared_tasks)
        self.assertEqual(runner.task_splits.train, ['g01'])
        self.assertEqual(runner.task_splits.validation, ['g02'])
        self.assertEqual(runner.task_splits.test, ['g03'])

    def test_overlapping_explicit_splits_raise(self):
        case_dir = self._case_dir('overlap')
        config = self._base_config(str(case_dir / 'outputs'))
        config['experiment']['train_task_names'] = ['g01']
        config['experiment']['validation_task_names'] = ['g01']
        config['experiment']['test_task_names'] = ['g03']
        with self.assertRaises(ValueError):
            ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))

    def test_fixed_action_ablation_and_summary_fields(self):
        case_dir = self._case_dir('fixed_action')
        config = self._base_config(str(case_dir / 'outputs'))
        config['experiment']['task_names'] = ['g01']
        config['rl']['ablation'] = {
            'mode': 'rl_mfea_fixed_action',
            'fixed_action_label': 'repair',
        }
        runner = ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))
        self.assertEqual(runner.rl_ablation.mode, 'rl_mfea_fixed_action')
        self.assertEqual(runner.rl_ablation.fixed_action_index, 1)

        outputs = runner.run(skip_training=True)
        summary = load_json(outputs.summary_json, default={})
        resolved = load_json(outputs.resolved_config_json, default={})

        self.assertEqual(summary['ablation_mode'], 'rl_mfea_fixed_action')
        self.assertIn('task_splits', summary)
        self.assertIn('validation_selection', summary)
        self.assertIn('state_encoder', summary)
        self.assertIn('policy_diagnostics_summary', summary)
        self.assertIn('optimization_enhancements', summary)
        self.assertTrue(summary['optimization_enhancements']['strict_archive_enabled'])
        self.assertTrue(summary['optimization_enhancements']['stable_refine_enabled'])
        self.assertIn('report_files', summary)
        self.assertTrue(Path(summary['report_files']['zh']).exists())
        self.assertTrue(Path(summary['report_files']['en']).exists())
        self.assertIn('config_snapshot', summary)
        self.assertTrue(Path(summary['config_snapshot']).exists())
        self.assertTrue(outputs.config_snapshot_json.exists())
        self.assertEqual(resolved['rl']['ablation']['fixed_action_label'], 'repair')
        self.assertEqual(resolved['experiment']['test_task_names'], ['g01'])
        self.assertTrue(any(action['label'] == 'stable_refine' for action in resolved['rl']['composed_action_space']))

    def test_difficulty_weighted_sampling_is_serialized(self):
        case_dir = self._case_dir('difficulty_weighted')
        config = self._base_config(str(case_dir / 'outputs'))
        config['rl']['task_sampling'] = 'difficulty_weighted'
        config['rl']['task_sampling_config'] = {
            'warmup_cycles': 2,
            'ema_alpha': 0.3,
            'failure_bonus': 2.5,
        }

        runner = ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))
        self.assertEqual(runner.training_task_sampling, 'difficulty_weighted')
        self.assertEqual(runner.task_sampling_config.warmup_cycles, 2)

        outputs = runner.run(skip_training=True)
        resolved = load_json(outputs.resolved_config_json, default={})
        self.assertEqual(resolved['rl']['task_sampling'], 'difficulty_weighted')
        self.assertEqual(resolved['rl']['task_sampling_config']['warmup_cycles'], 2)
        self.assertEqual(resolved['rl']['task_sampling_config']['ema_alpha'], 0.3)

    def test_transfer_guard_is_serialized(self):
        case_dir = self._case_dir('transfer_guard')
        config = self._base_config(str(case_dir / 'outputs'))
        config['rl']['policy_guidance']['negative_transfer_guard'] = True
        config['rl']['policy_guidance']['guard_uncertain_q'] = True
        config['rl']['policy_guidance']['guard_phase_safe_q_gap'] = True
        config['rl']['policy_guidance']['phase_safe_stable_refine_start'] = 0.85

        runner = ExperimentRunner(config=config, config_path=str(case_dir / 'config.yaml'))
        self.assertTrue(runner.rl_optimizer.policy_guidance.negative_transfer_guard)

        outputs = runner.run(skip_training=True)
        summary = load_json(outputs.summary_json, default={})
        resolved = load_json(outputs.resolved_config_json, default={})
        self.assertTrue(summary['optimization_enhancements']['negative_transfer_guard'])
        self.assertTrue(summary['optimization_enhancements']['guard_phase_safe_q_gap'])
        self.assertTrue(resolved['rl']['policy_guidance']['negative_transfer_guard'])
        self.assertEqual(resolved['rl']['policy_guidance']['phase_safe_stable_refine_start'], 0.85)
        self.assertIn('evidence_level', summary['rl_effect'])
        self.assertIn('paper_position', summary['rl_effect'])


if __name__ == '__main__':
    unittest.main()
