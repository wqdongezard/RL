import unittest

from src.rl.state_encoder import StateEncoder


class DummyProblem:
    def task_metadata(self):
        return {
            'dim': 12,
            'num_ineq_constraints': 4,
            'num_eq_constraints': 2,
            'eq_ratio': 2.0 / 6.0,
            'max_variable_scale_log10': 5.5,
        }


class StateEncoderCase(unittest.TestCase):
    def test_default_encoding_stays_compact(self):
        encoder = StateEncoder(
            progress_bins=6,
            feasibility_bins=4,
            improvement_bins=5,
            violation_bins=6,
            violation_log_lower=-12.0,
            violation_log_upper=8.0,
        )
        state = encoder.encode(
            progress=0.5,
            feasibility_rate=0.25,
            improvement=0.1,
            violation=1e-3,
        )
        self.assertEqual(len(state.split('|')), 4)
        self.assertEqual(encoder.build_task_metadata(DummyProblem()), {})
        self.assertEqual(encoder.describe()['task_meta_features'], [])

    def test_task_meta_features_expand_state_space(self):
        encoder = StateEncoder(
            progress_bins=6,
            feasibility_bins=4,
            improvement_bins=5,
            violation_bins=6,
            task_meta_features=('dim', 'ineq_count', 'eq_count', 'eq_ratio', 'scale'),
            dim_bins=3,
            constraint_count_bins=4,
            eq_ratio_bins=5,
            scale_bins=6,
        )
        meta = encoder.build_task_metadata(DummyProblem())
        state = encoder.encode(
            progress=0.5,
            feasibility_rate=0.25,
            improvement=0.1,
            violation=1e-3,
            task_metadata=meta,
        )
        parts = state.split('|')
        self.assertEqual(len(parts), 9)
        self.assertTrue(any(part.startswith('d') for part in parts))
        self.assertTrue(any(part.startswith('ic') for part in parts))
        self.assertTrue(any(part.startswith('ec') for part in parts))
        self.assertTrue(any(part.startswith('er') for part in parts))
        self.assertTrue(any(part.startswith('s') for part in parts))
        summary = encoder.describe()
        self.assertEqual(summary['task_meta_features'], ['dim', 'ineq_count', 'eq_count', 'eq_ratio', 'scale'])
        self.assertGreater(summary['approx_state_space_size'], 6 * 4 * 5 * 6)

    def test_extended_search_features_are_optional_bins(self):
        encoder = StateEncoder(
            progress_bins=4,
            feasibility_bins=3,
            improvement_bins=3,
            violation_bins=3,
            action_success_bins=2,
            diversity_bins=2,
            archive_improvement_bins=2,
            tolerance_bins=2,
        )
        state = encoder.encode(
            progress=0.5,
            feasibility_rate=0.25,
            improvement=0.1,
            violation=1e-3,
            action_success_rate=0.6,
            population_diversity=0.1,
            archive_improvement=0.2,
            tolerance_ratio=0.5,
        )
        parts = state.split('|')
        self.assertTrue(any(part.startswith('as') for part in parts))
        self.assertTrue(any(part.startswith('pd') for part in parts))
        self.assertTrue(any(part.startswith('ar') for part in parts))
        self.assertTrue(any(part.startswith('tol') for part in parts))
        summary = encoder.describe()
        self.assertEqual(summary['action_success_bins'], 2)
        self.assertEqual(summary['diversity_bins'], 2)


if __name__ == '__main__':
    unittest.main()
