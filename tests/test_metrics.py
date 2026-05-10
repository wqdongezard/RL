import math
import unittest

from src.experiments.metrics import (
    paired_sign_test,
    paired_significance_summary,
    performance_improvement_rate,
    safe_relative_error,
    summarize_algorithm,
    trimmed_mean,
)


class SignTestCase(unittest.TestCase):
    def test_balanced(self):
        result = paired_sign_test([1.0, 2.0, 3.0], [1.0, 1.0, 4.0])
        self.assertEqual(result.wins, 1)
        self.assertEqual(result.losses, 1)
        self.assertEqual(result.ties, 1)

    def test_all_ties(self):
        result = paired_sign_test([1.0, 2.0], [1.0, 2.0])
        self.assertEqual(result.p_value, 1.0)
        self.assertEqual(result.rank_biserial, 0.0)

    def test_performance_improvement_rate(self):
        self.assertAlmostEqual(performance_improvement_rate(10.0, 8.0), 20.0)
        self.assertAlmostEqual(performance_improvement_rate(-10.0, -12.0), 20.0)
        self.assertAlmostEqual(performance_improvement_rate(2e-11, 3e-11), -1e-9)

    def test_near_zero_score_difference_is_tie(self):
        result = paired_sign_test([2e-11, 1.0], [3e-11, 0.999999999])
        self.assertEqual(result.wins, 0)
        self.assertEqual(result.losses, 0)
        self.assertEqual(result.ties, 2)
        self.assertEqual(result.rank_biserial, 0.0)

    def test_trimmed_mean_reduces_outlier_domination(self):
        self.assertAlmostEqual(trimmed_mean([-10.0, 1.0, 2.0, 100.0], trim_ratio=0.25), 1.5)

    def test_safe_relative_error(self):
        self.assertAlmostEqual(safe_relative_error(11.0, 10.0), 0.1)
        self.assertAlmostEqual(safe_relative_error(0.2, 0.0), 0.2)

    def test_summarize_algorithm(self):
        stats = summarize_algorithm(
            [
                {
                    'final_score': 10.0,
                    'best_objective': 5.0,
                    'best_violation': 0.0,
                    'feasible': 1,
                    'final_feasible_rate': 0.6,
                    'relative_error': 0.1,
                    'wall_clock_time_sec': 1.5,
                    'function_evaluations': 100.0,
                },
                {
                    'final_score': 20.0,
                    'best_objective': 9.0,
                    'best_violation': 2.0,
                    'feasible': 0,
                    'final_feasible_rate': 0.2,
                    'relative_error': float('nan'),
                    'wall_clock_time_sec': 2.5,
                    'function_evaluations': 100.0,
                },
            ]
        )
        self.assertAlmostEqual(stats.mean_score, 15.0)
        self.assertAlmostEqual(stats.feasible_run_rate, 0.5)
        self.assertAlmostEqual(stats.mean_final_feasible_rate, 0.4)
        self.assertAlmostEqual(stats.mean_best_violation, 1.0)
        self.assertAlmostEqual(stats.max_best_violation, 2.0)
        self.assertAlmostEqual(stats.mean_objective_when_feasible, 5.0)
        self.assertAlmostEqual(stats.mean_relative_error, 0.1)
        self.assertAlmostEqual(stats.mean_wall_clock_time_sec, 2.0)
        self.assertAlmostEqual(stats.mean_function_evaluations, 100.0)
        self.assertTrue(math.isfinite(stats.score_cv))

    def test_paired_significance_summary_adds_robust_stats(self):
        result = paired_significance_summary(
            [10.0, 12.0, 11.0, 13.0, 9.0],
            [9.0, 11.0, 10.0, 12.0, 8.0],
            bootstrap_resamples=200,
            bootstrap_seed=42,
        )
        self.assertEqual(result.wins, 5)
        self.assertEqual(result.losses, 0)
        self.assertEqual(result.bootstrap_num_resamples, 200)
        self.assertTrue(math.isfinite(result.bootstrap_score_diff_mean))
        self.assertTrue(math.isfinite(result.bootstrap_score_diff_ci_low))
        self.assertTrue(math.isfinite(result.bootstrap_score_diff_ci_high))
        self.assertTrue(math.isfinite(result.bootstrap_pir_ci_low))
        self.assertTrue(math.isfinite(result.bootstrap_pir_ci_high))
        self.assertIn(result.wilcoxon_method, {'scipy_auto', 'scipy_legacy', 'scipy_unavailable', 'all_ties'})


if __name__ == '__main__':
    unittest.main()
