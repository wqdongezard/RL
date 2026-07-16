import unittest

import numpy as np
from evox.core import Algorithm

from src.algorithms.base import CDEAction
from src.algorithms.cde import CDEConfig
from src.benchmarks.registry import build_problem
from src.evox_adapter.cde import EvoXCDEOptimizer


class EvoXCDETest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CDEConfig(pop_size=8, generations=4, elite_fraction=0.25, infeasible_penalty=1_000_000.0)
        self.action = CDEAction("baseline", F=0.6, CR=0.9, local_search_prob=0.1, local_search_sigma=0.02)

    def test_returns_existing_result_contract(self):
        optimizer = EvoXCDEOptimizer(self.config, self.action)
        self.assertIsInstance(optimizer, Algorithm)
        result = optimizer.optimize(build_problem("g06"), seed=7)
        self.assertEqual(result.algorithm, "EvoX-CDE")
        self.assertEqual(len(result.history), 4)
        self.assertEqual(result.best_solution.shape, (2,))
        self.assertTrue(np.isfinite(result.best_eval.objective))

    def test_is_deterministic_for_a_fixed_seed(self):
        first = EvoXCDEOptimizer(self.config, self.action).optimize(build_problem("g06"), seed=9)
        second = EvoXCDEOptimizer(self.config, self.action).optimize(build_problem("g06"), seed=9)
        np.testing.assert_allclose(first.best_solution, second.best_solution)
        self.assertEqual(first.best_eval.feasible, second.best_eval.feasible)

    def test_repair_action_records_repair_attempts(self):
        repair_action = CDEAction(
            "repair", F=0.6, CR=0.9, local_search_prob=0.1, local_search_sigma=0.02,
            repair_prob=1.0, repair_attempts=2, repair_sigma=0.02, repair_blend=0.4,
        )
        result = EvoXCDEOptimizer(self.config, repair_action).optimize(build_problem("g06"), seed=5)
        self.assertGreater(result.history[0].repair_attempt_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
