import unittest

import numpy as np

from src.algorithms.base import ConstraintComparator, MFEAAction
from src.algorithms.mfea import (
    _repair_candidate,
    estimate_initial_constraint_tolerance,
    scheduled_constraint_tolerance,
    update_strict_archive,
)
from src.core.problem import ConstrainedProblem
from src.core.types import Evaluation


class EqualityRepairProblem(ConstrainedProblem):
    def __init__(self) -> None:
        lower = np.zeros(2, dtype=float)
        upper = np.ones(2, dtype=float)
        super().__init__('eq_repair', 2, lower, upper)

    def objective(self, x: np.ndarray) -> float:
        return float(np.sum(x**2))

    def inequality_constraints(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(0, dtype=float)

    def equality_constraints(self, x: np.ndarray) -> np.ndarray:
        return np.array([x[0] + x[1] - 1.0], dtype=float)


class ConstraintHandlingTest(unittest.TestCase):
    def test_relaxed_constraint_comparison_allows_near_feasible_tradeoff(self):
        near_feasible = Evaluation(objective=1.0, violation=1e-4, feasible=False)
        feasible_but_worse = Evaluation(objective=2.0, violation=0.0, feasible=True)

        self.assertFalse(ConstraintComparator.better(near_feasible, feasible_but_worse))
        self.assertTrue(
            ConstraintComparator.better(
                near_feasible,
                feasible_but_worse,
                violation_tolerance=1e-3,
            )
        )

    def test_constraint_tolerance_decays_to_zero(self):
        evals = [
            Evaluation(objective=0.0, violation=0.0, feasible=True),
            Evaluation(objective=0.0, violation=0.2, feasible=False),
            Evaluation(objective=0.0, violation=0.8, feasible=False),
            Evaluation(objective=0.0, violation=1.6, feasible=False),
        ]

        initial_tolerance = estimate_initial_constraint_tolerance(evals, quantile=0.25)
        self.assertGreater(initial_tolerance, 0.0)
        self.assertGreater(
            scheduled_constraint_tolerance(
                initial_tolerance=initial_tolerance,
                generation_index=0,
                total_generations=100,
                relaxation_ratio=0.5,
                power=2.0,
            ),
            0.0,
        )
        self.assertEqual(
            scheduled_constraint_tolerance(
                initial_tolerance=initial_tolerance,
                generation_index=50,
                total_generations=100,
                relaxation_ratio=0.5,
                power=2.0,
            ),
            0.0,
        )

    def test_strict_archive_keeps_feasible_solution_over_relaxed_candidate(self):
        population = np.array([[0.0], [1.0]])
        evals = [
            Evaluation(objective=2.0, violation=0.0, feasible=True),
            Evaluation(objective=1.0, violation=1e-4, feasible=False),
        ]

        solution, ev, updated = update_strict_archive(population, evals)

        self.assertTrue(updated)
        self.assertTrue(ev.feasible)
        self.assertEqual(ev.objective, 2.0)
        self.assertTrue(np.array_equal(solution, np.array([0.0])))

    def test_directional_repair_reduces_equality_violation(self):
        problem = EqualityRepairProblem()
        trial = np.array([0.95, 0.90], dtype=float)
        elite = np.array([0.55, 0.45], dtype=float)
        action = MFEAAction(
            label='repair',
            F=0.5,
            CR=0.9,
            local_search_prob=0.1,
            local_search_sigma=0.02,
            repair_prob=1.0,
            repair_attempts=3,
            repair_sigma=0.01,
            repair_blend=0.4,
        )
        trial_eval = problem.evaluate(trial)

        repaired, repaired_eval, attempts, repair_success = _repair_candidate(
            problem=problem,
            trial=trial,
            trial_eval=trial_eval,
            elite=elite,
            action=action,
            rng=np.random.default_rng(0),
        )

        self.assertGreaterEqual(attempts, 1)
        self.assertTrue(repair_success)
        self.assertLess(problem.normalized_violation(repaired), problem.normalized_violation(trial))
        self.assertLessEqual(repaired_eval.violation, trial_eval.violation)


if __name__ == "__main__":
    unittest.main()
