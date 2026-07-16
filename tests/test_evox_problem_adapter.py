import unittest

import numpy as np
import torch

from src.benchmarks.registry import build_problem, list_benchmark_problems
from src.evox_adapter.problem import TorchProblemAdapter


class EvoXProblemAdapterTest(unittest.TestCase):
    def test_g06_batch_matches_scalar_evaluation(self):
        problem = build_problem("g06")
        population = torch.tensor([[14.0, 5.0], [13.0, 4.5]], dtype=torch.float64)
        result = TorchProblemAdapter(problem).evaluate(population)
        expected = [problem.evaluate(row.numpy()) for row in population]

        torch.testing.assert_close(
            result.objective,
            torch.tensor([evaluation.objective for evaluation in expected], dtype=torch.float64),
        )
        torch.testing.assert_close(
            result.violation,
            torch.tensor([evaluation.violation for evaluation in expected], dtype=torch.float64),
        )

    def test_all_registered_problems_return_finite_evaluations(self):
        for name in list_benchmark_problems():
            problem = build_problem(name)
            population = torch.as_tensor(problem.representative_point(), dtype=torch.float64).repeat(2, 1)
            result = TorchProblemAdapter(problem).evaluate(population)
            self.assertTrue(torch.isfinite(result.objective).all(), name)
            self.assertTrue(torch.isfinite(result.violation).all(), name)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_inputs_return_cuda_evaluations(self):
        problem = build_problem("g06")
        result = TorchProblemAdapter(problem).evaluate(torch.tensor([[14.0, 5.0]], device="cuda"))
        self.assertEqual(result.objective.device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
