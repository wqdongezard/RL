import unittest

import numpy as np

from src.benchmarks.cec2006 import build_cec2006_problem, list_cec2006_problems


class ProblemSmokeTest(unittest.TestCase):
    def test_problem_evaluation(self):
        problem = build_cec2006_problem("g06")
        x = np.array([14.0, 5.0])
        ev = problem.evaluate(x)
        self.assertTrue(np.isfinite(ev.objective))
        self.assertTrue(np.isfinite(ev.violation))

    def test_registry_has_24_tasks(self):
        names = list_cec2006_problems()
        self.assertEqual(len(names), 24)
        self.assertEqual(names[0], "g01")
        self.assertEqual(names[-1], "g24")


if __name__ == "__main__":
    unittest.main()
