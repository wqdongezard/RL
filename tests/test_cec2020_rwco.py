import unittest

import numpy as np

from src.benchmarks.cec2020_rwco import build_cec2020_rwco_problem, list_cec2020_rwco_problems
from src.benchmarks.registry import build_problem, build_tasks


class CEC2020RWCOTest(unittest.TestCase):
    def test_selected_suite_registry(self):
        names = list_cec2020_rwco_problems()
        self.assertEqual(
            names,
            [
                "rwco01",
                "rwco02",
                "rwco03",
                "rwco04",
                "rwco05",
                "rwco06",
                "rwco07",
                "rwco15",
                "rwco16",
                "rwco17",
                "rwco19",
                "rwco20",
                "rwco21",
                "rwco23",
                "rwco24",
                "rwco25",
                "rwco29",
                "rwco31",
                "rwco32",
            ],
        )

    def test_representative_points_are_finite(self):
        for name in list_cec2020_rwco_problems():
            problem = build_cec2020_rwco_problem(name)
            x = problem.representative_point()
            ev = problem.evaluate(x)

            self.assertEqual(x.size, problem.dim, msg=f"{name} dim mismatch")
            self.assertTrue(np.isfinite(ev.objective), msg=f"{name} objective is not finite")
            self.assertTrue(np.isfinite(ev.violation), msg=f"{name} violation is not finite")

    def test_aliases_and_mixed_registry_build(self):
        self.assertEqual(build_problem("cec20_rwco17").name, "rwco17")
        self.assertEqual(build_problem("rwco1").name, "rwco01")

        tasks = build_tasks(["g01", "rwco17", "cec2020_rwco20"])
        self.assertEqual([task.name for task in tasks], ["g01", "rwco17", "rwco20"])


if __name__ == "__main__":
    unittest.main()
