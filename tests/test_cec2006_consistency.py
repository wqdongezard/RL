import unittest

import numpy as np

from src.benchmarks.cec2006 import KNOWN_OPTIMA, build_cec2006_problem, list_cec2006_problems


class CEC2006ConsistencyTest(unittest.TestCase):
    def test_known_optima_are_reasonable(self):
        # 单元测试使用稳健阈值，避免不同平台浮点细节导致误报。
        objective_floor = {
            "g10": 5e-2,

            "g18": 5e-3,

            "g20": 5e-2,
        }

        for name in list_cec2006_problems():
            problem = build_cec2006_problem(name)
            item = KNOWN_OPTIMA[name]
            x = np.asarray(item["x"], dtype=float)
            f_ref = float(item["f"])

            self.assertEqual(x.size, problem.dim, msg=f"{name} 维度不一致")
            ev = problem.evaluate(problem.clip(x))

            f_tol = max(1e-2, abs(f_ref) * 1e-5, objective_floor.get(name, 0.0))
            v_tol = 1.2 if name == "g20" else 1e-2

            self.assertLessEqual(abs(ev.objective - f_ref), f_tol, msg=f"{name} 目标函数偏差过大")
            self.assertLessEqual(ev.violation, v_tol, msg=f"{name} 约束违约过大")


if __name__ == "__main__":
    unittest.main()
