from __future__ import annotations

import math
from typing import Dict

import numpy as np

from src.benchmarks.cec2006 import KNOWN_OPTIMA, build_cec2006_problem, list_cec2006_problems


def _objective_tolerance(ref: float) -> float:
    # 兼顾大尺度目标值（如 g04）和小尺度目标值（如 g08）。
    return max(1e-3, abs(ref) * 1e-6)


def main() -> None:
    problems = list_cec2006_problems()
    not_found = [p for p in problems if p not in KNOWN_OPTIMA]
    if not_found:
        raise RuntimeError(f"缺少已知最优解数据: {not_found}")

    # 个别任务对浮点噪声更敏感，使用更稳健的阈值。
    objective_tolerance_floor: Dict[str, float] = {
        "g10": 5e-2,
        "g16": 5e-3,
        "g17": 5e-2,
        "g18": 5e-3,
        "g19": 5e-3,
        "g20": 5e-2,
    }

    # g20 官方通常以“最优已知近可行解”报告，违约阈值需放宽。
    violation_tolerance: Dict[str, float] = {
        "default": 5e-3,
        "g20": 1.2,
    }

    print("CEC2006 公式一致性校验开始（基于已知最优解）")

    passed = 0
    failed = 0

    for name in problems:
        problem = build_cec2006_problem(name)
        item = KNOWN_OPTIMA[name]
        x = np.asarray(item["x"], dtype=float)
        f_ref = float(item["f"])

        if x.size != problem.dim:
            failed += 1
            print(f"[失败] {name}: 维度不一致，opt={x.size}, dim={problem.dim}")
            continue

        x = problem.clip(x)
        ev = problem.evaluate(x)

        f_err = abs(ev.objective - f_ref)
        f_tol = max(_objective_tolerance(f_ref), objective_tolerance_floor.get(name, 0.0))
        v_tol = violation_tolerance.get(name, violation_tolerance["default"])

        ok = (f_err <= f_tol) and (ev.violation <= v_tol) and math.isfinite(ev.objective)

        if ok:
            passed += 1
            print(
                f"[通过] {name}: f={ev.objective:.10g}, f*={f_ref:.10g}, |Δf|={f_err:.3e}, 违约={ev.violation:.3e}"
            )
        else:
            failed += 1
            print(
                f"[失败] {name}: f={ev.objective:.10g}, f*={f_ref:.10g}, |Δf|={f_err:.3e} (tol={f_tol:.3e}), 违约={ev.violation:.3e} (tol={v_tol:.3e})"
            )

    print("\n校验完成")
    print(f"- 通过: {passed}")
    print(f"- 失败: {failed}")

    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
