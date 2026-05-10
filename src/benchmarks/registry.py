from __future__ import annotations

from typing import Iterable, List

from src.benchmarks.cec2006 import KNOWN_OPTIMA as CEC2006_KNOWN_OPTIMA
from src.benchmarks.cec2006 import build_cec2006_problem, list_cec2006_problems
from src.benchmarks.cec2020_rwco import build_cec2020_rwco_problem, list_cec2020_rwco_problems
from src.core.problem import ConstrainedProblem


KNOWN_OPTIMA = dict(CEC2006_KNOWN_OPTIMA)


def build_problem(name: str) -> ConstrainedProblem:
    key = str(name).lower().strip()
    if key in list_cec2006_problems():
        return build_cec2006_problem(key)
    if key in list_cec2020_rwco_problems() or key.startswith(("rwco", "cec20_rwco", "cec2020_rwco")):
        return build_cec2020_rwco_problem(key)

    cec2006_names = ", ".join(list_cec2006_problems())
    rwco_names = ", ".join(list_cec2020_rwco_problems())
    raise KeyError(f"Unknown benchmark task '{name}'. CEC2006: {cec2006_names}. CEC2020 RWCO: {rwco_names}")


def build_tasks(task_names: Iterable[str]) -> List[ConstrainedProblem]:
    return [build_problem(name) for name in task_names]


def list_benchmark_problems() -> list[str]:
    return [*list_cec2006_problems(), *list_cec2020_rwco_problems()]
