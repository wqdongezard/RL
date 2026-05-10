from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from src.core.problem import ConstrainedProblem
from src.core.types import Evaluation, GenerationSnapshot, OptimizationResult


@dataclass
class MFEAAction:
    """一次进化动作（参数组合）。"""

    label: str
    F: float
    CR: float
    local_search_prob: float
    local_search_sigma: float
    # 约束修复参数：默认关闭，保持旧配置和旧实验协议兼容。
    repair_prob: float = 0.0
    repair_attempts: int = 0
    repair_sigma: float = 0.0
    repair_blend: float = 0.35


# 单代快照日志回调，用于终端实时进化信息输出。
ProgressCallback = Callable[[GenerationSnapshot], None]


class Optimizer(ABC):
    name: str

    @abstractmethod
    def optimize(
        self,
        problem: ConstrainedProblem,
        seed: int,
        training: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        pass


class ConstraintComparator:
    """约束比较器。

    默认遵循可行优先；当提供 ``violation_tolerance`` 时，采用
    epsilon-level 约束比较：违约不超过阈值的个体按目标值比较，
    否则按违约度比较。
    """

    @staticmethod
    def quasi_feasible(ev: Evaluation, violation_tolerance: float = 0.0) -> bool:
        tolerance = max(0.0, float(violation_tolerance))
        return ev.feasible or ev.violation <= tolerance

    @staticmethod
    def better(a: Evaluation, b: Evaluation, violation_tolerance: float = 0.0) -> bool:
        a_quasi_feasible = ConstraintComparator.quasi_feasible(a, violation_tolerance)
        b_quasi_feasible = ConstraintComparator.quasi_feasible(b, violation_tolerance)

        if a_quasi_feasible and not b_quasi_feasible:
            return True
        if not a_quasi_feasible and b_quasi_feasible:
            return False
        if a_quasi_feasible and b_quasi_feasible:
            if a.objective != b.objective:
                return a.objective < b.objective
            return a.violation < b.violation
        if a.violation != b.violation:
            return a.violation < b.violation
        return a.objective < b.objective


def best_index(evals: Sequence[Evaluation], violation_tolerance: float = 0.0) -> int:
    best = 0
    for i in range(1, len(evals)):
        if ConstraintComparator.better(evals[i], evals[best], violation_tolerance=violation_tolerance):
            best = i
    return best


def top_indices(
    evals: Sequence[Evaluation],
    fraction: float,
    violation_tolerance: float = 0.0,
) -> list[int]:
    """返回按约束比较规则排序后的前 fraction 比例个体索引。"""
    k = max(1, int(round(len(evals) * fraction)))
    ordered = list(range(len(evals)))
    ordered.sort(
        key=lambda idx: (
            0 if ConstraintComparator.quasi_feasible(evals[idx], violation_tolerance) else 1,
            evals[idx].objective if ConstraintComparator.quasi_feasible(evals[idx], violation_tolerance) else evals[idx].violation,
            evals[idx].violation,
        )
    )
    return ordered[:k]
