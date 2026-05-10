from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .types import Evaluation


class ConstrainedProblem(ABC):
    """????????????????

    ???
    - ????????? `c(x) <= 0`
    - ???????? `h(x) = 0`
    - ??? = ????? + ???????
    """

    def __init__(
        self,
        name: str,
        dim: int,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        eq_tolerance: float = 1e-4,
    ) -> None:
        self.name = name
        self.dim = dim
        self.lower_bounds = lower_bounds.astype(float)
        self.upper_bounds = upper_bounds.astype(float)
        self.eq_tolerance = float(eq_tolerance)

    @abstractmethod
    def objective(self, x: np.ndarray) -> float:
        """??????????"""
        raise NotImplementedError

    @abstractmethod
    def inequality_constraints(self, x: np.ndarray) -> np.ndarray:
        """?????????????? `c(x) <= 0`?"""
        raise NotImplementedError

    def equality_constraints(self, x: np.ndarray) -> np.ndarray:
        """????????????? `h(x) = 0`?"""
        return np.zeros(0, dtype=float)

    def representative_point(self) -> np.ndarray:
        """???????????????????"""
        return 0.5 * (self.lower_bounds + self.upper_bounds)

    def task_metadata(self) -> dict:
        """???????????????????"""
        probe = self.representative_point()
        ineq = np.asarray(self.inequality_constraints(probe), dtype=float)
        eq = np.asarray(self.equality_constraints(probe), dtype=float)
        spans = np.maximum(self.upper_bounds - self.lower_bounds, 1e-12)
        total_constraints = int(ineq.size + eq.size)
        return {
            'name': self.name,
            'dim': int(self.dim),
            'num_ineq_constraints': int(ineq.size),
            'num_eq_constraints': int(eq.size),
            'total_constraints': total_constraints,
            'eq_ratio': float(eq.size / total_constraints) if total_constraints > 0 else 0.0,
            'max_variable_scale_log10': float(np.log10(np.max(spans))),
            'mean_variable_scale_log10': float(np.mean(np.log10(spans))),
        }

    def violation(self, x: np.ndarray) -> float:
        """?????????

        - ????`max(c_i(x), 0)`
        - ???`max(|h_i(x)| - tol, 0)`
        """
        ineq = self.inequality_constraints(x)
        eq = self.equality_constraints(x)
        ineq_violation = float(np.sum(np.maximum(ineq, 0.0)))
        eq_violation = float(np.sum(np.maximum(np.abs(eq) - self.eq_tolerance, 0.0)))
        return ineq_violation + eq_violation

    def violation_components(self, x: np.ndarray) -> np.ndarray:
        """返回逐约束违约分量，用于诊断、归一化和修复引导。

        该方法不改变 ``evaluate`` 的严格可行性判定，只提供额外信号。
        """
        ineq = np.asarray(self.inequality_constraints(x), dtype=float)
        eq = np.asarray(self.equality_constraints(x), dtype=float)
        ineq_violation = np.maximum(ineq, 0.0)
        eq_violation = np.maximum(np.abs(eq) - self.eq_tolerance, 0.0)
        return np.concatenate([ineq_violation, eq_violation])

    def constraint_scale_vector(self, x: np.ndarray | None = None) -> np.ndarray:
        """估计逐约束尺度，避免大尺度约束在修复诊断中完全支配信号。"""
        probe = self.representative_point() if x is None else np.asarray(x, dtype=float)
        ineq = np.asarray(self.inequality_constraints(probe), dtype=float)
        eq = np.asarray(self.equality_constraints(probe), dtype=float)
        raw = np.concatenate([np.abs(ineq), np.abs(eq)])
        if raw.size == 0:
            return np.ones(0, dtype=float)
        return np.maximum(raw, 1.0)

    def normalized_violation(self, x: np.ndarray) -> float:
        """返回按约束尺度归一化后的违约和。

        归一化值只用于辅助修复和可解释性输出；最终评估仍使用原始违约。
        """
        components = self.violation_components(x)
        if components.size == 0:
            return 0.0
        scales = self.constraint_scale_vector(x)
        return float(np.sum(components / np.maximum(scales, 1e-12)))

    def evaluate(self, x: np.ndarray) -> Evaluation:
        x = np.asarray(x, dtype=float)
        objective = float(self.objective(x))
        violation = float(self.violation(x))
        feasible = violation <= 1e-12
        return Evaluation(objective=objective, violation=violation, feasible=feasible)

    def clip(self, x: np.ndarray) -> np.ndarray:
        """??????????"""
        return np.clip(x, self.lower_bounds, self.upper_bounds)

    def sample_uniform(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """?????????????"""
        return rng.uniform(self.lower_bounds, self.upper_bounds, size=(size, self.dim))
