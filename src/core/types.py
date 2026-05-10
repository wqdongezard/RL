from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np


@dataclass
class Evaluation:
    objective: float
    violation: float
    feasible: bool

    def score(self, infeasible_penalty: float) -> float:
        if self.feasible:
            return self.objective
        return infeasible_penalty + self.violation


@dataclass
class GenerationSnapshot:
    generation: int
    best_feasible_objective: float
    best_violation: float
    best_score: float
    feasibility_rate: float
    archive_best_objective: float | None = None
    archive_best_violation: float | None = None
    archive_score: float | None = None
    archive_feasible: bool | None = None
    archive_updated: bool = False
    action_label: str | None = None
    action_index: int | None = None
    state: str | None = None
    next_state: str | None = None
    reward_total: float | None = None
    reward_improvement: float | None = None
    reward_feasibility: float | None = None
    reward_violation: float | None = None
    reward_archive: float | None = None
    accepted_rate: float | None = None
    repair_attempt_rate: float | None = None
    repair_success_rate: float | None = None
    population_diversity: float | None = None
    action_success_rate: float | None = None
    constraint_tolerance: float | None = None
    constraint_tolerance_ratio: float | None = None
    used_fallback: bool = False
    used_heuristic: bool = False
    used_phase_safe: bool = False
    used_transfer_guard: bool = False
    selection_source: str | None = None


@dataclass
class OptimizationResult:
    algorithm: str
    task_name: str
    seed: int
    best_solution: np.ndarray
    best_eval: Evaluation
    history: List[GenerationSnapshot] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.best_eval.feasible


def stack_scores(
    histories: Sequence[Sequence[GenerationSnapshot]],
    field_name: str,
) -> np.ndarray:
    if not histories:
        return np.empty((0, 0), dtype=float)

    min_len = min(len(h) for h in histories)
    if min_len == 0:
        return np.empty((len(histories), 0), dtype=float)

    matrix = np.zeros((len(histories), min_len), dtype=float)
    for row, history in enumerate(histories):
        for col in range(min_len):
            matrix[row, col] = float(getattr(history[col], field_name))
    return matrix
