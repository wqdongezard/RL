from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass
class StateEncoder:
    """????????? Tabular Q-learning ?????????"""

    progress_bins: int = 10
    feasibility_bins: int = 5
    improvement_bins: int = 7
    violation_bins: int = 1
    violation_log_lower: float = -12.0
    violation_log_upper: float = 6.0
    task_meta_features: tuple[str, ...] = ()
    dim_bins: int = 1
    constraint_count_bins: int = 1
    eq_ratio_bins: int = 1
    scale_bins: int = 1
    dim_upper: float = 30.0
    constraint_count_upper: float = 50.0
    task_scale_log_lower: float = -6.0
    task_scale_log_upper: float = 8.0
    action_success_bins: int = 1
    diversity_bins: int = 1
    archive_improvement_bins: int = 1
    tolerance_bins: int = 1
    diversity_upper: float = 0.35

    def __post_init__(self) -> None:
        self.task_meta_features = tuple(str(x).strip() for x in self.task_meta_features if str(x).strip())

    def _bucketize(self, value: float, lower: float, upper: float, bins: int) -> int:
        if bins <= 1:
            return 0
        if upper <= lower:
            return 0
        v = max(lower, min(upper, value))
        width = (upper - lower) / bins
        idx = int((v - lower) // width)
        if idx >= bins:
            idx = bins - 1
        return idx

    def _violation_signal(self, violation: float) -> float:
        """?????????????????????????"""
        if violation <= 1e-12:
            return self.violation_log_lower
        return math.log10(violation + 1e-12)

    def build_task_metadata(self, problem) -> dict:
        if not self.task_meta_features:
            return {}
        return problem.task_metadata()

    def _encode_task_metadata(self, task_metadata: Mapping[str, float] | None) -> list[str]:
        if not self.task_meta_features:
            return []

        meta = task_metadata or {}
        parts: list[str] = []
        for feature in self.task_meta_features:
            if feature == 'dim':
                idx = self._bucketize(float(meta.get('dim', 0.0)), 1.0, self.dim_upper, self.dim_bins)
                parts.append(f'd{idx}')
            elif feature == 'ineq_count':
                idx = self._bucketize(
                    float(meta.get('num_ineq_constraints', 0.0)),
                    0.0,
                    self.constraint_count_upper,
                    self.constraint_count_bins,
                )
                parts.append(f'ic{idx}')
            elif feature == 'eq_count':
                idx = self._bucketize(
                    float(meta.get('num_eq_constraints', 0.0)),
                    0.0,
                    self.constraint_count_upper,
                    self.constraint_count_bins,
                )
                parts.append(f'ec{idx}')
            elif feature == 'eq_ratio':
                idx = self._bucketize(float(meta.get('eq_ratio', 0.0)), 0.0, 1.0, self.eq_ratio_bins)
                parts.append(f'er{idx}')
            elif feature == 'scale':
                idx = self._bucketize(
                    float(meta.get('max_variable_scale_log10', 0.0)),
                    self.task_scale_log_lower,
                    self.task_scale_log_upper,
                    self.scale_bins,
                )
                parts.append(f's{idx}')
        return parts

    def encode(
        self,
        progress: float,
        feasibility_rate: float,
        improvement: float,
        violation: float = 0.0,
        task_metadata: Mapping[str, float] | None = None,
        action_success_rate: float = 0.0,
        population_diversity: float = 0.0,
        archive_improvement: float = 0.0,
        tolerance_ratio: float = 0.0,
    ) -> str:
        """???????????????????????????????"""
        p = self._bucketize(progress, 0.0, 1.0, self.progress_bins)
        f = self._bucketize(feasibility_rate, 0.0, 1.0, self.feasibility_bins)
        i = self._bucketize(improvement, -1.0, 1.0, self.improvement_bins)

        parts = [f'p{p}', f'f{f}', f'i{i}']
        if self.violation_bins > 1:
            v_signal = self._violation_signal(violation)
            v = self._bucketize(
                v_signal,
                self.violation_log_lower,
                self.violation_log_upper,
                self.violation_bins,
            )
            parts.append(f'v{v}')
        if self.action_success_bins > 1:
            a = self._bucketize(action_success_rate, 0.0, 1.0, self.action_success_bins)
            parts.append(f'as{a}')
        if self.diversity_bins > 1:
            d = self._bucketize(population_diversity, 0.0, self.diversity_upper, self.diversity_bins)
            parts.append(f'pd{d}')
        if self.archive_improvement_bins > 1:
            ar = self._bucketize(archive_improvement, -1.0, 1.0, self.archive_improvement_bins)
            parts.append(f'ar{ar}')
        if self.tolerance_bins > 1:
            tol = self._bucketize(tolerance_ratio, 0.0, 1.0, self.tolerance_bins)
            parts.append(f'tol{tol}')
        parts.extend(self._encode_task_metadata(task_metadata))
        return '|'.join(parts)

    def describe(self) -> dict:
        task_meta_bins = 1
        for feature in self.task_meta_features:
            if feature == 'dim':
                task_meta_bins *= max(1, self.dim_bins)
            elif feature in {'ineq_count', 'eq_count'}:
                task_meta_bins *= max(1, self.constraint_count_bins)
            elif feature == 'eq_ratio':
                task_meta_bins *= max(1, self.eq_ratio_bins)
            elif feature == 'scale':
                task_meta_bins *= max(1, self.scale_bins)

        base_bins = max(1, self.progress_bins) * max(1, self.feasibility_bins) * max(1, self.improvement_bins)
        if self.violation_bins > 1:
            base_bins *= self.violation_bins
        base_bins *= max(1, self.action_success_bins)
        base_bins *= max(1, self.diversity_bins)
        base_bins *= max(1, self.archive_improvement_bins)
        base_bins *= max(1, self.tolerance_bins)

        return {
            'progress_bins': int(self.progress_bins),
            'feasibility_bins': int(self.feasibility_bins),
            'improvement_bins': int(self.improvement_bins),
            'violation_bins': int(self.violation_bins),
            'violation_log_lower': float(self.violation_log_lower),
            'violation_log_upper': float(self.violation_log_upper),
            'task_meta_features': list(self.task_meta_features),
            'dim_bins': int(self.dim_bins),
            'constraint_count_bins': int(self.constraint_count_bins),
            'eq_ratio_bins': int(self.eq_ratio_bins),
            'scale_bins': int(self.scale_bins),
            'action_success_bins': int(self.action_success_bins),
            'diversity_bins': int(self.diversity_bins),
            'archive_improvement_bins': int(self.archive_improvement_bins),
            'tolerance_bins': int(self.tolerance_bins),
            'diversity_upper': float(self.diversity_upper),
            'approx_state_space_size': int(base_bins * task_meta_bins),
        }
