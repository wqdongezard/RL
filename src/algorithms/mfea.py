from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.algorithms.base import ConstraintComparator, MFEAAction, Optimizer, ProgressCallback, top_indices
from src.core.problem import ConstrainedProblem
from src.core.types import Evaluation, GenerationSnapshot, OptimizationResult


@dataclass
class MFEAConfig:
    """MFEA 的核心超参数。"""

    pop_size: int
    generations: int
    elite_fraction: float
    infeasible_penalty: float
    constraint_relaxation_quantile: float = 0.25
    constraint_relaxation_ratio: float = 0.50
    constraint_relaxation_power: float = 2.0


@dataclass
class EvolutionStats:
    """单代进化统计，用于 RL 状态、奖励和诊断输出。"""

    population_size: int
    accepted: int = 0
    repair_attempts: int = 0
    repair_successes: int = 0

    @property
    def accepted_rate(self) -> float:
        return self.accepted / max(1, self.population_size)

    @property
    def repair_attempt_rate(self) -> float:
        return self.repair_attempts / max(1, self.population_size)

    @property
    def repair_success_rate(self) -> float:
        return self.repair_successes / max(1, self.repair_attempts)


def evaluate_population(problem: ConstrainedProblem, population: np.ndarray) -> list[Evaluation]:
    """批量评估种群。"""
    return [problem.evaluate(ind) for ind in population]


def generation_statistics(
    evals: list[Evaluation],
    infeasible_penalty: float,
) -> tuple[float, float, float, float]:
    """提取每一代统计量（最优可行值、最小违约、评分、可行率）。"""
    feasible_objectives = [ev.objective for ev in evals if ev.feasible]
    best_feasible = float(min(feasible_objectives)) if feasible_objectives else np.nan
    best_violation = float(min(ev.violation for ev in evals))
    best_score = float(min(ev.score(infeasible_penalty) for ev in evals))
    feasibility_rate = float(np.mean([1.0 if ev.feasible else 0.0 for ev in evals]))
    return best_feasible, best_violation, best_score, feasibility_rate


def estimate_initial_constraint_tolerance(evals: list[Evaluation], quantile: float) -> float:
    """根据初始种群违约分布估计 epsilon 约束阈值。"""
    positive_violations = [ev.violation for ev in evals if ev.violation > 1e-12]
    if not positive_violations:
        return 0.0
    clipped_quantile = float(np.clip(quantile, 0.0, 1.0))
    return float(np.quantile(positive_violations, clipped_quantile))


def population_diversity(problem: ConstrainedProblem, population: np.ndarray) -> float:
    """返回按变量范围归一化后的平均种群多样性。"""
    if population.size == 0:
        return 0.0
    spans = np.maximum(problem.upper_bounds - problem.lower_bounds, 1e-12)
    normalized = (population - problem.lower_bounds) / spans
    return float(np.mean(np.std(normalized, axis=0)))


def update_strict_archive(
    population: np.ndarray,
    evals: list[Evaluation],
    archive_solution: np.ndarray | None = None,
    archive_eval: Evaluation | None = None,
) -> tuple[np.ndarray, Evaluation, bool]:
    """维护严格可行优先的 best-so-far 档案。

    该档案不使用 epsilon relaxation，因此不会把曾经找到的严格可行解
    替换为后续的近似可行解。
    """
    if len(evals) == 0:
        raise ValueError('Cannot update archive from an empty population')

    best_solution = archive_solution.copy() if archive_solution is not None else None
    best_eval = archive_eval
    updated = False

    for idx, ev in enumerate(evals):
        if best_eval is None or ConstraintComparator.better(ev, best_eval, violation_tolerance=0.0):
            best_solution = population[idx].copy()
            best_eval = ev
            updated = True

    if best_solution is None or best_eval is None:
        raise ValueError('Archive update failed to select a candidate')
    return best_solution, best_eval, updated


def scheduled_constraint_tolerance(
    initial_tolerance: float,
    generation_index: int,
    total_generations: int,
    relaxation_ratio: float,
    power: float,
) -> float:
    """逐步收紧的 epsilon 约束阈值。"""
    if initial_tolerance <= 1e-12 or total_generations <= 0:
        return 0.0

    active_ratio = float(np.clip(relaxation_ratio, 0.0, 1.0))
    active_generations = int(round(total_generations * active_ratio))
    if active_generations <= 0 or generation_index >= active_generations:
        return 0.0

    remaining = 1.0 - (generation_index / active_generations)
    decay_power = max(1.0, float(power))
    return float(initial_tolerance * (remaining**decay_power))


def _constraint_residuals(problem: ConstrainedProblem, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回用于方向性修复的约束残差和对应违约幅值。"""
    ineq = np.asarray(problem.inequality_constraints(x), dtype=float)
    eq = np.asarray(problem.equality_constraints(x), dtype=float)

    residual_parts: list[np.ndarray] = []
    magnitude_parts: list[np.ndarray] = []
    if ineq.size:
        active_ineq = np.maximum(ineq, 0.0)
        residual_parts.append(active_ineq)
        magnitude_parts.append(active_ineq)
    if eq.size:
        eq_magnitude = np.maximum(np.abs(eq) - problem.eq_tolerance, 0.0)
        residual_parts.append(eq)
        magnitude_parts.append(eq_magnitude)

    if not residual_parts:
        empty = np.zeros(0, dtype=float)
        return empty, empty
    return np.concatenate(residual_parts), np.concatenate(magnitude_parts)


def _select_repair_dimensions(
    problem: ConstrainedProblem,
    trial: np.ndarray,
    elite: np.ndarray,
    max_dims: int,
) -> list[int]:
    spans = np.maximum(problem.upper_bounds - problem.lower_bounds, 1e-12)
    guide = np.abs((elite - trial) / spans)
    order = np.argsort(guide)[::-1]
    dims = [int(idx) for idx in order[:max_dims] if spans[idx] > 1e-12]
    if dims:
        return dims
    return [int(idx) for idx in np.argsort(spans)[::-1][:max_dims] if spans[idx] > 1e-12]


def _directional_repair_candidate(
    problem: ConstrainedProblem,
    trial: np.ndarray,
    trial_eval: Evaluation,
    elite: np.ndarray,
) -> tuple[np.ndarray, Evaluation] | None:
    """使用有限差分近似构造面向约束残差下降的修复候选。"""
    del trial_eval

    residuals, magnitudes = _constraint_residuals(problem, trial)
    active = np.flatnonzero(magnitudes > 1e-12)
    if active.size == 0:
        return None

    selected_constraints = active[np.argsort(magnitudes[active])[::-1][: min(4, active.size)]]
    selected_dims = _select_repair_dimensions(problem, trial, elite, max_dims=min(6, trial.size))
    if not selected_dims:
        return None

    scale_vector = problem.constraint_scale_vector(trial)
    if scale_vector.size == 0:
        return None
    scales = np.maximum(scale_vector[selected_constraints], 1.0)
    base_residual = residuals[selected_constraints] / scales

    spans = np.maximum(problem.upper_bounds - problem.lower_bounds, 1e-12)
    jacobian = np.zeros((len(selected_constraints), len(selected_dims)), dtype=float)
    for col, dim in enumerate(selected_dims):
        step = max(1e-6, 1e-4 * spans[dim])
        probe_plus = trial.copy()
        probe_minus = trial.copy()
        probe_plus[dim] = min(problem.upper_bounds[dim], trial[dim] + step)
        probe_minus[dim] = max(problem.lower_bounds[dim], trial[dim] - step)
        actual_step = float(probe_plus[dim] - probe_minus[dim])
        if abs(actual_step) <= 1e-12:
            continue
        residual_plus, _ = _constraint_residuals(problem, probe_plus)
        residual_minus, _ = _constraint_residuals(problem, probe_minus)
        jacobian[:, col] = (residual_plus[selected_constraints] - residual_minus[selected_constraints]) / actual_step
        jacobian[:, col] /= scales

    if not np.any(np.abs(jacobian) > 1e-12):
        return None

    damping = 1e-3
    lhs = jacobian.T @ jacobian + damping * np.eye(len(selected_dims))
    rhs = jacobian.T @ base_residual
    try:
        delta = -np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        delta = -(np.linalg.pinv(jacobian) @ base_residual)

    elite_guidance = 0.10 * (elite[selected_dims] - trial[selected_dims])
    delta = delta + elite_guidance

    best_candidate = None
    best_eval = None
    best_normalized_violation = float('inf')
    for step_scale in (1.0, 0.5, 0.25):
        candidate = trial.copy()
        candidate[selected_dims] = candidate[selected_dims] + step_scale * delta
        candidate = problem.clip(candidate)
        candidate_eval = problem.evaluate(candidate)
        candidate_normalized_violation = problem.normalized_violation(candidate)
        if candidate_normalized_violation + 1e-12 < best_normalized_violation:
            best_candidate = candidate
            best_eval = candidate_eval
            best_normalized_violation = candidate_normalized_violation

    if best_candidate is None or best_eval is None:
        return None
    return best_candidate, best_eval


def _repair_candidate(
    problem: ConstrainedProblem,
    trial: np.ndarray,
    trial_eval: Evaluation,
    elite: np.ndarray,
    action: MFEAAction,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Evaluation, int, bool]:
    """对不可行候选执行轻量随机修复。

    修复只在动作显式配置时启用。候选会向当前精英方向轻微混合，并叠加
    逐渐收缩的高斯扰动；选择时优先使用严格约束比较，其次使用归一化
    违约作为不可行候选之间的辅助判断。
    """
    attempts = max(0, int(action.repair_attempts))
    if attempts <= 0 or trial_eval.feasible:
        return trial, trial_eval, 0, False

    sigma = float(action.repair_sigma)
    if sigma <= 0.0:
        sigma = max(1e-3, min(float(action.local_search_sigma), 0.03))
    blend = float(np.clip(action.repair_blend, 0.0, 1.0))
    spans = problem.upper_bounds - problem.lower_bounds

    best_x = trial.copy()
    best_eval = trial_eval
    best_normalized_violation = problem.normalized_violation(best_x)
    attempts_used = 0

    directional_result = _directional_repair_candidate(
        problem=problem,
        trial=best_x,
        trial_eval=best_eval,
        elite=elite,
    )
    if directional_result is not None:
        attempts_used += 1
        candidate, candidate_eval = directional_result
        candidate_normalized_violation = problem.normalized_violation(candidate)
        better_by_strict_rule = ConstraintComparator.better(candidate_eval, best_eval, violation_tolerance=0.0)
        better_by_normalized_violation = (
            not candidate_eval.feasible
            and not best_eval.feasible
            and candidate_normalized_violation + 1e-12 < best_normalized_violation
        )
        if better_by_strict_rule or better_by_normalized_violation:
            best_x = candidate
            best_eval = candidate_eval
            best_normalized_violation = candidate_normalized_violation
            if best_eval.feasible:
                return best_x, best_eval, attempts_used, True

    random_attempts = max(0, attempts - attempts_used)
    for attempt in range(random_attempts):
        decay = 1.0 if random_attempts == 1 else 1.0 - 0.75 * (attempt / (random_attempts - 1))
        center = (1.0 - blend) * best_x + blend * elite
        candidate = center + rng.normal(0.0, spans * sigma * decay, size=trial.size)
        candidate = problem.clip(candidate)
        candidate_eval = problem.evaluate(candidate)

        better_by_strict_rule = ConstraintComparator.better(candidate_eval, best_eval, violation_tolerance=0.0)
        normalized_violation = problem.normalized_violation(candidate)
        better_by_normalized_violation = (
            not candidate_eval.feasible
            and not best_eval.feasible
            and normalized_violation + 1e-12 < best_normalized_violation
        )
        if better_by_strict_rule or better_by_normalized_violation:
            best_x = candidate
            best_eval = candidate_eval
            best_normalized_violation = normalized_violation

    return best_x, best_eval, attempts_used + random_attempts, not np.array_equal(best_x, trial)


def evolve_one_generation(
    problem: ConstrainedProblem,
    population: np.ndarray,
    evals: list[Evaluation],
    action: MFEAAction,
    elite_fraction: float,
    rng: np.random.Generator,
    constraint_tolerance: float = 0.0,
    return_stats: bool = False,
) -> tuple[np.ndarray, list[Evaluation]] | tuple[np.ndarray, list[Evaluation], EvolutionStats]:
    """MFEA 的单代进化。"""
    pop_size, dim = population.shape
    next_population = population.copy()
    next_evals = list(evals)
    stats = EvolutionStats(population_size=pop_size)

    elite_idx = top_indices(evals, elite_fraction, violation_tolerance=constraint_tolerance)

    for i in range(pop_size):
        candidate_idx = [idx for idx in range(pop_size) if idx != i]
        r1, r2, r3 = rng.choice(candidate_idx, size=3, replace=False)

        elite = population[rng.choice(elite_idx)]
        mutant = population[r1] + action.F * (population[r2] - population[r3]) + 0.15 * (elite - population[i])

        mask = rng.random(dim) < action.CR
        mask[rng.integers(0, dim)] = True
        trial = np.where(mask, mutant, population[i])

        if rng.random() < action.local_search_prob:
            scale = (problem.upper_bounds - problem.lower_bounds) * action.local_search_sigma
            trial = trial + rng.normal(0.0, scale, size=dim)

        trial = problem.clip(trial)
        trial_eval = problem.evaluate(trial)

        if rng.random() < max(0.0, min(1.0, float(action.repair_prob))):
            trial, trial_eval, attempts, repair_success = _repair_candidate(
                problem=problem,
                trial=trial,
                trial_eval=trial_eval,
                elite=elite,
                action=action,
                rng=rng,
            )
            stats.repair_attempts += attempts
            stats.repair_successes += int(repair_success)

        if ConstraintComparator.better(trial_eval, evals[i], violation_tolerance=constraint_tolerance):
            next_population[i] = trial
            next_evals[i] = trial_eval
            stats.accepted += 1

    if return_stats:
        return next_population, next_evals, stats
    return next_population, next_evals


class MFEAOptimizer(Optimizer):
    """固定参数版本的 MFEA 基线。"""

    name = "MFEA"

    def __init__(self, config: MFEAConfig, baseline_action: MFEAAction) -> None:
        self.config = config
        self.baseline_action = baseline_action

    def optimize(
        self,
        problem: ConstrainedProblem,
        seed: int,
        training: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        del training

        rng = np.random.default_rng(seed)
        population = problem.sample_uniform(rng, self.config.pop_size)
        evals = evaluate_population(problem, population)
        initial_constraint_tolerance = estimate_initial_constraint_tolerance(
            evals,
            self.config.constraint_relaxation_quantile,
        )
        archive_solution, archive_eval, _ = update_strict_archive(population, evals)

        history: list[GenerationSnapshot] = []

        for gen in range(1, self.config.generations + 1):
            constraint_tolerance = scheduled_constraint_tolerance(
                initial_tolerance=initial_constraint_tolerance,
                generation_index=gen - 1,
                total_generations=self.config.generations,
                relaxation_ratio=self.config.constraint_relaxation_ratio,
                power=self.config.constraint_relaxation_power,
            )
            result = evolve_one_generation(
                problem=problem,
                population=population,
                evals=evals,
                action=self.baseline_action,
                elite_fraction=self.config.elite_fraction,
                rng=rng,
                constraint_tolerance=constraint_tolerance,
                return_stats=True,
            )
            population, evals, evo_stats = result
            archive_solution, archive_eval, archive_updated = update_strict_archive(
                population,
                evals,
                archive_solution=archive_solution,
                archive_eval=archive_eval,
            )
            best_feasible, best_violation, best_score, feasibility_rate = generation_statistics(
                evals,
                self.config.infeasible_penalty,
            )
            tolerance_ratio = (
                constraint_tolerance / initial_constraint_tolerance
                if initial_constraint_tolerance > 1e-12
                else 0.0
            )
            snapshot = GenerationSnapshot(
                generation=gen,
                best_feasible_objective=best_feasible,
                best_violation=best_violation,
                best_score=best_score,
                feasibility_rate=feasibility_rate,
                archive_best_objective=float(archive_eval.objective),
                archive_best_violation=float(archive_eval.violation),
                archive_score=float(archive_eval.score(self.config.infeasible_penalty)),
                archive_feasible=bool(archive_eval.feasible),
                archive_updated=archive_updated,
                action_label=self.baseline_action.label,
                accepted_rate=evo_stats.accepted_rate,
                repair_attempt_rate=evo_stats.repair_attempt_rate,
                repair_success_rate=evo_stats.repair_success_rate,
                population_diversity=population_diversity(problem, population),
                action_success_rate=evo_stats.accepted_rate,
                constraint_tolerance=constraint_tolerance,
                constraint_tolerance_ratio=tolerance_ratio,
            )
            history.append(snapshot)
            if progress_callback is not None:
                progress_callback(snapshot)

        return OptimizationResult(
            algorithm=self.name,
            task_name=problem.name,
            seed=seed,
            best_solution=archive_solution.copy(),
            best_eval=archive_eval,
            history=history,
        )
