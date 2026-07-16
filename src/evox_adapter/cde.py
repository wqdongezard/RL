from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from evox.core import Algorithm

from src.algorithms.base import CDEAction, Optimizer, ProgressCallback
from src.algorithms.cde import CDEConfig, scheduled_constraint_tolerance
from src.core.problem import ConstrainedProblem
from src.core.types import Evaluation, GenerationSnapshot, OptimizationResult

from .problem import TensorEvaluation, TorchProblemAdapter


@dataclass
class TensorEvolutionStats:
    accepted: int
    population_size: int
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


def tensor_better(
    candidate: TensorEvaluation,
    incumbent: TensorEvaluation,
    constraint_tolerance: float,
) -> torch.Tensor:
    """Return the epsilon-level feasibility comparison mask."""
    candidate_quasi = candidate.violation <= constraint_tolerance
    incumbent_quasi = incumbent.violation <= constraint_tolerance
    same_class = candidate_quasi == incumbent_quasi
    feasible_better = (candidate.objective < incumbent.objective) | (
        (candidate.objective == incumbent.objective) & (candidate.violation < incumbent.violation)
    )
    infeasible_better = (candidate.violation < incumbent.violation) | (
        (candidate.violation == incumbent.violation) & (candidate.objective < incumbent.objective)
    )
    tie_class_better = torch.where(candidate_quasi, feasible_better, infeasible_better)
    return torch.where(same_class, tie_class_better, candidate_quasi)


def strict_best_index(evaluation: TensorEvaluation) -> int:
    """Pick the best member using strict (not relaxed) feasibility semantics."""
    feasible = evaluation.feasible
    if bool(feasible.any()):
        scores = torch.where(feasible, evaluation.objective, torch.full_like(evaluation.objective, torch.inf))
    else:
        scores = evaluation.violation
    return int(torch.argmin(scores).item())


def _generation_statistics(evaluation: TensorEvaluation, penalty: float) -> tuple[float, float, float, float]:
    feasible_objectives = evaluation.objective[evaluation.feasible]
    best_feasible = float(feasible_objectives.min().item()) if feasible_objectives.numel() else float("nan")
    best_violation = float(evaluation.violation.min().item())
    score = torch.where(evaluation.feasible, evaluation.objective, penalty + evaluation.violation)
    return best_feasible, best_violation, float(score.min().item()), float(evaluation.feasible.float().mean().item())


def _initial_constraint_tolerance(evaluation: TensorEvaluation, quantile: float) -> float:
    values = evaluation.violation[evaluation.violation > 1e-12]
    if not values.numel():
        return 0.0
    return float(torch.quantile(values, min(1.0, max(0.0, quantile))).item())


def _population_diversity(population: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> float:
    normalized = (population - lower) / (upper - lower).clamp_min(1e-12)
    return float(normalized.std(dim=0, unbiased=False).mean().item())


def evolve_one_generation(
    adapter: TorchProblemAdapter,
    population: torch.Tensor,
    evaluation: TensorEvaluation,
    action: CDEAction,
    elite_fraction: float,
    generator: torch.Generator,
    lower: torch.Tensor,
    upper: torch.Tensor,
    constraint_tolerance: float,
) -> tuple[torch.Tensor, TensorEvaluation, TensorEvolutionStats]:
    """Tensorized DE/rand-to-elite/bin generation used by both EvoX optimizers."""
    population_size, dimension = population.shape
    if population_size < 4:
        raise ValueError("EvoX CDE requires pop_size >= 4 to sample three distinct parents")

    quasi = evaluation.violation <= constraint_tolerance
    primary = torch.where(quasi, evaluation.objective, evaluation.violation)
    # Stable two-stage ordering retains objective as a tie breaker for infeasible candidates.
    order = torch.argsort(evaluation.objective, stable=True)
    order = order[torch.argsort(primary[order], stable=True)]
    order = order[torch.argsort((~quasi[order]).to(torch.int64), stable=True)]
    elite_count = max(1, int(round(population_size * elite_fraction)))
    elite_indices = order[:elite_count]

    random_scores = torch.rand((population_size, population_size), device=population.device, generator=generator)
    random_scores.diagonal().fill_(-1.0)
    parents = random_scores.topk(k=3, dim=1).indices
    r1, r2, r3 = (parents[:, index] for index in range(3))
    elite = population[elite_indices[torch.randint(elite_count, (population_size,), device=population.device, generator=generator)]]
    mutant = population[r1] + action.F * (population[r2] - population[r3]) + 0.15 * (elite - population)

    crossover = torch.rand((population_size, dimension), device=population.device, generator=generator) < action.CR
    crossover[torch.arange(population_size, device=population.device), torch.randint(
        dimension, (population_size,), device=population.device, generator=generator
    )] = True
    trial = torch.where(crossover, mutant, population)
    local_mask = torch.rand((population_size, 1), device=population.device, generator=generator) < action.local_search_prob
    noise = torch.randn(population.shape, device=population.device, dtype=population.dtype, generator=generator)
    trial = trial + local_mask * noise * (upper - lower) * action.local_search_sigma
    trial = torch.maximum(torch.minimum(trial, upper), lower)

    trial_evaluation = adapter.evaluate(trial)
    repair_mask = (
        (~trial_evaluation.feasible)
        & (torch.rand((population_size,), device=population.device, generator=generator) < action.repair_prob)
    )
    repair_attempts = int(repair_mask.sum().item()) * max(0, int(action.repair_attempts))
    repair_successes = 0
    if repair_attempts:
        sigma = action.repair_sigma if action.repair_sigma > 0.0 else max(1e-3, min(action.local_search_sigma, 0.03))
        candidate = trial.clone()
        candidate[repair_mask] = (
            (1.0 - action.repair_blend) * trial[repair_mask]
            + action.repair_blend * elite[repair_mask]
            + torch.randn(trial[repair_mask].shape, device=population.device, dtype=population.dtype, generator=generator)
            * (upper - lower) * sigma
        )
        candidate = torch.maximum(torch.minimum(candidate, upper), lower)
        candidate_evaluation = adapter.evaluate(candidate)
        repair_better = repair_mask & tensor_better(candidate_evaluation, trial_evaluation, 0.0)
        repair_successes = int(repair_better.sum().item())
        trial = torch.where(repair_better[:, None], candidate, trial)
        trial_evaluation = TensorEvaluation(
            torch.where(repair_better, candidate_evaluation.objective, trial_evaluation.objective),
            torch.where(repair_better, candidate_evaluation.violation, trial_evaluation.violation),
            torch.where(repair_better, candidate_evaluation.normalized_violation, trial_evaluation.normalized_violation),
            torch.where(repair_better, candidate_evaluation.feasible, trial_evaluation.feasible),
        )
    accepted = tensor_better(trial_evaluation, evaluation, constraint_tolerance)
    next_population = torch.where(accepted[:, None], trial, population)
    next_evaluation = TensorEvaluation(
        objective=torch.where(accepted, trial_evaluation.objective, evaluation.objective),
        violation=torch.where(accepted, trial_evaluation.violation, evaluation.violation),
        normalized_violation=torch.where(
            accepted, trial_evaluation.normalized_violation, evaluation.normalized_violation
        ),
        feasible=torch.where(accepted, trial_evaluation.feasible, evaluation.feasible),
    )
    return next_population, next_evaluation, TensorEvolutionStats(
        int(accepted.sum().item()), population_size, repair_attempts, repair_successes
    )


class EvoXCDEOptimizer(Algorithm, Optimizer):
    """EvoX-compatible CDE with a tensorized population update kernel."""

    name = "EvoX-CDE"

    def __init__(self, config: CDEConfig, baseline_action: CDEAction, device: str = "cpu") -> None:
        Algorithm.__init__(self)
        self.config = config
        self.baseline_action = baseline_action
        self.device = torch.device(device)

    def optimize(
        self,
        problem: ConstrainedProblem,
        seed: int,
        training: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        del training
        adapter = TorchProblemAdapter(problem)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        lower = torch.as_tensor(problem.lower_bounds, device=self.device, dtype=torch.float64)
        upper = torch.as_tensor(problem.upper_bounds, device=self.device, dtype=torch.float64)
        population = lower + torch.rand(
            (self.config.pop_size, problem.dim), device=self.device, dtype=torch.float64, generator=generator
        ) * (upper - lower)
        evaluation = adapter.evaluate(population)
        initial_tolerance = _initial_constraint_tolerance(evaluation, self.config.constraint_relaxation_quantile)
        archive_index = strict_best_index(evaluation)
        archive_solution = population[archive_index].clone()
        archive_evaluation = TensorEvaluation(
            evaluation.objective[archive_index : archive_index + 1].clone(),
            evaluation.violation[archive_index : archive_index + 1].clone(),
            evaluation.normalized_violation[archive_index : archive_index + 1].clone(),
            evaluation.feasible[archive_index : archive_index + 1].clone(),
        )
        history: list[GenerationSnapshot] = []

        for generation in range(1, self.config.generations + 1):
            tolerance = scheduled_constraint_tolerance(
                initial_tolerance, generation - 1, self.config.generations,
                self.config.constraint_relaxation_ratio, self.config.constraint_relaxation_power,
            )
            population, evaluation, stats = evolve_one_generation(
                adapter, population, evaluation, self.baseline_action, self.config.elite_fraction,
                generator, lower, upper, tolerance,
            )
            candidate_index = strict_best_index(evaluation)
            candidate = TensorEvaluation(
                evaluation.objective[candidate_index : candidate_index + 1],
                evaluation.violation[candidate_index : candidate_index + 1],
                evaluation.normalized_violation[candidate_index : candidate_index + 1],
                evaluation.feasible[candidate_index : candidate_index + 1],
            )
            archive_updated = bool(tensor_better(candidate, archive_evaluation, 0.0).item())
            if archive_updated:
                archive_solution = population[candidate_index].clone()
                archive_evaluation = TensorEvaluation(
                    candidate.objective.clone(), candidate.violation.clone(), candidate.normalized_violation.clone(), candidate.feasible.clone()
                )
            best_feasible, best_violation, best_score, feasibility_rate = _generation_statistics(
                evaluation, self.config.infeasible_penalty
            )
            archive_score = float(
                archive_evaluation.objective.item() if archive_evaluation.feasible.item()
                else self.config.infeasible_penalty + archive_evaluation.violation.item()
            )
            snapshot = GenerationSnapshot(
                generation=generation,
                best_feasible_objective=best_feasible,
                best_violation=best_violation,
                best_score=best_score,
                feasibility_rate=feasibility_rate,
                archive_best_objective=float(archive_evaluation.objective.item()),
                archive_best_violation=float(archive_evaluation.violation.item()),
                archive_score=archive_score,
                archive_feasible=bool(archive_evaluation.feasible.item()),
                archive_updated=archive_updated,
                action_label=self.baseline_action.label,
                action_index=0,
                accepted_rate=stats.accepted_rate,
                repair_attempt_rate=stats.repair_attempt_rate,
                repair_success_rate=stats.repair_success_rate,
                population_diversity=_population_diversity(population, lower, upper),
                action_success_rate=stats.accepted_rate,
                constraint_tolerance=tolerance,
                constraint_tolerance_ratio=tolerance / initial_tolerance if initial_tolerance > 1e-12 else 0.0,
            )
            history.append(snapshot)
            if progress_callback is not None:
                progress_callback(snapshot)

        best_evaluation = Evaluation(
            objective=float(archive_evaluation.objective.item()),
            violation=float(archive_evaluation.violation.item()),
            feasible=bool(archive_evaluation.feasible.item()),
        )
        return OptimizationResult(
            algorithm=self.name,
            task_name=problem.name,
            seed=seed,
            best_solution=archive_solution.detach().cpu().numpy().copy(),
            best_eval=best_evaluation,
            history=history,
        )
