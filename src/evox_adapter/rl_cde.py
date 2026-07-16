from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from evox.core import Algorithm

from src.algorithms.base import CDEAction, ProgressCallback
from src.algorithms.cde import CDEConfig, scheduled_constraint_tolerance
from src.algorithms.rl_cde import (
    PolicyGuidanceConfig,
    RLAblationConfig,
    RLCDEOptimizer,
    RewardWeights,
)
from src.core.problem import ConstrainedProblem
from src.core.types import Evaluation, GenerationSnapshot, OptimizationResult
from src.rl.q_agent import TabularQAgent
from src.rl.state_encoder import StateEncoder

from .cde import (
    _generation_statistics,
    _initial_constraint_tolerance,
    _population_diversity,
    evolve_one_generation,
    strict_best_index,
    tensor_better,
)
from .problem import TensorEvaluation, TorchProblemAdapter


class EvoXRLCDEOptimizer(Algorithm, RLCDEOptimizer):
    """RL-CDE policy controller backed by the EvoX tensor CDE generation kernel."""

    name = "EvoX-RL-CDE"

    def __init__(
        self,
        config: CDEConfig,
        actions: list[CDEAction],
        agent: TabularQAgent,
        state_encoder: StateEncoder,
        reward_weights: RewardWeights,
        baseline_action_index: int | None = None,
        policy_guidance: PolicyGuidanceConfig | None = None,
        ablation: RLAblationConfig | None = None,
        reward_update_interval: int = 1,
        device: str = "cpu",
    ) -> None:
        Algorithm.__init__(self)
        RLCDEOptimizer.__init__(
            self,
            config, actions, agent, state_encoder, reward_weights, baseline_action_index,
            policy_guidance, ablation, reward_update_interval,
        )
        self.device = torch.device(device)

    def optimize(
        self,
        problem: ConstrainedProblem,
        seed: int,
        training: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        adapter = TorchProblemAdapter(problem)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        lower = torch.as_tensor(problem.lower_bounds, device=self.device, dtype=torch.float64)
        upper = torch.as_tensor(problem.upper_bounds, device=self.device, dtype=torch.float64)
        population = lower + torch.rand((self.config.pop_size, problem.dim), device=self.device, dtype=torch.float64, generator=generator) * (upper - lower)
        evaluation = adapter.evaluate(population)
        initial_tolerance = _initial_constraint_tolerance(evaluation, self.config.constraint_relaxation_quantile)
        archive_index = strict_best_index(evaluation)
        archive_solution = population[archive_index].clone()
        archive_evaluation = TensorEvaluation(*(value[archive_index:archive_index + 1].clone() for value in (
            evaluation.objective, evaluation.violation, evaluation.normalized_violation, evaluation.feasible
        )))
        best_feasible, best_violation, best_score, feasibility_rate = _generation_statistics(evaluation, self.config.infeasible_penalty)
        task_metadata = self.state_encoder.build_task_metadata(problem)
        diversity = _population_diversity(population, lower, upper)
        state = self.state_encoder.encode(0.0, feasibility_rate, 0.0, self._state_violation_signal(best_violation, float(evaluation.normalized_violation.min().item())), task_metadata, 0.0, diversity, 0.0, 1.0 if initial_tolerance else 0.0)
        history: list[GenerationSnapshot] = []
        pending_updates: list[tuple[str, int, float, str]] = []

        for generation in range(1, self.config.generations + 1):
            progress = (generation - 1) / self.config.generations
            selection = self._select_action_info(state, progress, feasibility_rate, best_violation, training, rng)
            action = self.actions[selection.action_index]
            previous_score, previous_violation, previous_feasibility = best_score, best_violation, feasibility_rate
            previous_normalized = float(evaluation.normalized_violation.min().item())
            previous_archive_score = float(archive_evaluation.objective.item() if archive_evaluation.feasible.item() else self.config.infeasible_penalty + archive_evaluation.violation.item())
            previous_archive_normalized = float(archive_evaluation.normalized_violation.item())
            tolerance = scheduled_constraint_tolerance(initial_tolerance, generation - 1, self.config.generations, self.config.constraint_relaxation_ratio, self.config.constraint_relaxation_power)
            population, evaluation, stats = evolve_one_generation(adapter, population, evaluation, action, self.config.elite_fraction, generator, lower, upper, tolerance)
            candidate_index = strict_best_index(evaluation)
            candidate = TensorEvaluation(*(value[candidate_index:candidate_index + 1] for value in (
                evaluation.objective, evaluation.violation, evaluation.normalized_violation, evaluation.feasible
            )))
            archive_updated = bool(tensor_better(candidate, archive_evaluation, 0.0).item())
            if archive_updated:
                archive_solution, archive_evaluation = population[candidate_index].clone(), candidate
            best_feasible, best_violation, best_score, feasibility_rate = _generation_statistics(evaluation, self.config.infeasible_penalty)
            normalized = float(evaluation.normalized_violation.min().item())
            archive_score = float(archive_evaluation.objective.item() if archive_evaluation.feasible.item() else self.config.infeasible_penalty + archive_evaluation.violation.item())
            reward = self._compute_reward(previous_score, best_score, previous_violation, best_violation, previous_normalized, normalized, previous_feasibility, feasibility_rate, previous_archive_score, archive_score, previous_archive_normalized, float(archive_evaluation.normalized_violation.item()), bool(archive_evaluation.feasible.item()), bool(archive_evaluation.feasible.item()), archive_updated)
            ratio = tolerance / initial_tolerance if initial_tolerance > 1e-12 else 0.0
            diversity = _population_diversity(population, lower, upper)
            next_state = self.state_encoder.encode(generation / self.config.generations, feasibility_rate, reward.improvement_signal, self._state_violation_signal(best_violation, normalized), task_metadata, stats.accepted_rate, diversity, reward.archive_signal, ratio)
            if training:
                pending_updates.append((state, selection.action_index, reward.total, next_state))
                if len(pending_updates) >= self.reward_update_interval:
                    self._flush_pending_updates(pending_updates, next_state)
            snapshot = GenerationSnapshot(generation, best_feasible, best_violation, best_score, feasibility_rate, float(archive_evaluation.objective.item()), float(archive_evaluation.violation.item()), archive_score, bool(archive_evaluation.feasible.item()), archive_updated, action.label, selection.action_index, state, next_state, reward.total, reward.improvement_component, reward.feasibility_component, reward.violation_component, reward.archive_component, stats.accepted_rate, stats.repair_attempt_rate, stats.repair_success_rate, diversity, stats.accepted_rate, tolerance, ratio, selection.used_fallback, selection.used_heuristic, selection.used_phase_safe, selection.used_transfer_guard, selection.source)
            history.append(snapshot)
            if progress_callback:
                progress_callback(snapshot)
            state = next_state
        if training:
            self._flush_pending_updates(pending_updates, state)
            self.agent.decay_epsilon()
        return OptimizationResult(self.name, problem.name, seed, archive_solution.detach().cpu().numpy().copy(), Evaluation(float(archive_evaluation.objective.item()), float(archive_evaluation.violation.item()), bool(archive_evaluation.feasible.item())), history)
