from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.algorithms.base import MFEAAction, Optimizer, ProgressCallback
from src.algorithms.mfea import (
    MFEAConfig,
    estimate_initial_constraint_tolerance,
    evaluate_population,
    evolve_one_generation,
    generation_statistics,
    population_diversity,
    scheduled_constraint_tolerance,
    update_strict_archive,
)
from src.core.problem import ConstrainedProblem
from src.core.types import GenerationSnapshot, OptimizationResult
from src.rl.q_agent import TabularQAgent
from src.rl.state_encoder import StateEncoder


@dataclass
class RewardWeights:
    """Weights for the reward components."""

    improvement: float
    feasibility: float
    violation: float
    archive: float = 0.35


@dataclass
class PolicyGuidanceConfig:
    """Lightweight safeguards for tabular-policy deployment."""

    fallback_on_unseen: bool = True
    min_q_gap: float = 0.05
    enable_phase_safe_mask: bool = True
    neighbor_top_k: int = 8
    neighbor_min_exact_matches: int = 2
    negative_transfer_guard: bool = False
    guard_unseen_states: bool = True
    guard_uncertain_q: bool = True
    guard_allow_late_stable_refine: bool = True
    guard_phase_safe_q_gap: bool = False
    phase_safe_refine_start: float = 0.65
    phase_safe_stable_refine_start: float = 0.75


@dataclass
class RLAblationConfig:
    """Configuration switches for protocol-level ablation runs."""

    mode: str = 'rl_mfea_full'
    fixed_action_index: int | None = None


@dataclass
class RewardBreakdown:
    total: float
    improvement_component: float
    feasibility_component: float
    violation_component: float
    archive_component: float
    improvement_signal: float
    violation_signal: float
    archive_signal: float


@dataclass
class ActionSelectionInfo:
    action_index: int
    used_fallback: bool = False
    used_heuristic: bool = False
    used_phase_safe: bool = False
    used_transfer_guard: bool = False
    source: str = 'q_policy'


class RLMFEAOptimizer(Optimizer):
    """RL-controlled MFEA that selects one action per generation."""

    name = 'RL-MFEA'

    def __init__(
        self,
        config: MFEAConfig,
        actions: list[MFEAAction],
        agent: TabularQAgent,
        state_encoder: StateEncoder,
        reward_weights: RewardWeights,
        baseline_action_index: int | None = None,
        policy_guidance: PolicyGuidanceConfig | None = None,
        ablation: RLAblationConfig | None = None,
        reward_update_interval: int = 1,
    ) -> None:
        if not actions:
            raise ValueError('RL action space must not be empty')
        self.config = config
        self.actions = actions
        self.agent = agent
        self.state_encoder = state_encoder
        self.reward_weights = reward_weights
        self.policy_guidance = policy_guidance or PolicyGuidanceConfig()
        self.ablation = ablation or RLAblationConfig()
        self.reward_update_interval = max(1, int(reward_update_interval))
        self.baseline_action_index = self._sanitize_action_index(baseline_action_index)
        self.explore_action_index = self._argmax_action(
            lambda a: 1.60 * a.F + 4.00 * a.local_search_sigma - 0.35 * a.local_search_prob
        )
        self.repair_action_index = self._argmax_action(
            lambda a: 2.20 * a.local_search_prob + 2.50 * a.local_search_sigma - 0.55 * a.F - 0.35 * a.CR
        )
        self.refine_action_index = self._argmax_action(
            lambda a: 1.20 * a.CR + 0.90 * a.local_search_prob - 0.95 * a.F - 6.00 * a.local_search_sigma
        )
        self.stable_refine_action_index = self._find_action_index(
            label='stable_refine',
            fallback_score=lambda a: (
                1.40 * a.CR
                - 1.10 * a.F
                - 8.50 * a.local_search_sigma
                - 0.75 * a.repair_prob
                - 0.05 * float(a.repair_attempts)
                + 0.15 * a.local_search_prob
            ),
        )

    def _sanitize_action_index(self, idx: int | None) -> int:
        if idx is None:
            return 0
        return max(0, min(int(idx), len(self.actions) - 1))

    def _argmax_action(self, score_fn) -> int:
        best_idx = 0
        best_score = float('-inf')
        for idx, action in enumerate(self.actions):
            score = float(score_fn(action))
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    def _find_action_index(self, label: str, fallback_score) -> int:
        for idx, action in enumerate(self.actions):
            if action.label == label:
                return idx
        return self._argmax_action(fallback_score)

    @staticmethod
    def _state_violation_signal(raw_violation: float, normalized_violation: float) -> float:
        if raw_violation <= 1e-12:
            return 0.0
        return max(0.0, float(normalized_violation))

    @staticmethod
    def _population_best_normalized_violation(
        problem: ConstrainedProblem,
        population: np.ndarray,
    ) -> float:
        if population.size == 0:
            return 0.0
        return float(min(problem.normalized_violation(individual) for individual in population))

    def _heuristic_action_index(
        self,
        progress: float,
        feasibility_rate: float,
        best_violation: float,
    ) -> int:
        """Safe fallback policy used when the learned table is missing or uncertain."""
        if best_violation <= 1e-12 and feasibility_rate >= 0.95:
            if progress >= 0.20:
                return self.stable_refine_action_index
            return self.baseline_action_index

        if feasibility_rate <= 1e-12:
            if best_violation > 1e-6 or progress < 0.50:
                return self.repair_action_index
            return self.baseline_action_index

        if feasibility_rate < 0.20:
            if best_violation <= 1e-12:
                if progress >= 0.70:
                    return self.refine_action_index
                return self.baseline_action_index
            if progress < 0.60:
                return self.baseline_action_index
            return self.repair_action_index

        if best_violation > 1e-10 and feasibility_rate < 0.50:
            return self.baseline_action_index

        if progress >= 0.75:
            return self.refine_action_index

        if progress <= 0.15 and feasibility_rate >= 0.80:
            return self.explore_action_index

        return self.baseline_action_index

    def _phase_safe_action_index(
        self,
        progress: float,
        feasibility_rate: float,
        best_violation: float,
        values: list[float] | None,
    ) -> int | None:
        """Apply conservative action masks in fragile search phases."""
        if best_violation <= 1e-12 and feasibility_rate >= 0.95:
            candidate_indices = {self.baseline_action_index}
            if progress >= float(self.policy_guidance.phase_safe_refine_start):
                candidate_indices.add(self.refine_action_index)
            if (
                self.policy_guidance.guard_allow_late_stable_refine
                and progress >= float(self.policy_guidance.phase_safe_stable_refine_start)
            ):
                candidate_indices.add(self.stable_refine_action_index)
            candidate_indices = sorted(candidate_indices)
            if values is None:
                return self.baseline_action_index
            selected = max(candidate_indices, key=lambda idx: values[idx])
            if (
                selected != self.baseline_action_index
                and self.policy_guidance.negative_transfer_guard
                and self.policy_guidance.guard_phase_safe_q_gap
                and values[selected] - values[self.baseline_action_index] < self.policy_guidance.min_q_gap
            ):
                return self.baseline_action_index
            return selected

        if feasibility_rate <= 1e-12 and best_violation <= 5.0 and progress < 0.75:
            return self.baseline_action_index

        if best_violation > 1e-12 or feasibility_rate <= 1e-12 or feasibility_rate >= 0.20:
            return None

        candidate_indices = sorted({self.baseline_action_index, self.refine_action_index})
        if values is None:
            return self.baseline_action_index
        selected = max(candidate_indices, key=lambda idx: values[idx])
        if (
            selected != self.baseline_action_index
            and self.policy_guidance.negative_transfer_guard
            and self.policy_guidance.guard_phase_safe_q_gap
            and values[selected] - values[self.baseline_action_index] < self.policy_guidance.min_q_gap
        ):
            return self.baseline_action_index
        return selected

    def _transfer_guard_action_index(
        self,
        progress: float,
        feasibility_rate: float,
        best_violation: float,
    ) -> int:
        """Conservative deployment fallback for uncertain transfer states."""
        if best_violation > 1e-12 and feasibility_rate <= 1e-12:
            return self.repair_action_index

        if best_violation > 1e-10 and feasibility_rate < 0.50:
            return self.baseline_action_index

        if (
            self.policy_guidance.guard_allow_late_stable_refine
            and best_violation <= 1e-12
            and feasibility_rate >= 0.95
            and progress >= 0.75
        ):
            return self.stable_refine_action_index

        return self.baseline_action_index

    def _transfer_guard_action_info(
        self,
        progress: float,
        feasibility_rate: float,
        best_violation: float,
        source: str,
    ) -> ActionSelectionInfo:
        return ActionSelectionInfo(
            action_index=self._transfer_guard_action_index(progress, feasibility_rate, best_violation),
            used_fallback=True,
            used_transfer_guard=True,
            source=source,
        )

    @staticmethod
    def _select_index_from_values(
        values: list[float],
        rng: np.random.Generator,
        explore: bool,
        epsilon: float,
    ) -> int:
        if explore and rng.random() < epsilon:
            return int(rng.integers(0, len(values)))
        max_q = max(values)
        candidates = [idx for idx, q in enumerate(values) if q == max_q]
        return int(rng.choice(candidates))

    def _select_action_info(
        self,
        state: str,
        progress: float,
        feasibility_rate: float,
        best_violation: float,
        training: bool,
        rng: np.random.Generator,
    ) -> ActionSelectionInfo:
        heuristic_idx = self._heuristic_action_index(progress, feasibility_rate, best_violation)

        if self.ablation.mode == 'baseline_mfea':
            return ActionSelectionInfo(action_index=self.baseline_action_index, source='baseline_mfea')

        if self.ablation.mode == 'rl_mfea_fixed_action':
            fixed_idx = self._sanitize_action_index(self.ablation.fixed_action_index)
            return ActionSelectionInfo(action_index=fixed_idx, source='fixed_action')

        if self.ablation.mode == 'rl_mfea_heuristic_only':
            return ActionSelectionInfo(
                action_index=heuristic_idx,
                used_heuristic=True,
                source='heuristic_only',
            )

        exact_known_state = self.agent.has_state(state)
        neighbor_values = None if exact_known_state else self.agent.estimate_values_from_neighbors(
            state,
            top_k=self.policy_guidance.neighbor_top_k,
            min_exact_matches=self.policy_guidance.neighbor_min_exact_matches,
        )
        values = self.agent.get_values(state) if exact_known_state else neighbor_values

        if not training and self.policy_guidance.enable_phase_safe_mask:
            safe_idx = self._phase_safe_action_index(
                progress=progress,
                feasibility_rate=feasibility_rate,
                best_violation=best_violation,
                values=values,
            )
            if safe_idx is not None:
                return ActionSelectionInfo(
                    action_index=safe_idx,
                    used_phase_safe=True,
                    source='phase_safe',
                )

        if neighbor_values is not None and not exact_known_state:
            if not training and self.policy_guidance.min_q_gap > 0.0 and len(neighbor_values) >= 2:
                sorted_values = sorted(neighbor_values, reverse=True)
                if sorted_values[0] - sorted_values[1] < self.policy_guidance.min_q_gap:
                    if (
                        self.policy_guidance.negative_transfer_guard
                        and self.policy_guidance.guard_uncertain_q
                    ):
                        return self._transfer_guard_action_info(
                            progress=progress,
                            feasibility_rate=feasibility_rate,
                            best_violation=best_violation,
                            source='transfer_guard_uncertain_neighbor_q_gap',
                        )
                    return ActionSelectionInfo(
                        action_index=heuristic_idx,
                        used_heuristic=True,
                        source='uncertain_neighbor_q_gap',
                    )
            return ActionSelectionInfo(
                action_index=self._select_index_from_values(
                    values=neighbor_values,
                    rng=rng,
                    explore=training,
                    epsilon=self.agent.config.epsilon,
                ),
                source='neighbor_q',
            )

        if self.policy_guidance.fallback_on_unseen and not exact_known_state:
            if (
                not training
                and self.policy_guidance.negative_transfer_guard
                and self.policy_guidance.guard_unseen_states
            ):
                return self._transfer_guard_action_info(
                    progress=progress,
                    feasibility_rate=feasibility_rate,
                    best_violation=best_violation,
                    source='transfer_guard_unseen_state',
                )
            if training and rng.random() < self.agent.config.epsilon:
                return ActionSelectionInfo(
                    action_index=int(rng.integers(0, len(self.actions))),
                    used_fallback=True,
                    source='fallback_explore',
                )
            return ActionSelectionInfo(
                action_index=heuristic_idx,
                used_fallback=True,
                used_heuristic=True,
                source='fallback_heuristic',
            )

        if not training and self.policy_guidance.min_q_gap > 0.0 and values is not None and len(values) >= 2:
            sorted_values = sorted(values, reverse=True)
            if sorted_values[0] - sorted_values[1] < self.policy_guidance.min_q_gap:
                if (
                    self.policy_guidance.negative_transfer_guard
                    and self.policy_guidance.guard_uncertain_q
                ):
                    return self._transfer_guard_action_info(
                        progress=progress,
                        feasibility_rate=feasibility_rate,
                        best_violation=best_violation,
                        source='transfer_guard_uncertain_q_gap',
                    )
                return ActionSelectionInfo(
                    action_index=heuristic_idx,
                    used_heuristic=True,
                    source='uncertain_q_gap',
                )

        return ActionSelectionInfo(
            action_index=self.agent.select_action(state, rng=rng, explore=training),
            source='q_policy',
        )

    def _compute_reward(
        self,
        prev_best_score: float,
        best_score: float,
        prev_best_violation: float,
        best_violation: float,
        prev_best_normalized_violation: float,
        best_normalized_violation: float,
        prev_feasibility_rate: float,
        feasibility_rate: float,
        prev_archive_score: float,
        archive_score: float,
        prev_archive_normalized_violation: float,
        archive_normalized_violation: float,
        prev_archive_feasible: bool,
        archive_feasible: bool,
        archive_updated: bool,
    ) -> RewardBreakdown:
        """Stage-aware reward that keeps feasibility in view without overwhelming objective progress."""
        raw_improvement = (prev_best_score - best_score) / (abs(prev_best_score) + 1e-12)
        if prev_best_violation > 1e-12 or best_violation > 1e-12:
            raw_violation_delta = (
                prev_best_normalized_violation - best_normalized_violation
            ) / (abs(prev_best_normalized_violation) + 1e-12)
        else:
            raw_violation_delta = 0.0
        if prev_archive_feasible or archive_feasible:
            raw_archive_delta = (prev_archive_score - archive_score) / (abs(prev_archive_score) + 1e-12)
        else:
            raw_archive_delta = (
                prev_archive_normalized_violation - archive_normalized_violation
            ) / (abs(prev_archive_normalized_violation) + 1e-12)

        improvement = float(np.clip(raw_improvement, -1.0, 1.0))
        violation_delta = float(np.clip(raw_violation_delta, -1.0, 1.0))
        archive_delta = float(np.clip(raw_archive_delta, -1.0, 1.0))
        feasibility_delta = float(feasibility_rate - prev_feasibility_rate)

        strict_infeasible_phase = not prev_archive_feasible and not archive_feasible
        infeasible_phase = prev_feasibility_rate <= 1e-12 and feasibility_rate <= 1e-12
        if strict_infeasible_phase:
            improvement_weight = self.reward_weights.improvement * 0.35
            violation_weight = self.reward_weights.violation * 2.20
            feasibility_weight = self.reward_weights.feasibility * 1.35
        elif infeasible_phase:
            improvement_weight = self.reward_weights.improvement * 0.70
            violation_weight = self.reward_weights.violation * 1.60
            feasibility_weight = self.reward_weights.feasibility * 1.20
        else:
            improvement_weight = self.reward_weights.improvement
            violation_weight = self.reward_weights.violation
            feasibility_weight = self.reward_weights.feasibility

        improvement_component = improvement_weight * improvement
        violation_component = violation_weight * violation_delta
        feasibility_component = feasibility_weight * feasibility_delta
        archive_component = self.reward_weights.archive * archive_delta

        if prev_feasibility_rate <= 1e-12 < feasibility_rate:
            feasibility_component += 0.50 * self.reward_weights.feasibility
        if prev_best_violation > 1e-12 >= best_violation:
            violation_component += 0.50 * self.reward_weights.violation
        if prev_feasibility_rate > 1e-12 and feasibility_rate <= 1e-12:
            feasibility_component -= 0.50 * self.reward_weights.feasibility
        if not prev_archive_feasible and archive_feasible:
            archive_component += 0.80 * self.reward_weights.archive
        elif archive_updated and archive_delta > 1e-12:
            archive_component += 0.15 * self.reward_weights.archive

        total = float(
            np.clip(
                improvement_component + violation_component + feasibility_component + archive_component,
                -3.0,
                3.0,
            )
        )
        return RewardBreakdown(
            total=total,
            improvement_component=float(improvement_component),
            feasibility_component=float(feasibility_component),
            violation_component=float(violation_component),
            archive_component=float(archive_component),
            improvement_signal=improvement,
            violation_signal=violation_delta,
            archive_signal=archive_delta,
        )

    def _flush_pending_updates(
        self,
        pending: list[tuple[str, int, float, str]],
        window_next_state: str,
    ) -> None:
        """用一个短窗口的平均回报更新 Q 表，降低单代噪声。"""
        if not pending:
            return
        for idx, (state, action, _, _) in enumerate(pending):
            tail_rewards = [reward for _, _, reward, _ in pending[idx:]]
            delayed_reward = float(np.mean(tail_rewards))
            self.agent.update(
                state=state,
                action=action,
                reward=delayed_reward,
                next_state=window_next_state,
            )
        pending.clear()

    def optimize(
        self,
        problem: ConstrainedProblem,
        seed: int,
        training: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        rng = np.random.default_rng(seed)

        population = problem.sample_uniform(rng, self.config.pop_size)
        evals = evaluate_population(problem, population)
        initial_constraint_tolerance = estimate_initial_constraint_tolerance(
            evals,
            self.config.constraint_relaxation_quantile,
        )

        best_feasible, best_violation, best_score, feasibility_rate = generation_statistics(
            evals,
            self.config.infeasible_penalty,
        )
        archive_solution, archive_eval, _ = update_strict_archive(population, evals)
        best_normalized_violation = self._population_best_normalized_violation(problem, population)
        archive_normalized_violation = float(problem.normalized_violation(archive_solution))
        initial_diversity = population_diversity(problem, population)
        task_metadata = self.state_encoder.build_task_metadata(problem)
        state = self.state_encoder.encode(
            progress=0.0,
            feasibility_rate=feasibility_rate,
            improvement=0.0,
            violation=self._state_violation_signal(best_violation, best_normalized_violation),
            task_metadata=task_metadata,
            action_success_rate=0.0,
            population_diversity=initial_diversity,
            archive_improvement=0.0,
            tolerance_ratio=1.0 if initial_constraint_tolerance > 1e-12 else 0.0,
        )

        history: list[GenerationSnapshot] = []
        pending_updates: list[tuple[str, int, float, str]] = []

        for gen in range(1, self.config.generations + 1):
            progress = (gen - 1) / self.config.generations
            selection = self._select_action_info(
                state=state,
                progress=progress,
                feasibility_rate=feasibility_rate,
                best_violation=best_violation,
                training=training,
                rng=rng,
            )
            action = self.actions[selection.action_index]

            prev_best_score = best_score
            prev_best_violation = best_violation
            prev_best_normalized_violation = best_normalized_violation
            prev_feasibility_rate = feasibility_rate
            prev_archive_score = archive_eval.score(self.config.infeasible_penalty)
            prev_archive_normalized_violation = archive_normalized_violation
            prev_archive_feasible = bool(archive_eval.feasible)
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
                action=action,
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
            archive_score = archive_eval.score(self.config.infeasible_penalty)
            archive_normalized_violation = float(problem.normalized_violation(archive_solution))

            best_feasible, best_violation, best_score, feasibility_rate = generation_statistics(
                evals,
                self.config.infeasible_penalty,
            )
            best_normalized_violation = self._population_best_normalized_violation(problem, population)

            reward = self._compute_reward(
                prev_best_score=prev_best_score,
                best_score=best_score,
                prev_best_violation=prev_best_violation,
                best_violation=best_violation,
                prev_best_normalized_violation=prev_best_normalized_violation,
                best_normalized_violation=best_normalized_violation,
                prev_feasibility_rate=prev_feasibility_rate,
                feasibility_rate=feasibility_rate,
                prev_archive_score=prev_archive_score,
                archive_score=archive_score,
                prev_archive_normalized_violation=prev_archive_normalized_violation,
                archive_normalized_violation=archive_normalized_violation,
                prev_archive_feasible=prev_archive_feasible,
                archive_feasible=bool(archive_eval.feasible),
                archive_updated=archive_updated,
            )
            tolerance_ratio = (
                constraint_tolerance / initial_constraint_tolerance
                if initial_constraint_tolerance > 1e-12
                else 0.0
            )
            current_diversity = population_diversity(problem, population)

            next_state = self.state_encoder.encode(
                progress=gen / self.config.generations,
                feasibility_rate=feasibility_rate,
                improvement=reward.improvement_signal,
                violation=self._state_violation_signal(best_violation, best_normalized_violation),
                task_metadata=task_metadata,
                action_success_rate=evo_stats.accepted_rate,
                population_diversity=current_diversity,
                archive_improvement=reward.archive_signal,
                tolerance_ratio=tolerance_ratio,
            )

            if training:
                pending_updates.append((state, selection.action_index, reward.total, next_state))
                if len(pending_updates) >= self.reward_update_interval:
                    self._flush_pending_updates(pending_updates, next_state)

            snapshot = GenerationSnapshot(
                generation=gen,
                best_feasible_objective=best_feasible,
                best_violation=best_violation,
                best_score=best_score,
                feasibility_rate=feasibility_rate,
                archive_best_objective=float(archive_eval.objective),
                archive_best_violation=float(archive_eval.violation),
                archive_score=float(archive_score),
                archive_feasible=bool(archive_eval.feasible),
                archive_updated=archive_updated,
                action_label=action.label,
                action_index=selection.action_index,
                state=state,
                next_state=next_state,
                reward_total=reward.total,
                reward_improvement=reward.improvement_component,
                reward_feasibility=reward.feasibility_component,
                reward_violation=reward.violation_component,
                reward_archive=reward.archive_component,
                accepted_rate=evo_stats.accepted_rate,
                repair_attempt_rate=evo_stats.repair_attempt_rate,
                repair_success_rate=evo_stats.repair_success_rate,
                population_diversity=current_diversity,
                action_success_rate=evo_stats.accepted_rate,
                constraint_tolerance=constraint_tolerance,
                constraint_tolerance_ratio=tolerance_ratio,
                used_fallback=selection.used_fallback,
                used_heuristic=selection.used_heuristic,
                used_phase_safe=selection.used_phase_safe,
                used_transfer_guard=selection.used_transfer_guard,
                selection_source=selection.source,
            )
            history.append(snapshot)
            if progress_callback is not None:
                progress_callback(snapshot)
            state = next_state

        if training:
            self._flush_pending_updates(pending_updates, state)
            self.agent.decay_epsilon()

        return OptimizationResult(
            algorithm=self.name,
            task_name=problem.name,
            seed=seed,
            best_solution=archive_solution.copy(),
            best_eval=archive_eval,
            history=history,
        )
