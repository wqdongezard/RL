from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.algorithms.base import CDEAction
from src.algorithms.cde import CDEConfig, CDEOptimizer
from src.algorithms.rl_cde import (
    PolicyGuidanceConfig,
    RLAblationConfig,
    RLCDEOptimizer,
    RewardWeights,
)
from src.benchmarks.registry import KNOWN_OPTIMA, build_tasks
from src.core.problem import ConstrainedProblem
from src.core.types import GenerationSnapshot
from src.experiments.metrics import (
    AlgoStats,
    PIR_DENOMINATOR_FLOOR,
    PIR_TRIM_RATIO,
    SignificanceResult,
    group_by_task_and_algo,
    is_meaningful_score_difference,
    pair_scores_by_seed,
    paired_significance_summary,
    performance_improvement_rate,
    safe_relative_error,
    summarize_algorithm,
    trimmed_mean,
)
from src.experiments.report import (
    plot_convergence,
    plot_improvement_bars,
    plot_significance,
    write_dual_markdown_reports,
)
from src.rl.q_agent import QLearningConfig, TabularQAgent
from src.rl.state_encoder import StateEncoder
from src.utils.config import load_json, save_json
from src.utils.io import ensure_dir, write_csv


@dataclass
class RunnerOutputs:
    raw_csv: Path
    summary_json: Path
    report_md: Path
    report_zh_md: Path
    report_en_md: Path
    q_table_json: Path
    resolved_config_json: Path
    config_snapshot_json: Path | None = None
    diagnostics_json: Path | None = None


@dataclass
class ExperimentTaskSplits:
    train: List[str]
    validation: List[str]
    test: List[str]
    legacy_shared_tasks: bool


@dataclass
class ValidationSelectionConfig:
    enabled: bool = False
    metric: str = 'avg_relative_improvement_pct'
    interval_episodes: int = 100
    seeds: List[int] = field(default_factory=list)


@dataclass
class ValidationCheckpoint:
    episode: int
    metric_value: float
    summary: dict
    q_table_payload: dict


@dataclass
class TaskSamplingConfig:
    strategy: str = 'balanced'
    warmup_cycles: int = 1
    ema_alpha: float = 0.25
    min_weight: float = 0.50
    unseen_bonus: float = 1.00
    failure_bonus: float = 2.00
    population_feasible_weight: float = 1.25
    normalized_violation_weight: float = 4.00
    negative_reward_weight: float = 1.50


@dataclass
class TaskTrainingFeedback:
    episodes: int = 0
    ema_archive_feasible: float = 0.0
    ema_population_feasible_rate: float = 0.0
    ema_normalized_violation: float = 0.0
    ema_reward: float = 0.0


@dataclass
class EvaluationBundle:
    split_name: str
    task_names: List[str]
    records: List[dict]
    histories: Dict[str, Dict[str, List[List[GenerationSnapshot]]]]
    policy_runs: Dict[str, List[dict]]
    task_metadata: Dict[str, dict]


class ExperimentRunner:
    """Run protocol-oriented CDE vs RL-CDE experiments."""

    challenger_label = 'RL-CDE'
    _Q_LEARNING_MODES = {
        'rl_cde_full',
        'rl_cde_no_violation_reward',
        'rl_cde_no_feasibility_reward',
        'rl_cde_no_policy_guidance',
    }
    _VALID_ABLATION_MODES = {
        'baseline_cde',
        'rl_cde_full',
        'rl_cde_heuristic_only',
        'rl_cde_no_violation_reward',
        'rl_cde_no_feasibility_reward',
        'rl_cde_no_policy_guidance',
        'rl_cde_fixed_action',
    }

    def __init__(self, config: dict, config_path: str) -> None:
        self.config = config
        self.config_path = config_path
        self.config_file = Path(config_path).resolve()

        exp = config.get('experiment', {})
        opt = config.get('optimizer', {})
        rl = config.get('rl', {})
        log_cfg = config.get('logging', {})
        stats_cfg = config.get('statistics', {})

        self.task_splits = self._parse_task_splits(exp)
        self.optimizer_backend = str(opt.get('backend', 'numpy')).strip().lower()
        if self.optimizer_backend not in {'numpy', 'evox'}:
            raise ValueError("optimizer.backend must be either 'numpy' or 'evox'")
        self.optimizer_device = str(opt.get('device', 'cpu')).strip().lower()
        self.eval_seeds = [int(seed) for seed in exp.get('seeds', [0, 1, 2, 3, 4])]
        self.validation_seeds = [int(seed) for seed in exp.get('validation_seeds', self.eval_seeds)]
        self.base_seed = int(exp.get('base_seed', 2026))
        self.train_episodes = int(rl.get('train_episodes', 0))
        self.bootstrap_resamples = int(stats_cfg.get('bootstrap_resamples', 2000))
        self.bootstrap_seed = int(stats_cfg.get('bootstrap_seed', self.base_seed + 17))

        output_dir = Path(str(exp.get('output_dir', 'outputs')))
        self.legacy_output_dir = self._resolve_output_dir(output_dir)
        self.output_dir = ensure_dir(self._make_timestamped_output_dir(self.legacy_output_dir))
        self.figure_dir = ensure_dir(self.output_dir / 'figures')
        self.q_table_path = self.output_dir / str(rl.get('q_table_file', 'q_table.json'))
        self.resolved_config_path = self.output_dir / 'resolved_config.json'
        self.config_snapshot_path = self.output_dir / 'config_snapshot.json'
        self.policy_diagnostics_path = self.output_dir / 'policy_diagnostics.json'
        self.validation_summary_path = self.output_dir / 'validation_summary.json'
        self.validation_history_path = self.output_dir / 'validation_checkpoints.json'
        self.best_validation_q_table_path = self.output_dir / 'best_validation_q_table.json'

        infeasible_penalty = float(exp.get('infeasible_penalty', 1_000_000.0))
        self.cde_config = CDEConfig(
            pop_size=int(opt.get('pop_size', 80)),
            generations=int(opt.get('generations', 200)),
            elite_fraction=float(opt.get('elite_fraction', 0.2)),
            infeasible_penalty=infeasible_penalty,
            constraint_relaxation_quantile=float(opt.get('constraint_relaxation_quantile', 0.25)),
            constraint_relaxation_ratio=float(opt.get('constraint_relaxation_ratio', 0.50)),
            constraint_relaxation_power=float(opt.get('constraint_relaxation_power', 2.0)),
        )

        self.logging_enabled = bool(log_cfg.get('enabled', True))
        self.log_generation_interval = int(
            log_cfg.get('generation_interval', max(1, self.cde_config.generations // 6))
        )
        self.show_training_progress = bool(log_cfg.get('show_training_progress', True))
        self.show_evaluation_progress = bool(log_cfg.get('show_evaluation_progress', True))
        self.task_sampling_config = self._parse_task_sampling_config(rl)
        self.training_task_sampling = self.task_sampling_config.strategy
        self.load_existing_q_table = bool(rl.get('load_existing_q_table', True))
        self.training_wall_clock_time_sec = 0.0
        self.evaluation_wall_clock_time_sec = 0.0
        self.training_task_feedback_summary: dict[str, dict] = {}

        baseline_action = self._parse_action(opt.get('baseline_action', {}), default_label='baseline')
        self.cde_optimizer = CDEOptimizer(self.cde_config, baseline_action)

        rl_actions = [
            self._parse_action(raw_action, default_label=f'a{idx}')
            for idx, raw_action in enumerate(rl.get('action_space', []))
        ]
        self.include_baseline_action = bool(rl.get('include_baseline_action', True))
        actions, baseline_action_index = self._compose_action_space(baseline_action, rl_actions)

        q_cfg = rl.get('q_learning', {})
        q_config = QLearningConfig(
            learning_rate=float(q_cfg.get('learning_rate', 0.15)),
            gamma=float(q_cfg.get('gamma', 0.95)),
            epsilon=float(q_cfg.get('epsilon', 0.25)),
            epsilon_min=float(q_cfg.get('epsilon_min', 0.03)),
            epsilon_decay=float(q_cfg.get('epsilon_decay', 0.99)),
        )
        self.agent = self._build_agent(len(actions), q_config)

        enc = rl.get('state_encoder', {})
        self.state_encoder = StateEncoder(
            progress_bins=int(enc.get('progress_bins', 10)),
            feasibility_bins=int(enc.get('feasibility_bins', 6)),
            improvement_bins=int(enc.get('improvement_bins', 7)),
            violation_bins=int(enc.get('violation_bins', 1)),
            violation_log_lower=float(enc.get('violation_log_lower', -12.0)),
            violation_log_upper=float(enc.get('violation_log_upper', 6.0)),
            task_meta_features=tuple(enc.get('task_meta_features', [])),
            dim_bins=int(enc.get('dim_bins', 1)),
            constraint_count_bins=int(enc.get('constraint_count_bins', 1)),
            eq_ratio_bins=int(enc.get('eq_ratio_bins', 1)),
            scale_bins=int(enc.get('scale_bins', 1)),
            dim_upper=float(enc.get('dim_upper', 30.0)),
            constraint_count_upper=float(enc.get('constraint_count_upper', 50.0)),
            task_scale_log_lower=float(enc.get('task_scale_log_lower', -6.0)),
            task_scale_log_upper=float(enc.get('task_scale_log_upper', 8.0)),
            action_success_bins=int(enc.get('action_success_bins', 1)),
            diversity_bins=int(enc.get('diversity_bins', 1)),
            archive_improvement_bins=int(enc.get('archive_improvement_bins', 1)),
            tolerance_bins=int(enc.get('tolerance_bins', 1)),
            diversity_upper=float(enc.get('diversity_upper', 0.35)),
        )

        reward_cfg = rl.get('reward_weights', {})
        reward_weights = RewardWeights(
            improvement=float(reward_cfg.get('improvement', 1.0)),
            feasibility=float(reward_cfg.get('feasibility', 0.35)),
            violation=float(reward_cfg.get('violation', 0.25)),
            archive=float(reward_cfg.get('archive', 0.35)),
        )

        guidance_cfg = rl.get('policy_guidance', {})
        policy_guidance = PolicyGuidanceConfig(
            fallback_on_unseen=bool(guidance_cfg.get('fallback_on_unseen', True)),
            min_q_gap=float(guidance_cfg.get('min_q_gap', 0.05)),
            enable_phase_safe_mask=bool(guidance_cfg.get('enable_phase_safe_mask', True)),
            neighbor_top_k=int(guidance_cfg.get('neighbor_top_k', 8)),
            neighbor_min_exact_matches=int(guidance_cfg.get('neighbor_min_exact_matches', 2)),
            negative_transfer_guard=bool(guidance_cfg.get('negative_transfer_guard', False)),
            guard_unseen_states=bool(guidance_cfg.get('guard_unseen_states', True)),
            guard_uncertain_q=bool(guidance_cfg.get('guard_uncertain_q', True)),
            guard_allow_late_stable_refine=bool(guidance_cfg.get('guard_allow_late_stable_refine', True)),
            guard_phase_safe_q_gap=bool(guidance_cfg.get('guard_phase_safe_q_gap', False)),
            phase_safe_refine_start=float(guidance_cfg.get('phase_safe_refine_start', 0.65)),
            phase_safe_stable_refine_start=float(guidance_cfg.get('phase_safe_stable_refine_start', 0.75)),
        )

        ablation_cfg = rl.get('ablation', {})
        self.ablation_mode = str(ablation_cfg.get('mode', 'rl_cde_full')).strip().lower()
        if self.ablation_mode not in self._VALID_ABLATION_MODES:
            raise ValueError(f'Unsupported ablation mode: {self.ablation_mode}')
        fixed_action_index = self._resolve_fixed_action_index(ablation_cfg, actions)
        self.rl_ablation = RLAblationConfig(
            mode=self.ablation_mode,
            fixed_action_index=fixed_action_index,
        )
        reward_weights = self._apply_ablation_to_reward_weights(reward_weights)
        policy_guidance = self._apply_ablation_to_policy_guidance(policy_guidance)

        self.rl_optimizer = RLCDEOptimizer(
            config=self.cde_config,
            actions=actions,
            agent=self.agent,
            state_encoder=self.state_encoder,
            reward_weights=reward_weights,
            baseline_action_index=baseline_action_index,
            policy_guidance=policy_guidance,
            ablation=self.rl_ablation,
            reward_update_interval=int(rl.get('reward_update_interval', rl.get('temporal_credit_window', 1))),
        )
        if self.optimizer_backend == 'evox':
            from src.evox_adapter.backend import build_evox_optimizers

            self.cde_optimizer, self.rl_optimizer = build_evox_optimizers(
                config=self.cde_config,
                baseline_action=baseline_action,
                actions=actions,
                agent=self.agent,
                state_encoder=self.state_encoder,
                reward_weights=reward_weights,
                baseline_action_index=baseline_action_index,
                policy_guidance=policy_guidance,
                ablation=self.rl_ablation,
                reward_update_interval=int(rl.get('reward_update_interval', rl.get('temporal_credit_window', 1))),
                device=self.optimizer_device,
            )

        self.validation_config = self._parse_validation_config(rl.get('model_selection', {}))
        self.validation_selection_info: dict = {
            'enabled': self.validation_config.enabled,
            'metric': self.validation_config.metric,
            'interval_episodes': self.validation_config.interval_episodes,
            'seeds': list(self.validation_config.seeds),
            'best_episode': None,
            'best_metric_value': None,
            'best_rl_effect': None,
            'best_summary_file': None,
            'checkpoints': [],
        }

    @staticmethod
    def _normalize_name_list(raw_values: Sequence[object] | None) -> List[str]:
        values = raw_values or []
        cleaned = []
        for value in values:
            text = str(value).strip()
            if text:
                cleaned.append(text)
        deduped: List[str] = []
        seen = set()
        for value in cleaned:
            if value in seen:
                continue
            seen.add(value)
            deduped.append(value)
        return deduped

    def _parse_task_splits(self, exp: dict) -> ExperimentTaskSplits:
        shared_tasks = self._normalize_name_list(exp.get('task_names', []))
        train_tasks = self._normalize_name_list(exp.get('train_task_names', []))
        validation_tasks = self._normalize_name_list(exp.get('validation_task_names', []))
        test_tasks = self._normalize_name_list(exp.get('test_task_names', []))
        explicit_split = bool(train_tasks or validation_tasks or test_tasks)

        if not explicit_split:
            if not shared_tasks:
                raise ValueError('experiment.task_names must not be empty when no explicit task split is provided')
            return ExperimentTaskSplits(
                train=list(shared_tasks),
                validation=list(shared_tasks),
                test=list(shared_tasks),
                legacy_shared_tasks=True,
            )

        if not train_tasks:
            raise ValueError('experiment.train_task_names must not be empty when using explicit task splits')
        if not test_tasks:
            raise ValueError('experiment.test_task_names must not be empty when using explicit task splits')

        overlap_pairs = [
            ('train', set(train_tasks), 'validation', set(validation_tasks)),
            ('train', set(train_tasks), 'test', set(test_tasks)),
            ('validation', set(validation_tasks), 'test', set(test_tasks)),
        ]
        for left_name, left_values, right_name, right_values in overlap_pairs:
            overlap = sorted(left_values.intersection(right_values))
            if overlap:
                raise ValueError(
                    f'Explicit task splits must be disjoint, but {left_name}/{right_name} overlap on {overlap}'
                )

        return ExperimentTaskSplits(
            train=train_tasks,
            validation=validation_tasks,
            test=test_tasks,
            legacy_shared_tasks=False,
        )

    def _parse_validation_config(self, raw: dict) -> ValidationSelectionConfig:
        enabled = bool(raw.get('enabled', False))
        metric = str(raw.get('metric', 'avg_relative_improvement_pct')).strip()
        interval_episodes = int(raw.get('interval_episodes', max(1, self.train_episodes // 5 or 1)))
        seeds = [int(seed) for seed in raw.get('seeds', self.validation_seeds)]

        if enabled and not self.task_splits.validation:
            raise ValueError('Validation model selection is enabled, but validation_task_names is empty')
        if enabled and interval_episodes <= 0:
            raise ValueError('rl.model_selection.interval_episodes must be positive')

        return ValidationSelectionConfig(
            enabled=enabled,
            metric=metric or 'avg_relative_improvement_pct',
            interval_episodes=max(1, interval_episodes),
            seeds=seeds,
        )

    def _parse_task_sampling_config(self, rl: dict) -> TaskSamplingConfig:
        raw = rl.get('task_sampling_config', {})
        strategy = str(rl.get('task_sampling', raw.get('strategy', 'balanced'))).strip().lower()
        valid = {'balanced', 'random', 'difficulty_weighted'}
        if strategy not in valid:
            raise ValueError(f'Unsupported rl.task_sampling strategy: {strategy}')
        return TaskSamplingConfig(
            strategy=strategy,
            warmup_cycles=max(1, int(raw.get('warmup_cycles', 1))),
            ema_alpha=float(np.clip(raw.get('ema_alpha', 0.25), 0.01, 1.0)),
            min_weight=float(max(0.05, raw.get('min_weight', 0.50))),
            unseen_bonus=float(max(0.0, raw.get('unseen_bonus', 1.00))),
            failure_bonus=float(max(0.0, raw.get('failure_bonus', 2.00))),
            population_feasible_weight=float(max(0.0, raw.get('population_feasible_weight', 1.25))),
            normalized_violation_weight=float(max(0.0, raw.get('normalized_violation_weight', 4.00))),
            negative_reward_weight=float(max(0.0, raw.get('negative_reward_weight', 1.50))),
        )

    def _resolve_fixed_action_index(self, ablation_cfg: dict, actions: List[CDEAction]) -> int | None:
        raw_index = ablation_cfg.get('fixed_action_index')
        if raw_index is not None:
            idx = int(raw_index)
            return max(0, min(idx, len(actions) - 1))

        raw_label = str(ablation_cfg.get('fixed_action_label', '')).strip()
        if raw_label:
            for idx, action in enumerate(actions):
                if action.label == raw_label:
                    return idx
            raise ValueError(f'Unknown fixed action label: {raw_label}')
        return None

    def _apply_ablation_to_reward_weights(self, reward_weights: RewardWeights) -> RewardWeights:
        reward_weights = copy.deepcopy(reward_weights)
        if self.ablation_mode == 'rl_cde_no_violation_reward':
            reward_weights.violation = 0.0
        if self.ablation_mode == 'rl_cde_no_feasibility_reward':
            reward_weights.feasibility = 0.0
        return reward_weights

    def _apply_ablation_to_policy_guidance(self, policy_guidance: PolicyGuidanceConfig) -> PolicyGuidanceConfig:
        policy_guidance = copy.deepcopy(policy_guidance)
        if self.ablation_mode == 'rl_cde_no_policy_guidance':
            policy_guidance.fallback_on_unseen = False
            policy_guidance.min_q_gap = 0.0
            policy_guidance.enable_phase_safe_mask = False
            policy_guidance.negative_transfer_guard = False
            policy_guidance.guard_phase_safe_q_gap = False
        return policy_guidance

    def _build_agent(self, action_size: int, q_config: QLearningConfig) -> TabularQAgent:
        if self.load_existing_q_table:
            for candidate in self._candidate_q_table_paths():
                if not candidate.exists():
                    continue
                payload = load_json(candidate, default={})
                if isinstance(payload, dict) and payload.get('action_size') == action_size:
                    return TabularQAgent.from_dict(payload)
        return TabularQAgent(action_size=action_size, config=q_config)

    def _resolve_output_dir(self, raw_output_dir: Path) -> Path:
        if raw_output_dir.is_absolute():
            return raw_output_dir

        anchor = self.config_file.parent
        if anchor.name.lower() == 'configs' and anchor.parent != anchor:
            anchor = anchor.parent
        return (anchor / raw_output_dir).resolve()

    @staticmethod
    def _sanitize_output_label(label: str) -> str:
        cleaned = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '_' for ch in label).strip('_')
        return cleaned or 'run'

    def _make_timestamped_output_dir(self, resolved_output_dir: Path) -> Path:
        parent = ensure_dir(resolved_output_dir.parent)
        label = self._sanitize_output_label(resolved_output_dir.name)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        candidate = parent / f'{stamp}_{label}'
        suffix = 1
        while candidate.exists():
            candidate = parent / f'{stamp}_{label}_{suffix:02d}'
            suffix += 1
        return candidate

    def _candidate_q_table_paths(self) -> List[Path]:
        q_tables: List[Path] = [self.q_table_path]

        legacy_q_table = self.legacy_output_dir / self.q_table_path.name
        if legacy_q_table not in q_tables:
            q_tables.append(legacy_q_table)

        label = self._sanitize_output_label(self.legacy_output_dir.name)
        siblings = sorted(
            (
                path
                for path in self.legacy_output_dir.parent.iterdir()
                if path.is_dir() and path != self.output_dir and (path.name == label or f'_{label}' in path.name)
            ),
            key=lambda path: path.name,
            reverse=True,
        )
        for path in siblings:
            candidate = path / self.q_table_path.name
            if candidate not in q_tables:
                q_tables.append(candidate)

        return q_tables

    @staticmethod
    def _parse_action(raw: dict, default_label: str) -> CDEAction:
        return CDEAction(
            label=str(raw.get('label', default_label)),
            F=float(raw.get('F', 0.65)),
            CR=float(raw.get('CR', 0.90)),
            local_search_prob=float(raw.get('local_search_prob', 0.10)),
            local_search_sigma=float(raw.get('local_search_sigma', 0.04)),
            repair_prob=float(raw.get('repair_prob', raw.get('constraint_repair_prob', 0.0))),
            repair_attempts=int(raw.get('repair_attempts', raw.get('constraint_repair_attempts', 0))),
            repair_sigma=float(raw.get('repair_sigma', raw.get('constraint_repair_sigma', 0.0))),
            repair_blend=float(raw.get('repair_blend', raw.get('constraint_repair_blend', 0.35))),
        )

    @staticmethod
    def _default_stable_refine_action() -> CDEAction:
        return CDEAction(
            label='stable_refine',
            F=0.30,
            CR=0.95,
            local_search_prob=0.08,
            local_search_sigma=0.006,
            repair_prob=0.05,
            repair_attempts=2,
            repair_sigma=0.004,
            repair_blend=0.25,
        )

    @staticmethod
    def _action_to_dict(action: CDEAction) -> dict:
        return {
            'label': action.label,
            'F': float(action.F),
            'CR': float(action.CR),
            'local_search_prob': float(action.local_search_prob),
            'local_search_sigma': float(action.local_search_sigma),
            'repair_prob': float(action.repair_prob),
            'repair_attempts': int(action.repair_attempts),
            'repair_sigma': float(action.repair_sigma),
            'repair_blend': float(action.repair_blend),
        }

    @staticmethod
    def _same_action(a: CDEAction, b: CDEAction, tol: float = 1e-12) -> bool:
        return (
            abs(a.F - b.F) <= tol
            and abs(a.CR - b.CR) <= tol
            and abs(a.local_search_prob - b.local_search_prob) <= tol
            and abs(a.local_search_sigma - b.local_search_sigma) <= tol
            and abs(a.repair_prob - b.repair_prob) <= tol
            and int(a.repair_attempts) == int(b.repair_attempts)
            and abs(a.repair_sigma - b.repair_sigma) <= tol
            and abs(a.repair_blend - b.repair_blend) <= tol
        )

    def _compose_action_space(
        self,
        baseline_action: CDEAction,
        rl_actions: List[CDEAction],
    ) -> Tuple[List[CDEAction], int]:
        actions = list(rl_actions)
        if not actions:
            actions = [baseline_action]
            return actions, 0

        stable_refine = self._default_stable_refine_action()
        if not any(action.label == stable_refine.label or self._same_action(action, stable_refine) for action in actions):
            actions.append(stable_refine)

        for idx, action in enumerate(actions):
            if self._same_action(action, baseline_action):
                return actions, idx

        if self.include_baseline_action:
            actions = [baseline_action, *actions]
            return actions, 0

        return actions, 0

    def _build_resolved_config_payload(self) -> dict:
        payload = copy.deepcopy(self.config)
        exp = payload.setdefault('experiment', {})
        exp['train_task_names'] = list(self.task_splits.train)
        exp['validation_task_names'] = list(self.task_splits.validation)
        exp['test_task_names'] = list(self.task_splits.test)
        exp['validation_seeds'] = list(self.validation_seeds)
        exp['resolved_output_dir'] = str(self.output_dir)

        rl_cfg = payload.setdefault('rl', {})
        rl_cfg['task_sampling'] = self.training_task_sampling
        rl_cfg['composed_action_space'] = [self._action_to_dict(action) for action in self.rl_optimizer.actions]
        rl_cfg['reward_update_interval'] = self.rl_optimizer.reward_update_interval
        policy_guidance_cfg = rl_cfg.setdefault('policy_guidance', {})
        policy_guidance_cfg['fallback_on_unseen'] = self.rl_optimizer.policy_guidance.fallback_on_unseen
        policy_guidance_cfg['min_q_gap'] = self.rl_optimizer.policy_guidance.min_q_gap
        policy_guidance_cfg['enable_phase_safe_mask'] = self.rl_optimizer.policy_guidance.enable_phase_safe_mask
        policy_guidance_cfg['neighbor_top_k'] = self.rl_optimizer.policy_guidance.neighbor_top_k
        policy_guidance_cfg['neighbor_min_exact_matches'] = self.rl_optimizer.policy_guidance.neighbor_min_exact_matches
        policy_guidance_cfg['negative_transfer_guard'] = self.rl_optimizer.policy_guidance.negative_transfer_guard
        policy_guidance_cfg['guard_unseen_states'] = self.rl_optimizer.policy_guidance.guard_unseen_states
        policy_guidance_cfg['guard_uncertain_q'] = self.rl_optimizer.policy_guidance.guard_uncertain_q
        policy_guidance_cfg['guard_allow_late_stable_refine'] = (
            self.rl_optimizer.policy_guidance.guard_allow_late_stable_refine
        )
        policy_guidance_cfg['guard_phase_safe_q_gap'] = self.rl_optimizer.policy_guidance.guard_phase_safe_q_gap
        policy_guidance_cfg['phase_safe_refine_start'] = self.rl_optimizer.policy_guidance.phase_safe_refine_start
        policy_guidance_cfg['phase_safe_stable_refine_start'] = (
            self.rl_optimizer.policy_guidance.phase_safe_stable_refine_start
        )
        ablation_cfg = rl_cfg.setdefault('ablation', {})
        ablation_cfg['mode'] = self.rl_ablation.mode
        ablation_cfg['fixed_action_index'] = self.rl_ablation.fixed_action_index
        if self.rl_ablation.fixed_action_index is not None:
            ablation_cfg['fixed_action_label'] = self.rl_optimizer.actions[self.rl_ablation.fixed_action_index].label

        task_sampling_cfg = rl_cfg.setdefault('task_sampling_config', {})
        task_sampling_cfg['strategy'] = self.task_sampling_config.strategy
        task_sampling_cfg['warmup_cycles'] = self.task_sampling_config.warmup_cycles
        task_sampling_cfg['ema_alpha'] = self.task_sampling_config.ema_alpha
        task_sampling_cfg['min_weight'] = self.task_sampling_config.min_weight
        task_sampling_cfg['unseen_bonus'] = self.task_sampling_config.unseen_bonus
        task_sampling_cfg['failure_bonus'] = self.task_sampling_config.failure_bonus
        task_sampling_cfg['population_feasible_weight'] = self.task_sampling_config.population_feasible_weight
        task_sampling_cfg['normalized_violation_weight'] = self.task_sampling_config.normalized_violation_weight
        task_sampling_cfg['negative_reward_weight'] = self.task_sampling_config.negative_reward_weight

        model_selection_cfg = rl_cfg.setdefault('model_selection', {})
        model_selection_cfg['enabled'] = self.validation_config.enabled
        model_selection_cfg['metric'] = self.validation_config.metric
        model_selection_cfg['interval_episodes'] = self.validation_config.interval_episodes
        model_selection_cfg['seeds'] = list(self.validation_config.seeds)

        stats_cfg = payload.setdefault('statistics', {})
        stats_cfg['bootstrap_resamples'] = self.bootstrap_resamples
        stats_cfg['bootstrap_seed'] = self.bootstrap_seed

        payload['resolved'] = {
            'output_dir': str(self.output_dir),
            'q_table_path': str(self.q_table_path),
            'optimizer_backend': self.optimizer_backend,
            'optimizer_device': self.optimizer_device,
            'state_encoder': self._state_encoder_summary(),
        }
        return payload

    def _save_resolved_config(self) -> None:
        save_json(self.resolved_config_path, self._build_resolved_config_payload())
        save_json(
            self.config_snapshot_path,
            {
                'source_config_path': self.config_path,
                'captured_at': datetime.now().isoformat(timespec='seconds'),
                'config': copy.deepcopy(self.config),
            },
        )

    def _policy_uses_q_learning(self) -> bool:
        return self.ablation_mode in self._Q_LEARNING_MODES

    @staticmethod
    def _fmt(value: float) -> str:
        if np.isnan(value):
            return 'nan'
        return f'{value:.4e}' if abs(value) < 1e-3 else f'{value:.6g}'

    def _should_log_generation(self, generation: int) -> bool:
        return (
            generation == 1
            or generation == self.cde_config.generations
            or generation % max(1, self.log_generation_interval) == 0
        )

    def _make_progress_callback(
        self,
        phase: str,
        algorithm: str,
        task: str,
        seed: int,
    ) -> Optional[Callable]:
        if not self.logging_enabled:
            return None

        def _cb(snapshot: GenerationSnapshot) -> None:
            if not self._should_log_generation(snapshot.generation):
                return
            print(
                (
                    f'[{phase}] {algorithm} task={task} seed={seed} '
                    f'gen={snapshot.generation}/{self.cde_config.generations} '
                    f'score={self._fmt(snapshot.best_score)} '
                    f'violation={self._fmt(snapshot.best_violation)} '
                    f'feasible_rate={snapshot.feasibility_rate:.1%} '
                    f'action={snapshot.action_label}'
                ),
                flush=True,
            )

        return _cb

    def _record(
        self,
        result,
        algorithm: str,
        task: str,
        seed: int,
        wall_clock_time_sec: float,
        split_name: str,
    ) -> dict:
        best_eval = result.best_eval
        reference = KNOWN_OPTIMA.get(task, {}).get('f', float('nan'))
        relative_error = safe_relative_error(best_eval.objective, reference) if best_eval.feasible else float('nan')
        final_feasible_rate = float(result.history[-1].feasibility_rate) if result.history else float(best_eval.feasible)
        function_evaluations = float(self.cde_config.pop_size * (self.cde_config.generations + 1))
        return {
            'algorithm': algorithm,
            'split': split_name,
            'task': task,
            'seed': seed,
            'best_objective': float(best_eval.objective),
            'best_violation': float(best_eval.violation),
            'feasible': int(1 if best_eval.feasible else 0),
            'final_feasible_rate': final_feasible_rate,
            'reference_objective': float(reference),
            'relative_error': float(relative_error),
            'function_evaluations': function_evaluations,
            'wall_clock_time_sec': float(wall_clock_time_sec),
            'final_score': float(best_eval.score(self.cde_config.infeasible_penalty)),
        }

    @staticmethod
    def _serialize_task_stats(task_stats: Dict[str, Dict[str, AlgoStats]]) -> dict:
        return {
            task: {
                algo: {
                    'mean_score': stats.mean_score,
                    'std_score': stats.std_score,
                    'score_cv': stats.score_cv,
                    'feasible_run_rate': stats.feasible_run_rate,
                    'mean_final_feasible_rate': stats.mean_final_feasible_rate,
                    'mean_best_violation': stats.mean_best_violation,
                    'max_best_violation': stats.max_best_violation,
                    'mean_objective_when_feasible': stats.mean_objective_when_feasible,
                    'mean_relative_error': stats.mean_relative_error,
                    'mean_wall_clock_time_sec': stats.mean_wall_clock_time_sec,
                    'mean_function_evaluations': stats.mean_function_evaluations,
                }
                for algo, stats in algo_map.items()
            }
            for task, algo_map in task_stats.items()
        }

    @staticmethod
    def _serialize_significance(significance: Dict[str, SignificanceResult]) -> dict:
        return {
            task: {
                'wins': sig.wins,
                'losses': sig.losses,
                'ties': sig.ties,
                'p_value': sig.p_value,
                'rank_biserial': sig.rank_biserial,
                'wilcoxon_statistic': sig.wilcoxon_statistic,
                'wilcoxon_p_value': sig.wilcoxon_p_value,
                'wilcoxon_method': sig.wilcoxon_method,
                'bootstrap_score_diff_mean': sig.bootstrap_score_diff_mean,
                'bootstrap_score_diff_ci_low': sig.bootstrap_score_diff_ci_low,
                'bootstrap_score_diff_ci_high': sig.bootstrap_score_diff_ci_high,
                'bootstrap_pir_ci_low': sig.bootstrap_pir_ci_low,
                'bootstrap_pir_ci_high': sig.bootstrap_pir_ci_high,
                'bootstrap_num_resamples': sig.bootstrap_num_resamples,
            }
            for task, sig in significance.items()
        }

    def _state_encoder_summary(self) -> dict:
        summary = self.state_encoder.describe()
        summary['actual_visited_states'] = len(self.agent.q_table)
        return summary

    @staticmethod
    def _snapshot_to_dict(snapshot: GenerationSnapshot) -> dict:
        return {
            'generation': int(snapshot.generation),
            'best_feasible_objective': float(snapshot.best_feasible_objective),
            'best_violation': float(snapshot.best_violation),
            'best_score': float(snapshot.best_score),
            'feasibility_rate': float(snapshot.feasibility_rate),
            'archive_best_objective': snapshot.archive_best_objective,
            'archive_best_violation': snapshot.archive_best_violation,
            'archive_score': snapshot.archive_score,
            'archive_feasible': snapshot.archive_feasible,
            'archive_updated': bool(snapshot.archive_updated),
            'action_label': snapshot.action_label,
            'action_index': snapshot.action_index,
            'state': snapshot.state,
            'next_state': snapshot.next_state,
            'reward_total': snapshot.reward_total,
            'reward_improvement': snapshot.reward_improvement,
            'reward_feasibility': snapshot.reward_feasibility,
            'reward_violation': snapshot.reward_violation,
            'reward_archive': snapshot.reward_archive,
            'accepted_rate': snapshot.accepted_rate,
            'repair_attempt_rate': snapshot.repair_attempt_rate,
            'repair_success_rate': snapshot.repair_success_rate,
            'population_diversity': snapshot.population_diversity,
            'action_success_rate': snapshot.action_success_rate,
            'constraint_tolerance': snapshot.constraint_tolerance,
            'constraint_tolerance_ratio': snapshot.constraint_tolerance_ratio,
            'used_fallback': bool(snapshot.used_fallback),
            'used_heuristic': bool(snapshot.used_heuristic),
            'used_phase_safe': bool(snapshot.used_phase_safe),
            'used_transfer_guard': bool(snapshot.used_transfer_guard),
            'selection_source': snapshot.selection_source,
        }

    @staticmethod
    def _normalize_counts(counts: Dict[str, int]) -> Dict[str, float]:
        total = sum(counts.values())
        if total <= 0:
            return {}
        return {key: value / total for key, value in counts.items()}

    def _phase_name(self, generation: int) -> str:
        progress = generation / max(1, self.cde_config.generations)
        if progress <= 1.0 / 3.0:
            return 'early'
        if progress <= 2.0 / 3.0:
            return 'middle'
        return 'late'

    def _build_policy_diagnostics(self, bundle: EvaluationBundle) -> dict:
        summary_tasks: Dict[str, dict] = {}
        detailed_tasks: Dict[str, dict] = {}

        for task_name in bundle.task_names:
            runs = bundle.policy_runs.get(task_name, [])
            action_counts: Dict[str, int] = {}
            phase_action_counts: Dict[str, Dict[str, int]] = {
                'early': {},
                'middle': {},
                'late': {},
            }
            source_counts: Dict[str, int] = {}
            rewards_total: List[float] = []
            rewards_improvement: List[float] = []
            rewards_feasibility: List[float] = []
            rewards_violation: List[float] = []
            rewards_archive: List[float] = []
            accepted_rates: List[float] = []
            repair_attempt_rates: List[float] = []
            repair_success_rates: List[float] = []
            diversity_values: List[float] = []
            archive_update_count = 0
            archive_feasible_count = 0
            fallback_count = 0
            heuristic_count = 0
            phase_safe_count = 0
            transfer_guard_count = 0
            total_steps = 0

            for run in runs:
                for snapshot in run.get('history', []):
                    label = str(snapshot.get('action_label') or 'unknown')
                    action_counts[label] = action_counts.get(label, 0) + 1
                    phase = self._phase_name(int(snapshot.get('generation', 0)))
                    phase_bucket = phase_action_counts.setdefault(phase, {})
                    phase_bucket[label] = phase_bucket.get(label, 0) + 1

                    source = str(snapshot.get('selection_source') or 'unknown')
                    source_counts[source] = source_counts.get(source, 0) + 1
                    total_steps += 1

                    fallback_count += int(bool(snapshot.get('used_fallback', False)))
                    heuristic_count += int(bool(snapshot.get('used_heuristic', False)))
                    phase_safe_count += int(bool(snapshot.get('used_phase_safe', False)))
                    transfer_guard_count += int(bool(snapshot.get('used_transfer_guard', False)))
                    archive_update_count += int(bool(snapshot.get('archive_updated', False)))
                    archive_feasible_count += int(bool(snapshot.get('archive_feasible', False)))

                    for key, bucket in (
                        ('reward_total', rewards_total),
                        ('reward_improvement', rewards_improvement),
                        ('reward_feasibility', rewards_feasibility),
                        ('reward_violation', rewards_violation),
                        ('reward_archive', rewards_archive),
                        ('accepted_rate', accepted_rates),
                        ('repair_attempt_rate', repair_attempt_rates),
                        ('repair_success_rate', repair_success_rates),
                        ('population_diversity', diversity_values),
                    ):
                        value = snapshot.get(key)
                        if value is not None:
                            bucket.append(float(value))

            summary_tasks[task_name] = {
                'task_metadata': bundle.task_metadata.get(task_name, {}),
                'num_runs': len(runs),
                'num_generations': total_steps,
                'action_counts': action_counts,
                'action_distribution': self._normalize_counts(action_counts),
                'phase_action_counts': phase_action_counts,
                'phase_action_distribution': {
                    phase: self._normalize_counts(counts)
                    for phase, counts in phase_action_counts.items()
                },
                'selection_source_counts': source_counts,
                'selection_source_distribution': self._normalize_counts(source_counts),
                'fallback_rate': fallback_count / max(1, total_steps),
                'heuristic_rate': heuristic_count / max(1, total_steps),
                'phase_safe_rate': phase_safe_count / max(1, total_steps),
                'transfer_guard_rate': transfer_guard_count / max(1, total_steps),
                'archive_update_rate': archive_update_count / max(1, total_steps),
                'archive_feasible_rate': archive_feasible_count / max(1, total_steps),
                'mean_reward_total': float(np.mean(rewards_total)) if rewards_total else 0.0,
                'mean_reward_improvement': float(np.mean(rewards_improvement)) if rewards_improvement else 0.0,
                'mean_reward_feasibility': float(np.mean(rewards_feasibility)) if rewards_feasibility else 0.0,
                'mean_reward_violation': float(np.mean(rewards_violation)) if rewards_violation else 0.0,
                'mean_reward_archive': float(np.mean(rewards_archive)) if rewards_archive else 0.0,
                'mean_accepted_rate': float(np.mean(accepted_rates)) if accepted_rates else 0.0,
                'mean_repair_attempt_rate': float(np.mean(repair_attempt_rates)) if repair_attempt_rates else 0.0,
                'mean_repair_success_rate': float(np.mean(repair_success_rates)) if repair_success_rates else 0.0,
                'mean_population_diversity': float(np.mean(diversity_values)) if diversity_values else 0.0,
            }
            detailed_tasks[task_name] = {
                'task_metadata': bundle.task_metadata.get(task_name, {}),
                'runs': runs,
            }

        return {
            'split': bundle.split_name,
            'ablation_mode': self.ablation_mode,
            'state_encoder': self._state_encoder_summary(),
            'summary': {
                'tasks': summary_tasks,
            },
            'tasks': detailed_tasks,
        }

    def _evaluate_split(
        self,
        split_name: str,
        task_names: Sequence[str],
        seeds: Sequence[int],
        collect_histories: bool,
        collect_policy_runs: bool,
        show_progress: bool,
    ) -> EvaluationBundle:
        tasks = build_tasks(task_names)
        histories: Dict[str, Dict[str, List[List[GenerationSnapshot]]]] = {
            'CDE': {task.name: [] for task in tasks},
            self.challenger_label: {task.name: [] for task in tasks},
        }
        policy_runs: Dict[str, List[dict]] = {task.name: [] for task in tasks}
        task_metadata = {task.name: task.task_metadata() for task in tasks}
        records: List[dict] = []

        if self.logging_enabled and show_progress:
            print(
                f'[{split_name}] tasks={len(tasks)} seeds={len(seeds)} generations={self.cde_config.generations}',
                flush=True,
            )

        for seed in seeds:
            run_seed = self.base_seed + int(seed)
            for task in tasks:
                if self.logging_enabled and show_progress:
                    print(f'[{split_name}] task={task.name} seed={seed}', flush=True)

                base_callback = self._make_progress_callback(split_name, 'CDE', task.name, int(seed)) if show_progress else None
                rl_callback = self._make_progress_callback(split_name, self.challenger_label, task.name, int(seed)) if show_progress else None

                baseline_start = perf_counter()
                baseline_result = self.cde_optimizer.optimize(
                    task,
                    seed=run_seed,
                    training=False,
                    progress_callback=base_callback,
                )
                baseline_elapsed = perf_counter() - baseline_start

                rl_start = perf_counter()
                rl_result = self.rl_optimizer.optimize(
                    task,
                    seed=run_seed,
                    training=False,
                    progress_callback=rl_callback,
                )
                rl_elapsed = perf_counter() - rl_start

                records.append(self._record(baseline_result, 'CDE', task.name, int(seed), baseline_elapsed, split_name))
                records.append(self._record(rl_result, self.challenger_label, task.name, int(seed), rl_elapsed, split_name))

                if collect_histories:
                    histories['CDE'][task.name].append(baseline_result.history)
                    histories[self.challenger_label][task.name].append(rl_result.history)
                if collect_policy_runs:
                    policy_runs[task.name].append(
                        {
                            'seed': int(seed),
                            'history': [self._snapshot_to_dict(snapshot) for snapshot in rl_result.history],
                        }
                    )

                if self.logging_enabled and show_progress:
                    baseline_score = baseline_result.best_eval.score(self.cde_config.infeasible_penalty)
                    rl_score = rl_result.best_eval.score(self.cde_config.infeasible_penalty)
                    improvement = performance_improvement_rate(baseline_score, rl_score)
                    print(
                        f'[{split_name}] task={task.name} seed={seed} | '
                        f'CDE={self._fmt(baseline_score)} RL={self._fmt(rl_score)} '
                        f'improvement={improvement:.2f}% | '
                        f'time=({baseline_elapsed:.3f}s,{rl_elapsed:.3f}s)',
                        flush=True,
                    )

        if not collect_histories:
            histories = {
                'CDE': {task.name: [] for task in tasks},
                self.challenger_label: {task.name: [] for task in tasks},
            }
        if not collect_policy_runs:
            policy_runs = {task.name: [] for task in tasks}

        return EvaluationBundle(
            split_name=split_name,
            task_names=[task.name for task in tasks],
            records=records,
            histories=histories,
            policy_runs=policy_runs,
            task_metadata=task_metadata,
        )

    def build_statistics(
        self,
        records: List[dict],
    ) -> Tuple[Dict[str, Dict[str, AlgoStats]], Dict[str, SignificanceResult]]:
        grouped = group_by_task_and_algo(records)
        task_stats: Dict[str, Dict[str, AlgoStats]] = {}
        significance: Dict[str, SignificanceResult] = {}

        for task, algo_map in grouped.items():
            baseline_rows = algo_map.get('CDE', [])
            rl_rows = algo_map.get(self.challenger_label, [])
            if not baseline_rows or not rl_rows:
                continue

            task_stats[task] = {
                'CDE': summarize_algorithm(baseline_rows),
                self.challenger_label: summarize_algorithm(rl_rows),
            }

            baseline_scores, rl_scores = pair_scores_by_seed(baseline_rows, rl_rows)
            task_seed = self.bootstrap_seed + sum(ord(ch) for ch in task)
            significance[task] = paired_significance_summary(
                baseline_scores,
                rl_scores,
                bootstrap_resamples=self.bootstrap_resamples,
                bootstrap_seed=task_seed,
            )

        return task_stats, significance

    @staticmethod
    def summarize_rl_effect(
        task_stats: Dict[str, Dict[str, AlgoStats]],
        significance: Dict[str, SignificanceResult],
    ) -> dict:
        tasks = sorted(task_stats.keys())
        if not tasks:
            return {
                'improved_tasks': 0,
                'worse_tasks': 0,
                'neutral_tasks': 0,
                'total_tasks': 0,
                'successful_transfer_rate': 0.0,
                'negative_transfer_rate': 0.0,
                'transfer_efficiency_pct': 0.0,
                'significant_better_tasks': 0,
                'significant_worse_tasks': 0,
                'avg_relative_improvement_pct': 0.0,
                'raw_avg_relative_improvement_pct': 0.0,
                'median_relative_improvement_pct': 0.0,
                'pir_trim_ratio': PIR_TRIM_RATIO,
                'mean_rank_biserial': 0.0,
                'worst_relative_improvement_pct': 0.0,
                'best_relative_improvement_pct': 0.0,
                'robust_transfer_score': 0.0,
                'multitask_performance_score': {'CDE': 0.0, 'RL-CDE': 0.0},
                'multitask_performance_score_gain': 0.0,
                'pir_denominator_floor': PIR_DENOMINATOR_FLOOR,
                'evidence_level': 'none',
                'paper_position': 'no_comparable_result',
                'conclusion': 'No comparable tasks were produced.',
            }

        improvements = []
        positive_improvements = []
        improved = 0
        worse = 0
        sig_better = 0
        sig_worse = 0
        rank_list = []
        mps_gaps = {'CDE': [], 'RL-CDE': []}

        for task in tasks:
            baseline_score = float(task_stats[task]['CDE'].mean_score)
            rl_score = float(task_stats[task]['RL-CDE'].mean_score)
            improvement = performance_improvement_rate(baseline_score, rl_score)
            meaningful = is_meaningful_score_difference(baseline_score, rl_score)
            effective_improvement = improvement if meaningful else 0.0
            improvements.append(effective_improvement)
            if meaningful and improvement > 0:
                improved += 1
                positive_improvements.append(effective_improvement)
            elif meaningful and improvement < 0:
                worse += 1

            task_best = min(baseline_score, rl_score)
            denom = max(abs(task_best), PIR_DENOMINATOR_FLOOR)
            mps_gaps['CDE'].append((baseline_score - task_best) / denom)
            mps_gaps['RL-CDE'].append((rl_score - task_best) / denom)

            sig = significance.get(task)
            if sig is not None:
                rank_list.append(float(sig.rank_biserial))
                if sig.p_value < 0.05 and sig.rank_biserial > 0:
                    sig_better += 1
                if sig.p_value < 0.05 and sig.rank_biserial < 0:
                    sig_worse += 1

        total_tasks = len(tasks)
        raw_avg_imp = float(np.mean(improvements)) if improvements else 0.0
        avg_imp = float(trimmed_mean(improvements, trim_ratio=PIR_TRIM_RATIO)) if improvements else 0.0
        median_imp = float(np.median(improvements)) if improvements else 0.0
        transfer_efficiency = (
            float(trimmed_mean(positive_improvements, trim_ratio=PIR_TRIM_RATIO))
            if positive_improvements
            else 0.0
        )
        mean_rank = float(np.mean(rank_list)) if rank_list else 0.0
        worst_imp = float(np.min(improvements)) if improvements else 0.0
        best_imp = float(np.max(improvements)) if improvements else 0.0
        negative_transfer_rate = worse / total_tasks
        robust_transfer_score = float(
            avg_imp
            + min(0.0, worst_imp)
            - 100.0 * negative_transfer_rate
            + 10.0 * mean_rank
            + 5.0 * sig_better
            - 10.0 * sig_worse
        )
        mps = {
            algo: float(np.mean(values)) if values else 0.0
            for algo, values in mps_gaps.items()
        }
        mps_gain = mps['CDE'] - mps['RL-CDE']

        if (
            sig_better > sig_worse
            and sig_worse == 0
            and negative_transfer_rate <= 1e-12
            and robust_transfer_score > 0
            and avg_imp > 0
        ):
            evidence_level = 'strong'
            paper_position = 'main_or_supplementary_positive_evidence'
            conclusion = 'RL provides a positive multitask transfer gain with supporting statistical evidence.'
        elif (
            improved > worse
            and sig_worse == 0
            and avg_imp > 0
            and negative_transfer_rate <= 0.25
            and robust_transfer_score >= 0
        ):
            evidence_level = 'moderate'
            paper_position = 'supplementary_transfer_evidence'
            conclusion = 'RL improves the overall multitask result, but the statistical evidence is still limited.'
        elif improved > 0 or sig_better > 0 or avg_imp > 0:
            evidence_level = 'limited'
            paper_position = 'supplementary_task_dependent_transfer_evidence'
            conclusion = 'RL shows task-dependent transfer gains, but negative transfer or weak robustness remains visible.'
        elif abs(avg_imp) <= 1e-8:
            evidence_level = 'neutral'
            paper_position = 'diagnostic_or_ablation_result'
            conclusion = 'RL is roughly neutral relative to the baseline in the current multitask setting.'
        else:
            evidence_level = 'negative'
            paper_position = 'negative_transfer_case_study'
            conclusion = 'The shared RL controller changes the search behavior, but negative transfer is still visible in the current setting.'

        return {
            'improved_tasks': improved,
            'worse_tasks': worse,
            'neutral_tasks': total_tasks - improved - worse,
            'total_tasks': total_tasks,
            'successful_transfer_rate': improved / total_tasks,
            'negative_transfer_rate': negative_transfer_rate,
            'transfer_efficiency_pct': transfer_efficiency,
            'significant_better_tasks': sig_better,
            'significant_worse_tasks': sig_worse,
            'avg_relative_improvement_pct': avg_imp,
            'raw_avg_relative_improvement_pct': raw_avg_imp,
            'median_relative_improvement_pct': median_imp,
            'pir_trim_ratio': PIR_TRIM_RATIO,
            'mean_rank_biserial': mean_rank,
            'worst_relative_improvement_pct': worst_imp,
            'best_relative_improvement_pct': best_imp,
            'robust_transfer_score': robust_transfer_score,
            'multitask_performance_score': mps,
            'multitask_performance_score_gain': mps_gain,
            'pir_denominator_floor': PIR_DENOMINATOR_FLOOR,
            'evidence_level': evidence_level,
            'paper_position': paper_position,
            'conclusion': conclusion,
        }

    def _validation_metric_value(self, rl_effect: dict) -> float:
        metric = self.validation_config.metric
        minimize_metrics = {'negative_transfer_rate', 'significant_worse_tasks'}
        if metric in minimize_metrics:
            return -float(rl_effect.get(metric, 0.0))
        aliases = {
            'mps_gain': 'multitask_performance_score_gain',
        }
        metric = aliases.get(metric, metric)
        value = rl_effect.get(metric)
        if isinstance(value, dict) or value is None:
            raise ValueError(f'Validation metric must resolve to a scalar rl_effect entry, got {self.validation_config.metric}')
        return float(value)

    @staticmethod
    def _checkpoint_priority(checkpoint: ValidationCheckpoint) -> tuple[float, float, float, float, float, int]:
        rl_effect = checkpoint.summary.get('rl_effect', {})
        return (
            float(checkpoint.metric_value),
            -float(rl_effect.get('negative_transfer_rate', 0.0)),
            -float(rl_effect.get('significant_worse_tasks', 0.0)),
            float(rl_effect.get('significant_better_tasks', 0.0)),
            float(rl_effect.get('avg_relative_improvement_pct', 0.0)),
            int(checkpoint.episode),
        )

    def _restore_agent(self, payload: dict) -> None:
        self.agent = TabularQAgent.from_dict(payload)
        self.rl_optimizer.agent = self.agent

    def _empty_task_training_feedback(self, task_names: Sequence[str]) -> dict[str, TaskTrainingFeedback]:
        return {name: TaskTrainingFeedback() for name in task_names}

    def _update_task_training_feedback(
        self,
        feedback_map: dict[str, TaskTrainingFeedback],
        task: ConstrainedProblem,
        result,
    ) -> None:
        feedback = feedback_map[task.name]
        alpha = self.task_sampling_config.ema_alpha
        final_snapshot = result.history[-1] if result.history else None
        archive_feasible = 1.0 if result.best_eval.feasible else 0.0
        population_feasible_rate = float(final_snapshot.feasibility_rate) if final_snapshot is not None else 0.0
        normalized_violation = float(task.normalized_violation(result.best_solution))
        mean_reward = (
            float(np.mean([float(snapshot.reward_total or 0.0) for snapshot in result.history]))
            if result.history
            else 0.0
        )

        if feedback.episodes == 0:
            feedback.ema_archive_feasible = archive_feasible
            feedback.ema_population_feasible_rate = population_feasible_rate
            feedback.ema_normalized_violation = normalized_violation
            feedback.ema_reward = mean_reward
        else:
            feedback.ema_archive_feasible = (1.0 - alpha) * feedback.ema_archive_feasible + alpha * archive_feasible
            feedback.ema_population_feasible_rate = (
                (1.0 - alpha) * feedback.ema_population_feasible_rate + alpha * population_feasible_rate
            )
            feedback.ema_normalized_violation = (
                (1.0 - alpha) * feedback.ema_normalized_violation + alpha * normalized_violation
            )
            feedback.ema_reward = (1.0 - alpha) * feedback.ema_reward + alpha * mean_reward
        feedback.episodes += 1

    def _task_sampling_weights(
        self,
        tasks: Sequence[ConstrainedProblem],
        feedback_map: dict[str, TaskTrainingFeedback],
    ) -> np.ndarray:
        weights = np.ones(len(tasks), dtype=float)
        for idx, task in enumerate(tasks):
            feedback = feedback_map[task.name]
            weight = 1.0
            if feedback.episodes == 0:
                weight += self.task_sampling_config.unseen_bonus
            weight += self.task_sampling_config.failure_bonus * (1.0 - feedback.ema_archive_feasible)
            weight += self.task_sampling_config.population_feasible_weight * max(
                0.0,
                0.5 - feedback.ema_population_feasible_rate,
            )
            weight += self.task_sampling_config.normalized_violation_weight * min(
                1.0,
                max(0.0, feedback.ema_normalized_violation),
            )
            weight += self.task_sampling_config.negative_reward_weight * max(0.0, -feedback.ema_reward)
            weights[idx] = max(self.task_sampling_config.min_weight, weight)
        return weights

    def _sample_training_task_index(
        self,
        tasks: Sequence[ConstrainedProblem],
        feedback_map: dict[str, TaskTrainingFeedback],
        rng: np.random.Generator,
        warmup_order: List[int],
    ) -> int:
        if self.training_task_sampling == 'balanced':
            if not warmup_order:
                cycle = list(range(len(tasks)))
                rng.shuffle(cycle)
                warmup_order.extend(cycle)
            return warmup_order.pop(0)

        if self.training_task_sampling == 'difficulty_weighted':
            if warmup_order:
                return warmup_order.pop(0)
            weights = self._task_sampling_weights(tasks, feedback_map)
            probabilities = weights / np.sum(weights)
            return int(rng.choice(len(tasks), p=probabilities))

        return int(rng.integers(0, len(tasks)))

    def _serialize_task_training_feedback(
        self,
        feedback_map: dict[str, TaskTrainingFeedback],
        tasks: Sequence[ConstrainedProblem],
    ) -> dict[str, dict]:
        if not feedback_map:
            return {}
        weights = self._task_sampling_weights(tasks, feedback_map)
        payload: dict[str, dict] = {}
        for idx, task in enumerate(tasks):
            feedback = feedback_map[task.name]
            payload[task.name] = {
                'episodes': int(feedback.episodes),
                'ema_archive_feasible': float(feedback.ema_archive_feasible),
                'ema_population_feasible_rate': float(feedback.ema_population_feasible_rate),
                'ema_normalized_violation': float(feedback.ema_normalized_violation),
                'ema_reward': float(feedback.ema_reward),
                'sampling_weight': float(weights[idx]),
            }
        return payload

    def _evaluate_validation_checkpoint(self, episode: int) -> ValidationCheckpoint:
        bundle = self._evaluate_split(
            split_name='validation',
            task_names=self.task_splits.validation,
            seeds=self.validation_config.seeds,
            collect_histories=False,
            collect_policy_runs=False,
            show_progress=False,
        )
        task_stats, significance = self.build_statistics(bundle.records)
        rl_effect = self.summarize_rl_effect(task_stats, significance)
        summary = {
            'episode': int(episode),
            'split': 'validation',
            'task_names': list(bundle.task_names),
            'task_stats': self._serialize_task_stats(task_stats),
            'significance': self._serialize_significance(significance),
            'rl_effect': rl_effect,
        }
        return ValidationCheckpoint(
            episode=int(episode),
            metric_value=self._validation_metric_value(rl_effect),
            summary=summary,
            q_table_payload=self.agent.to_dict(),
        )

    def train_rl(self) -> None:
        if self.train_episodes <= 0 or not self._policy_uses_q_learning():
            save_json(self.q_table_path, self.agent.to_dict())
            self.training_wall_clock_time_sec = 0.0
            return

        start_time = perf_counter()
        tasks = build_tasks(self.task_splits.train)
        rng = np.random.default_rng(self.base_seed)

        if self.logging_enabled and self.show_training_progress:
            print(
                f'[train] episodes={self.train_episodes}, tasks={len(tasks)}, generations={self.cde_config.generations}',
                flush=True,
            )

        episode_log_interval = max(1, self.train_episodes // 10)
        validation_episodes = set()
        if self.validation_config.enabled:
            validation_episodes = set(
                range(self.validation_config.interval_episodes, self.train_episodes + 1, self.validation_config.interval_episodes)
            )
            validation_episodes.add(self.train_episodes)

        task_feedback = self._empty_task_training_feedback([task.name for task in tasks])
        warmup_order: List[int] = []
        if self.training_task_sampling == 'difficulty_weighted':
            for _ in range(self.task_sampling_config.warmup_cycles):
                cycle = list(range(len(tasks)))
                rng.shuffle(cycle)
                warmup_order.extend(cycle)

        best_checkpoint: ValidationCheckpoint | None = None
        checkpoint_log: List[dict] = []

        for episode in range(self.train_episodes):
            task = tasks[self._sample_training_task_index(tasks, task_feedback, rng, warmup_order)]
            seed = self.base_seed + 10_000 + episode

            callback = None
            if self.show_training_progress:
                callback = self._make_progress_callback('train', self.challenger_label, task.name, seed)

            result = self.rl_optimizer.optimize(
                task,
                seed=seed,
                training=True,
                progress_callback=callback,
            )
            self._update_task_training_feedback(task_feedback, task, result)

            if self.validation_config.enabled and (episode + 1) in validation_episodes:
                checkpoint = self._evaluate_validation_checkpoint(episode + 1)
                checkpoint_log.append(
                    {
                        'episode': checkpoint.episode,
                        'metric_value': checkpoint.metric_value,
                        'robust_transfer_score': checkpoint.summary['rl_effect'].get('robust_transfer_score', 0.0),
                        'avg_relative_improvement_pct': checkpoint.summary['rl_effect'].get('avg_relative_improvement_pct', 0.0),
                        'median_relative_improvement_pct': checkpoint.summary['rl_effect'].get(
                            'median_relative_improvement_pct',
                            0.0,
                        ),
                        'negative_transfer_rate': checkpoint.summary['rl_effect'].get('negative_transfer_rate', 0.0),
                        'significant_better_tasks': checkpoint.summary['rl_effect'].get('significant_better_tasks', 0),
                        'significant_worse_tasks': checkpoint.summary['rl_effect'].get('significant_worse_tasks', 0),
                    }
                )
                if self.logging_enabled:
                    print(
                        f"[validation] episode={checkpoint.episode} metric={self.validation_config.metric} value={checkpoint.metric_value:.6f}",
                        flush=True,
                    )
                if best_checkpoint is None or self._checkpoint_priority(checkpoint) > self._checkpoint_priority(best_checkpoint):
                    best_checkpoint = checkpoint

            if self.logging_enabled and self.show_training_progress:
                if (episode + 1) % episode_log_interval == 0 or episode == 0 or (episode + 1) == self.train_episodes:
                    print(
                        f'[train] episode {episode + 1}/{self.train_episodes} | epsilon={self.agent.config.epsilon:.4f} | Q states={len(self.agent.q_table)}',
                        flush=True,
                    )

        if self.validation_config.enabled:
            save_json(
                self.validation_history_path,
                {
                    'metric': self.validation_config.metric,
                    'interval_episodes': self.validation_config.interval_episodes,
                    'seeds': list(self.validation_config.seeds),
                    'checkpoints': checkpoint_log,
                },
            )
            self.validation_selection_info['checkpoints'] = checkpoint_log

        if best_checkpoint is not None:
            save_json(self.validation_summary_path, best_checkpoint.summary)
            save_json(self.best_validation_q_table_path, best_checkpoint.q_table_payload)
            self._restore_agent(best_checkpoint.q_table_payload)
            self.validation_selection_info['best_episode'] = best_checkpoint.episode
            self.validation_selection_info['best_metric_value'] = best_checkpoint.metric_value
            self.validation_selection_info['best_rl_effect'] = best_checkpoint.summary.get('rl_effect', {})
            self.validation_selection_info['best_summary_file'] = str(self.validation_summary_path)

        save_json(self.q_table_path, self.agent.to_dict())
        self.training_task_feedback_summary = self._serialize_task_training_feedback(task_feedback, tasks)
        self.training_wall_clock_time_sec = perf_counter() - start_time

    def evaluate(self) -> EvaluationBundle:
        start_time = perf_counter()
        bundle = self._evaluate_split(
            split_name='test',
            task_names=self.task_splits.test,
            seeds=self.eval_seeds,
            collect_histories=True,
            collect_policy_runs=True,
            show_progress=self.show_evaluation_progress,
        )
        save_json(self.q_table_path, self.agent.to_dict())
        self.evaluation_wall_clock_time_sec = perf_counter() - start_time
        return bundle

    def _build_summary_payload(
        self,
        task_stats: Dict[str, Dict[str, AlgoStats]],
        significance: Dict[str, SignificanceResult],
        rl_effect: dict,
        policy_diagnostics: dict,
    ) -> dict:
        return {
            'config': self.config_path,
            'optimizer_backend': self.optimizer_backend,
            'optimizer_device': self.optimizer_device,
            'resolved_config': str(self.resolved_config_path),
            'config_snapshot': str(self.config_snapshot_path),
            'output_dir': str(self.output_dir),
            'ablation_mode': self.ablation_mode,
            'train_episodes': self.train_episodes,
            'q_table_states': len(self.agent.q_table),
            'training_wall_clock_time_sec': self.training_wall_clock_time_sec,
            'evaluation_wall_clock_time_sec': self.evaluation_wall_clock_time_sec,
            'task_splits': {
                'legacy_shared_tasks': self.task_splits.legacy_shared_tasks,
                'train': list(self.task_splits.train),
                'validation': list(self.task_splits.validation),
                'test': list(self.task_splits.test),
            },
            'validation_selection': dict(self.validation_selection_info),
            'state_encoder': self._state_encoder_summary(),
            'optimization_enhancements': {
                'strict_archive_enabled': True,
                'directional_repair_enabled': True,
                'stable_refine_enabled': any(action.label == 'stable_refine' for action in self.rl_optimizer.actions),
                'constraint_repair_supported': any(
                    action.repair_prob > 0.0 and action.repair_attempts > 0
                    for action in self.rl_optimizer.actions
                ),
                'reward_update_interval': self.rl_optimizer.reward_update_interval,
                'neighbor_top_k': self.rl_optimizer.policy_guidance.neighbor_top_k,
                'neighbor_min_exact_matches': self.rl_optimizer.policy_guidance.neighbor_min_exact_matches,
                'negative_transfer_guard': self.rl_optimizer.policy_guidance.negative_transfer_guard,
                'guard_unseen_states': self.rl_optimizer.policy_guidance.guard_unseen_states,
                'guard_uncertain_q': self.rl_optimizer.policy_guidance.guard_uncertain_q,
                'guard_allow_late_stable_refine': self.rl_optimizer.policy_guidance.guard_allow_late_stable_refine,
                'guard_phase_safe_q_gap': self.rl_optimizer.policy_guidance.guard_phase_safe_q_gap,
                'phase_safe_refine_start': self.rl_optimizer.policy_guidance.phase_safe_refine_start,
                'phase_safe_stable_refine_start': self.rl_optimizer.policy_guidance.phase_safe_stable_refine_start,
                'archive_reward_weight': self.rl_optimizer.reward_weights.archive,
                'task_sampling_strategy': self.training_task_sampling,
            },
            'training_task_feedback': dict(self.training_task_feedback_summary),
            'policy_diagnostics_path': str(self.policy_diagnostics_path),
            'policy_diagnostics_summary': policy_diagnostics.get('summary', {}),
            'task_stats': self._serialize_task_stats(task_stats),
            'significance': self._serialize_significance(significance),
            'rl_effect': rl_effect,
        }

    def run(self, skip_training: bool = False) -> RunnerOutputs:
        self._save_resolved_config()

        if self.logging_enabled:
            print(f'[run] config={self.config_path}', flush=True)
            print(f'[run] output_dir={self.output_dir}', flush=True)
            print(
                f'[run] train={len(self.task_splits.train)} validation={len(self.task_splits.validation)} '
                f'test={len(self.task_splits.test)} seeds={len(self.eval_seeds)} '
                f'generations={self.cde_config.generations} ablation={self.ablation_mode}',
                flush=True,
            )

        if not skip_training:
            self.train_rl()
        else:
            self.training_wall_clock_time_sec = 0.0

        evaluation_bundle = self.evaluate()
        task_stats, significance = self.build_statistics(evaluation_bundle.records)
        rl_effect = self.summarize_rl_effect(task_stats, significance)
        policy_diagnostics = self._build_policy_diagnostics(evaluation_bundle)

        raw_csv = self.output_dir / 'raw_results.csv'
        summary_json = self.output_dir / 'summary.json'

        write_csv(raw_csv, evaluation_bundle.records)
        save_json(self.policy_diagnostics_path, policy_diagnostics)

        summary_payload = self._build_summary_payload(
            task_stats=task_stats,
            significance=significance,
            rl_effect=rl_effect,
            policy_diagnostics=policy_diagnostics,
        )
        conv_files = plot_convergence(evaluation_bundle.histories, self.figure_dir)
        improvement_file = plot_improvement_bars(task_stats, self.figure_dir)
        significance_file = plot_significance(significance, self.figure_dir)
        figure_paths = [*conv_files, improvement_file, significance_file]

        report_files = write_dual_markdown_reports(
            output_dir=self.output_dir,
            task_stats=task_stats,
            significance_map=significance,
            figure_paths=figure_paths,
            config_path=self.config_path,
            train_episodes=self.train_episodes,
            q_table_size=len(self.agent.q_table),
            rl_effect=rl_effect,
            training_wall_clock_time_sec=self.training_wall_clock_time_sec,
            evaluation_wall_clock_time_sec=self.evaluation_wall_clock_time_sec,
            task_splits=summary_payload['task_splits'],
            ablation_mode=self.ablation_mode,
            validation_selection=summary_payload['validation_selection'],
            resolved_config_path=str(self.resolved_config_path),
            config_snapshot_path=str(self.config_snapshot_path),
            state_encoder_summary=summary_payload['state_encoder'],
            policy_diagnostics_path=str(self.policy_diagnostics_path),
        )
        summary_payload['report_files'] = {key: str(value) for key, value in report_files.items()}
        save_json(summary_json, summary_payload)

        return RunnerOutputs(
            raw_csv=raw_csv,
            summary_json=summary_json,
            report_md=report_files['default'],
            report_zh_md=report_files['zh'],
            report_en_md=report_files['en'],
            q_table_json=self.q_table_path,
            resolved_config_json=self.resolved_config_path,
            config_snapshot_json=self.config_snapshot_path,
            diagnostics_json=self.policy_diagnostics_path,
        )
