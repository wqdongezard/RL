from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency in some environments
    from scipy.stats import wilcoxon as scipy_wilcoxon
except Exception:  # pragma: no cover
    scipy_wilcoxon = None


PIR_DENOMINATOR_FLOOR = 1.0
SCORE_TIE_ABS_TOL = 1e-8
SCORE_TIE_REL_TOL = 1e-6
PIR_TRIM_RATIO = 0.10


@dataclass
class SignificanceResult:
    """?????????"""

    wins: int
    losses: int
    ties: int
    p_value: float
    rank_biserial: float
    wilcoxon_statistic: float = float('nan')
    wilcoxon_p_value: float = float('nan')
    wilcoxon_method: str = 'unavailable'
    bootstrap_score_diff_mean: float = float('nan')
    bootstrap_score_diff_ci_low: float = float('nan')
    bootstrap_score_diff_ci_high: float = float('nan')
    bootstrap_pir_ci_low: float = float('nan')
    bootstrap_pir_ci_high: float = float('nan')
    bootstrap_num_resamples: int = 0


@dataclass
class AlgoStats:
    """??????????????"""

    mean_score: float
    std_score: float
    score_cv: float
    feasible_run_rate: float
    mean_final_feasible_rate: float
    mean_best_violation: float
    max_best_violation: float
    mean_objective_when_feasible: float
    mean_relative_error: float
    mean_wall_clock_time_sec: float
    mean_function_evaluations: float


def _finite_values(values: Iterable[float]) -> List[float]:
    return [float(v) for v in values if isfinite(float(v))]


def safe_mean(values: Sequence[float]) -> float:
    if not values:
        return float('nan')
    return float(sum(values) / len(values))


def trimmed_mean(values: Sequence[float], trim_ratio: float = PIR_TRIM_RATIO) -> float:
    """返回截尾均值，降低极端任务对总体 PIR 的支配。"""
    finite_values = sorted(_finite_values(values))
    if not finite_values:
        return float('nan')
    trim_count = int(np.floor(len(finite_values) * max(0.0, min(float(trim_ratio), 0.49))))
    if trim_count > 0 and len(finite_values) > 2 * trim_count:
        finite_values = finite_values[trim_count:-trim_count]
    return safe_mean(finite_values)


def safe_relative_error(observed: float, reference: float) -> float:
    observed = float(observed)
    reference = float(reference)
    if not (isfinite(observed) and isfinite(reference)):
        return float('nan')
    if abs(reference) <= 1e-12:
        return abs(observed - reference)
    return abs(observed - reference) / abs(reference)


def score_difference_tolerance(baseline: float, challenger: float) -> float:
    """返回判断两种算法分数是否可视为相同的实践阈值。

    该阈值只用于统计口径和报告汇总，不改变优化器内部的严格比较规则。
    对 RWCO 中接近 0 的目标值任务，直接用相对差会产生夸大的 PIR。
    """
    scale = max(abs(float(baseline)), abs(float(challenger)), PIR_DENOMINATOR_FLOOR)
    return max(SCORE_TIE_ABS_TOL, SCORE_TIE_REL_TOL * scale)


def is_meaningful_score_difference(baseline: float, challenger: float) -> bool:
    return abs(float(baseline) - float(challenger)) > score_difference_tolerance(baseline, challenger)


def performance_improvement_rate(baseline: float, challenger: float) -> float:
    """计算稳健 PIR。

    分母设置下限，避免近零分数任务把平均 PIR 非科学地放大。
    """
    baseline = float(baseline)
    challenger = float(challenger)
    if not (isfinite(baseline) and isfinite(challenger)):
        return float('nan')
    denominator = max(abs(baseline), PIR_DENOMINATOR_FLOOR)
    if denominator <= 1e-12:
        return 0.0
    return (baseline - challenger) / denominator * 100.0


def paired_sign_test(baseline: Sequence[float], challenger: Sequence[float]) -> SignificanceResult:
    """?????????

    baseline/challenger ???????????????????????
    """
    wins = 0
    losses = 0
    ties = 0

    for b, c in zip(baseline, challenger):
        if not is_meaningful_score_difference(b, c):
            ties += 1
        elif c < b:
            wins += 1
        elif c > b:
            losses += 1

    n = wins + losses
    if n == 0:
        return SignificanceResult(wins=wins, losses=losses, ties=ties, p_value=1.0, rank_biserial=0.0)

    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    p_value = min(1.0, 2.0 * tail)
    rank_biserial = (wins - losses) / n
    return SignificanceResult(
        wins=wins,
        losses=losses,
        ties=ties,
        p_value=p_value,
        rank_biserial=rank_biserial,
    )


def paired_wilcoxon_test(baseline: Sequence[float], challenger: Sequence[float]) -> tuple[float, float, str]:
    """?? Wilcoxon signed-rank ???"""
    if scipy_wilcoxon is None:
        return float('nan'), float('nan'), 'scipy_unavailable'

    pairs = [
        (float(b), float(c))
        for b, c in zip(baseline, challenger)
        if isfinite(float(b)) and isfinite(float(c))
    ]
    if not pairs:
        return float('nan'), float('nan'), 'no_finite_pairs'

    pairs = [(b, c) for b, c in pairs if is_meaningful_score_difference(b, c)]
    if not pairs:
        return 0.0, 1.0, 'all_ties'

    diffs = [abs(b - c) for b, c in pairs]
    if all(delta <= 1e-15 for delta in diffs):
        return 0.0, 1.0, 'all_ties'

    base = np.asarray([b for b, _ in pairs], dtype=float)
    ch = np.asarray([c for _, c in pairs], dtype=float)
    try:
        result = scipy_wilcoxon(base, ch, zero_method='wilcox', alternative='two-sided', correction=False, method='auto')
        return float(result.statistic), float(result.pvalue), 'scipy_auto'
    except TypeError:  # pragma: no cover - older scipy
        result = scipy_wilcoxon(base, ch, zero_method='wilcox', alternative='two-sided', correction=False)
        return float(result.statistic), float(result.pvalue), 'scipy_legacy'
    except ValueError:
        return float('nan'), float('nan'), 'wilcoxon_invalid'


def bootstrap_paired_statistics(
    baseline: Sequence[float],
    challenger: Sequence[float],
    num_resamples: int = 2000,
    confidence: float = 0.95,
    rng_seed: int = 2026,
) -> dict:
    """????????????? PIR ??????"""
    pairs = [
        (float(b), float(c))
        for b, c in zip(baseline, challenger)
        if isfinite(float(b)) and isfinite(float(c))
    ]
    if not pairs:
        return {
            'score_diff_mean': float('nan'),
            'score_diff_ci_low': float('nan'),
            'score_diff_ci_high': float('nan'),
            'pir_ci_low': float('nan'),
            'pir_ci_high': float('nan'),
            'num_resamples': 0,
        }

    base = np.asarray([b for b, _ in pairs], dtype=float)
    challenger_arr = np.asarray([c for _, c in pairs], dtype=float)
    n = base.size
    num_resamples = max(1, int(num_resamples))
    confidence = float(np.clip(confidence, 0.0, 0.999))

    score_diff_mean = float(np.mean(base - challenger_arr))
    rng = np.random.default_rng(rng_seed)
    diff_samples = np.zeros(num_resamples, dtype=float)
    pir_samples = np.zeros(num_resamples, dtype=float)

    for idx in range(num_resamples):
        sample_idx = rng.integers(0, n, size=n)
        b_sample = base[sample_idx]
        c_sample = challenger_arr[sample_idx]
        diff_samples[idx] = float(np.mean(b_sample - c_sample))
        pir_samples[idx] = performance_improvement_rate(float(np.mean(b_sample)), float(np.mean(c_sample)))

    alpha = (1.0 - confidence) / 2.0
    low_q = 100.0 * alpha
    high_q = 100.0 * (1.0 - alpha)
    return {
        'score_diff_mean': score_diff_mean,
        'score_diff_ci_low': float(np.percentile(diff_samples, low_q)),
        'score_diff_ci_high': float(np.percentile(diff_samples, high_q)),
        'pir_ci_low': float(np.percentile(pir_samples, low_q)),
        'pir_ci_high': float(np.percentile(pir_samples, high_q)),
        'num_resamples': num_resamples,
    }


def paired_significance_summary(
    baseline: Sequence[float],
    challenger: Sequence[float],
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
) -> SignificanceResult:
    sign_result = paired_sign_test(baseline, challenger)
    wilcoxon_statistic, wilcoxon_p_value, wilcoxon_method = paired_wilcoxon_test(baseline, challenger)
    bootstrap = bootstrap_paired_statistics(
        baseline,
        challenger,
        num_resamples=bootstrap_resamples,
        rng_seed=bootstrap_seed,
    )
    return SignificanceResult(
        wins=sign_result.wins,
        losses=sign_result.losses,
        ties=sign_result.ties,
        p_value=sign_result.p_value,
        rank_biserial=sign_result.rank_biserial,
        wilcoxon_statistic=wilcoxon_statistic,
        wilcoxon_p_value=wilcoxon_p_value,
        wilcoxon_method=wilcoxon_method,
        bootstrap_score_diff_mean=bootstrap['score_diff_mean'],
        bootstrap_score_diff_ci_low=bootstrap['score_diff_ci_low'],
        bootstrap_score_diff_ci_high=bootstrap['score_diff_ci_high'],
        bootstrap_pir_ci_low=bootstrap['pir_ci_low'],
        bootstrap_pir_ci_high=bootstrap['pir_ci_high'],
        bootstrap_num_resamples=bootstrap['num_resamples'],
    )


def summarize_algorithm(records: Sequence[dict]) -> AlgoStats:
    """?????????????????????????"""
    if not records:
        return AlgoStats(
            mean_score=0.0,
            std_score=0.0,
            score_cv=0.0,
            feasible_run_rate=0.0,
            mean_final_feasible_rate=0.0,
            mean_best_violation=0.0,
            max_best_violation=0.0,
            mean_objective_when_feasible=float('nan'),
            mean_relative_error=float('nan'),
            mean_wall_clock_time_sec=0.0,
            mean_function_evaluations=0.0,
        )

    scores = [float(r['final_score']) for r in records]
    feasible_objectives = [float(r['best_objective']) for r in records if bool(r['feasible'])]
    feasible_run_rate = sum(1 for r in records if bool(r['feasible'])) / len(records)

    mean_score = sum(scores) / len(scores)
    variance = sum((v - mean_score) ** 2 for v in scores) / len(scores)
    std_score = variance**0.5
    score_cv = std_score / max(abs(mean_score), 1e-12)

    final_feasible_rates = [float(r.get('final_feasible_rate', 0.0)) for r in records]
    best_violations = [float(r.get('best_violation', 0.0)) for r in records]
    relative_errors = _finite_values(float(r.get('relative_error', float('nan'))) for r in records)
    wall_clock_times = _finite_values(float(r.get('wall_clock_time_sec', float('nan'))) for r in records)
    function_evaluations = _finite_values(float(r.get('function_evaluations', float('nan'))) for r in records)

    if feasible_objectives:
        feasible_mean = sum(feasible_objectives) / len(feasible_objectives)
    else:
        feasible_mean = float('nan')

    return AlgoStats(
        mean_score=mean_score,
        std_score=std_score,
        score_cv=score_cv,
        feasible_run_rate=feasible_run_rate,
        mean_final_feasible_rate=safe_mean(final_feasible_rates),
        mean_best_violation=safe_mean(best_violations),
        max_best_violation=max(best_violations) if best_violations else 0.0,
        mean_objective_when_feasible=feasible_mean,
        mean_relative_error=safe_mean(relative_errors),
        mean_wall_clock_time_sec=safe_mean(wall_clock_times),
        mean_function_evaluations=safe_mean(function_evaluations),
    )


def group_by_task_and_algo(records: Iterable[dict]) -> Dict[str, Dict[str, List[dict]]]:
    """? ??->?? ???"""
    grouped: Dict[str, Dict[str, List[dict]]] = {}
    for row in records:
        task = str(row['task'])
        algo = str(row['algorithm'])
        grouped.setdefault(task, {}).setdefault(algo, []).append(row)
    return grouped


def pair_scores_by_seed(
    baseline_rows: Sequence[dict],
    challenger_rows: Sequence[dict],
) -> Tuple[List[float], List[float]]:
    """??????? seed ????????????"""
    base_by_seed = {int(r['seed']): float(r['final_score']) for r in baseline_rows}
    ch_by_seed = {int(r['seed']): float(r['final_score']) for r in challenger_rows}

    seeds = sorted(set(base_by_seed).intersection(ch_by_seed))
    baseline = [base_by_seed[s] for s in seeds]
    challenger = [ch_by_seed[s] for s in seeds]
    return baseline, challenger
