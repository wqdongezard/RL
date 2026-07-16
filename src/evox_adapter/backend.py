from __future__ import annotations

import importlib.util

import torch

from src.algorithms.base import CDEAction
from src.algorithms.cde import CDEConfig
from src.algorithms.rl_cde import PolicyGuidanceConfig, RLAblationConfig, RewardWeights
from src.rl.q_agent import TabularQAgent
from src.rl.state_encoder import StateEncoder

from .cde import EvoXCDEOptimizer
from .rl_cde import EvoXRLCDEOptimizer


def validate_evox_device(device: str) -> str:
    if importlib.util.find_spec("evox") is None:
        raise RuntimeError("EvoX backend requires `pip install evox[default]>=1.3.0`")
    normalized = str(device).strip().lower()
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("optimizer.device requests CUDA, but no CUDA device is available")
    return normalized


def build_evox_optimizers(
    config: CDEConfig,
    baseline_action: CDEAction,
    actions: list[CDEAction],
    agent: TabularQAgent,
    state_encoder: StateEncoder,
    reward_weights: RewardWeights,
    baseline_action_index: int,
    policy_guidance: PolicyGuidanceConfig,
    ablation: RLAblationConfig,
    reward_update_interval: int,
    device: str,
) -> tuple[EvoXCDEOptimizer, EvoXRLCDEOptimizer]:
    device = validate_evox_device(device)
    return (
        EvoXCDEOptimizer(config, baseline_action, device=device),
        EvoXRLCDEOptimizer(
            config, actions, agent, state_encoder, reward_weights, baseline_action_index,
            policy_guidance, ablation, reward_update_interval, device=device,
        ),
    )
