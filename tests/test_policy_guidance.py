import unittest

import numpy as np

from src.algorithms.base import MFEAAction
from src.algorithms.mfea import MFEAConfig
from src.algorithms.rl_mfea import PolicyGuidanceConfig, RLMFEAOptimizer, RewardWeights
from src.rl.q_agent import QLearningConfig, TabularQAgent
from src.rl.state_encoder import StateEncoder


class TransferGuardCase(unittest.TestCase):
    def _optimizer(self) -> RLMFEAOptimizer:
        actions = [
            MFEAAction(
                label='baseline',
                F=0.65,
                CR=0.9,
                local_search_prob=0.1,
                local_search_sigma=0.04,
            ),
            MFEAAction(
                label='constraint_repair_first',
                F=0.55,
                CR=0.65,
                local_search_prob=0.30,
                local_search_sigma=0.03,
                repair_prob=0.85,
                repair_attempts=8,
                repair_sigma=0.02,
                repair_blend=0.60,
            ),
        ]
        agent = TabularQAgent(
            action_size=len(actions),
            config=QLearningConfig(
                learning_rate=0.1,
                gamma=0.95,
                epsilon=0.0,
                epsilon_min=0.0,
                epsilon_decay=1.0,
            ),
            q_table={
                'known': [0.10, 0.105],
            },
        )
        return RLMFEAOptimizer(
            config=MFEAConfig(
                pop_size=8,
                generations=4,
                elite_fraction=0.25,
                infeasible_penalty=1_000_000.0,
            ),
            actions=actions,
            agent=agent,
            state_encoder=StateEncoder(
                progress_bins=4,
                feasibility_bins=3,
                improvement_bins=3,
                violation_bins=3,
            ),
            reward_weights=RewardWeights(
                improvement=1.0,
                feasibility=0.4,
                violation=0.3,
            ),
            baseline_action_index=0,
            policy_guidance=PolicyGuidanceConfig(
                min_q_gap=0.02,
                enable_phase_safe_mask=False,
                negative_transfer_guard=True,
            ),
        )

    def test_low_q_gap_uses_transfer_guard_in_evaluation(self):
        optimizer = self._optimizer()
        selection = optimizer._select_action_info(
            state='known',
            progress=0.4,
            feasibility_rate=1.0,
            best_violation=0.0,
            training=False,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(selection.action_index, optimizer.baseline_action_index)
        self.assertTrue(selection.used_transfer_guard)
        self.assertEqual(selection.source, 'transfer_guard_uncertain_q_gap')

    def test_unseen_infeasible_state_uses_repair_guard(self):
        optimizer = self._optimizer()
        selection = optimizer._select_action_info(
            state='unseen',
            progress=0.2,
            feasibility_rate=0.0,
            best_violation=10.0,
            training=False,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(selection.action_index, optimizer.repair_action_index)
        self.assertTrue(selection.used_transfer_guard)
        self.assertEqual(selection.source, 'transfer_guard_unseen_state')

    def test_transfer_guard_does_not_override_training(self):
        optimizer = self._optimizer()
        selection = optimizer._select_action_info(
            state='known',
            progress=0.4,
            feasibility_rate=1.0,
            best_violation=0.0,
            training=True,
            rng=np.random.default_rng(0),
        )

        self.assertFalse(selection.used_transfer_guard)

    def test_phase_safe_q_gap_guard_keeps_baseline_when_values_are_close(self):
        optimizer = self._optimizer()
        optimizer.policy_guidance.enable_phase_safe_mask = True
        optimizer.policy_guidance.guard_phase_safe_q_gap = True
        optimizer.policy_guidance.phase_safe_refine_start = 0.0
        optimizer.policy_guidance.phase_safe_stable_refine_start = 0.0
        selection = optimizer._select_action_info(
            state='known',
            progress=0.8,
            feasibility_rate=1.0,
            best_violation=0.0,
            training=False,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(selection.action_index, optimizer.baseline_action_index)
        self.assertTrue(selection.used_phase_safe)
        self.assertEqual(selection.source, 'phase_safe')


if __name__ == '__main__':
    unittest.main()
