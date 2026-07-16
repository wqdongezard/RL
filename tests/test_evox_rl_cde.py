import unittest

from evox.core import Algorithm

from src.algorithms.base import CDEAction
from src.algorithms.cde import CDEConfig
from src.algorithms.rl_cde import RewardWeights
from src.benchmarks.registry import build_problem
from src.evox_adapter.rl_cde import EvoXRLCDEOptimizer
from src.rl.q_agent import QLearningConfig, TabularQAgent
from src.rl.state_encoder import StateEncoder


class EvoXRLCDETest(unittest.TestCase):
    def test_training_updates_the_existing_q_table(self):
        config = CDEConfig(pop_size=8, generations=4, elite_fraction=0.25, infeasible_penalty=1_000_000.0)
        action = CDEAction("baseline", F=0.6, CR=0.9, local_search_prob=0.1, local_search_sigma=0.02)
        agent = TabularQAgent(1, QLearningConfig(0.15, 0.95, 0.25, 0.03, 0.99))
        optimizer = EvoXRLCDEOptimizer(
            config=config,
            actions=[action],
            agent=agent,
            state_encoder=StateEncoder(),
            reward_weights=RewardWeights(1.0, 0.35, 0.25),
        )
        self.assertIsInstance(optimizer, Algorithm)

        result = optimizer.optimize(build_problem("g06"), seed=3, training=True)

        self.assertEqual(result.algorithm, "EvoX-RL-CDE")
        self.assertEqual(len(result.history), 4)
        self.assertGreater(len(agent.q_table), 0)


if __name__ == "__main__":
    unittest.main()
