import unittest

import numpy as np

from src.rl.q_agent import QLearningConfig, TabularQAgent


class QAgentNeighborCase(unittest.TestCase):
    def test_estimate_values_from_neighbors_uses_similar_states(self):
        agent = TabularQAgent(
            action_size=3,
            config=QLearningConfig(
                learning_rate=0.1,
                gamma=0.95,
                epsilon=0.2,
                epsilon_min=0.01,
                epsilon_decay=0.99,
            ),
            q_table={
                'p1|f0|i2|v3': [0.1, 0.8, 0.2],
                'p1|f0|i1|v3': [0.0, 0.6, 0.1],
                'p1|f1|i2|v3': [0.7, 0.1, 0.2],
            },
        )
        values = agent.estimate_values_from_neighbors('p1|f0|i3|v3')
        self.assertIsNotNone(values)
        self.assertEqual(len(values), 3)
        self.assertGreater(values[1], values[0])
        self.assertGreater(values[1], values[2])

    def test_estimate_values_from_neighbors_returns_none_when_no_overlap(self):
        agent = TabularQAgent(
            action_size=2,
            config=QLearningConfig(
                learning_rate=0.1,
                gamma=0.95,
                epsilon=0.2,
                epsilon_min=0.01,
                epsilon_decay=0.99,
            ),
            q_table={
                'foo': [1.0, 0.0],
            },
        )
        self.assertIsNone(agent.estimate_values_from_neighbors('p0|f0|i0|v0'))

    def test_select_action_still_works_for_exact_state(self):
        agent = TabularQAgent(
            action_size=2,
            config=QLearningConfig(
                learning_rate=0.1,
                gamma=0.95,
                epsilon=0.0,
                epsilon_min=0.0,
                epsilon_decay=1.0,
            ),
            q_table={
                'p0|f0|i0|v0': [0.2, 0.9],
            },
        )
        action = agent.select_action('p0|f0|i0|v0', rng=np.random.default_rng(0), explore=False)
        self.assertEqual(action, 1)


if __name__ == '__main__':
    unittest.main()
