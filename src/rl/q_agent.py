from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class QLearningConfig:
    """Tabular Q-learning hyperparameters."""

    learning_rate: float
    gamma: float
    epsilon: float
    epsilon_min: float
    epsilon_decay: float


@dataclass
class TabularQAgent:
    """Discrete-state, discrete-action tabular Q-learning agent."""

    action_size: int
    config: QLearningConfig
    q_table: Dict[str, List[float]] = field(default_factory=dict)

    def _ensure_state(self, state: str) -> List[float]:
        values = self.q_table.get(state)
        if values is None:
            values = [0.0 for _ in range(self.action_size)]
            self.q_table[state] = values
        return values

    def has_state(self, state: str) -> bool:
        """Return whether the state has already been observed."""
        return state in self.q_table

    def get_values(self, state: str) -> List[float] | None:
        """Return a copy of a state's Q values without creating the state."""
        values = self.q_table.get(state)
        if values is None:
            return None
        return [float(v) for v in values]

    @staticmethod
    def _parse_token(token: str) -> tuple[str, int | None]:
        match = re.match(r'^([A-Za-z_]+)(-?\d+)$', str(token))
        if match is None:
            return str(token), None
        return match.group(1), int(match.group(2))

    def estimate_values_from_neighbors(
        self,
        state: str,
        top_k: int = 8,
        min_exact_matches: int = 2,
    ) -> List[float] | None:
        """Estimate Q values for an unseen state from nearby visited states."""
        if state in self.q_table:
            return self.get_values(state)

        query_tokens = str(state).split('|')
        scored: List[tuple[float, List[float]]] = []

        for known_state, known_values in self.q_table.items():
            known_tokens = str(known_state).split('|')
            if len(known_tokens) != len(query_tokens):
                continue

            exact_matches = 0
            proximity_bonus = 0.0
            compatible = True

            for query_token, known_token in zip(query_tokens, known_tokens):
                query_prefix, query_idx = self._parse_token(query_token)
                known_prefix, known_idx = self._parse_token(known_token)
                if query_prefix != known_prefix:
                    compatible = False
                    break
                if query_token == known_token:
                    exact_matches += 1
                    continue
                if query_idx is None or known_idx is None:
                    continue
                distance = abs(query_idx - known_idx)
                proximity_bonus += max(0.0, 0.5 - 0.2 * distance)

            if not compatible or exact_matches < min_exact_matches:
                continue

            score = float(exact_matches) + proximity_bonus
            scored.append((score, [float(v) for v in known_values]))

        if not scored:
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[: max(1, int(top_k))]
        weight_sum = sum(score for score, _ in top)
        if weight_sum <= 1e-12:
            return None

        blended = np.zeros(self.action_size, dtype=float)
        for score, values in top:
            blended += (score / weight_sum) * np.asarray(values, dtype=float)
        return [float(v) for v in blended]

    def select_action(self, state: str, rng: np.random.Generator, explore: bool) -> int:
        """Select an action by epsilon-greedy."""
        values = self._ensure_state(state)
        if explore and rng.random() < self.config.epsilon:
            return int(rng.integers(0, self.action_size))

        max_q = max(values)
        candidates = [idx for idx, q in enumerate(values) if q == max_q]
        return int(rng.choice(candidates))

    def update(self, state: str, action: int, reward: float, next_state: str) -> None:
        """Standard TD(0) update."""
        current_values = self._ensure_state(state)
        next_values = self._ensure_state(next_state)
        td_target = reward + self.config.gamma * max(next_values)
        td_error = td_target - current_values[action]
        current_values[action] += self.config.learning_rate * td_error

    def decay_epsilon(self) -> None:
        """Decay epsilon after each training episode."""
        new_value = self.config.epsilon * self.config.epsilon_decay
        self.config.epsilon = max(self.config.epsilon_min, new_value)

    def to_dict(self) -> dict:
        """Serialize the Q table."""
        return {
            'action_size': self.action_size,
            'learning_rate': self.config.learning_rate,
            'gamma': self.config.gamma,
            'epsilon': self.config.epsilon,
            'epsilon_min': self.config.epsilon_min,
            'epsilon_decay': self.config.epsilon_decay,
            'q_table': self.q_table,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> 'TabularQAgent':
        """Restore a Q table from serialized content."""
        config = QLearningConfig(
            learning_rate=float(payload['learning_rate']),
            gamma=float(payload['gamma']),
            epsilon=float(payload['epsilon']),
            epsilon_min=float(payload['epsilon_min']),
            epsilon_decay=float(payload['epsilon_decay']),
        )
        q_table = {
            str(state): [float(v) for v in values]
            for state, values in payload.get('q_table', {}).items()
        }
        return cls(action_size=int(payload['action_size']), config=config, q_table=q_table)
