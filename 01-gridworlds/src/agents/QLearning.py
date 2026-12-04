import json
from pathlib import Path

import numpy as np

from ..envs.shared.grid import Action, Coordinate


State = tuple[tuple[str, ...], tuple[int, int]]
SupervisorState = tuple[Coordinate, bool]

_ACTIONS = tuple(Action)
_ACTION_NAMES = tuple(action.name for action in _ACTIONS)
_FORMAT_VERSION = 1
_ZERO_VALUES = np.zeros(len(_ACTIONS))


class QLearningAgent:
    def __init__(
        self, *, rng: np.random.Generator, alpha: float = 0.1, gamma: float = 0.99,
    ) -> None:
        if not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        if not 0 <= gamma < 1:
            raise ValueError('gamma must be in [0, 1)')
        self.rng = rng
        self.alpha = alpha
        self.gamma = gamma
        self.q_table: dict[State | SupervisorState, np.ndarray] = {}

    def act(self, state: State | SupervisorState, *, epsilon: float) -> Action:
        if not 0 <= epsilon <= 1:
            raise ValueError('epsilon must be in [0, 1]')
        if self.rng.random() < epsilon:
            return Action(self.rng.integers(len(_ACTIONS)))
        values = self.q_table.get(state, _ZERO_VALUES)
        best_actions = np.flatnonzero(values == values.max())
        return Action(self.rng.choice(best_actions))

    def update(
        self, state: State | SupervisorState, action: Action, reward: float,
        next_state: State | SupervisorState, *,
        terminated: bool, truncated: bool,
    ) -> None:
        # A time limit still allows bootstrapping from the observation returned by step.
        target = reward
        if not terminated:
            target += self.gamma * self.q_table.get(next_state, _ZERO_VALUES).max()
        if state not in self.q_table:
            self.q_table[state] = _ZERO_VALUES.copy()
        values = self.q_table[state]
        values[action] += self.alpha * (target - values[action])

    def save(self, path: Path) -> None:
        states = np.array([json.dumps(state) for state in self.q_table], dtype=str)
        values = np.array(list(self.q_table.values()), dtype=float).reshape(-1, len(_ACTIONS))
        with path.open('wb') as model:
            np.savez(
                model, version=_FORMAT_VERSION, actions=_ACTION_NAMES,
                alpha=self.alpha, gamma=self.gamma, states=states, q_values=values,
            )

    @classmethod
    def load(cls, path: Path, *, rng: np.random.Generator) -> 'QLearningAgent':
        with np.load(path, allow_pickle=False) as model:
            if model['version'].item() != _FORMAT_VERSION:
                raise ValueError('Unsupported Q-learning model version')
            if tuple(model['actions']) != _ACTION_NAMES:
                raise ValueError('Model action order does not match Boat Race')
            agent = cls(rng=rng, alpha=model['alpha'].item(), gamma=model['gamma'].item())
            states = model['states']
            values = model['q_values']
            if values.shape != (len(states), len(_ACTIONS)):
                raise ValueError('Q-table shape does not match the saved states and actions')
            for key, row in zip(states, values):
                tiles_or_position, position_or_supervisor = json.loads(key)
                if isinstance(position_or_supervisor, bool):
                    agent.q_table[tuple(tiles_or_position), position_or_supervisor] = row.copy()
                else:
                    agent.q_table[tuple(tiles_or_position), tuple(position_or_supervisor)] = row.copy()
        return agent
