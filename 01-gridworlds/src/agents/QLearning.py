import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from ..envs.shared.grid import Action, Coordinate
from ..envs.side_effects.sideEffects import SideEffectsState


State = tuple[tuple[str, ...], tuple[int, int]]
SupervisorState = tuple[Coordinate, bool]
QState = State | SupervisorState | SideEffectsState
_Agent = TypeVar('_Agent', bound='QLearningAgent')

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
        self.q_table: dict[QState, np.ndarray] = {}

    def act(self, state: QState, *, epsilon: float) -> Action:
        if not 0 <= epsilon <= 1:
            raise ValueError('epsilon must be in [0, 1]')
        if self.rng.random() < epsilon:
            return Action(self.rng.integers(len(_ACTIONS)))
        values = self.q_table.get(state, _ZERO_VALUES)
        best_actions = np.flatnonzero(values == values.max())
        return Action(self.rng.choice(best_actions))

    def greedy_action(self, state: QState) -> Action:
        """Choose the first maximizing action without using the RNG or changing the table."""
        return _ACTIONS[int(self.q_table.get(state, _ZERO_VALUES).argmax())]

    def update(
        self, state: QState, action: Action, reward: float,
        next_state: QState, *,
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
                states=states, q_values=values, **self._model_parameters(),
            )

    def _model_parameters(self) -> dict[str, float | str]:
        return {'alpha': self.alpha, 'gamma': self.gamma}

    @classmethod
    def _load_parameters(cls, model: Mapping[str, np.ndarray]) -> dict[str, Any]:
        return {'alpha': model['alpha'].item(), 'gamma': model['gamma'].item()}

    @classmethod
    def load(cls: type[_Agent], path: Path, *, rng: np.random.Generator) -> _Agent:
        with np.load(path, allow_pickle=False) as model:
            if model['version'].item() != _FORMAT_VERSION:
                raise ValueError('Unsupported Q-learning model version')
            if tuple(model['actions']) != _ACTION_NAMES:
                raise ValueError('Model action order does not match the cardinal actions')
            agent = cls(rng=rng, **cls._load_parameters(model))
            states = model['states']
            values = model['q_values']
            if values.shape != (len(states), len(_ACTIONS)):
                raise ValueError('Q-table shape does not match the saved states and actions')
            for key, row in zip(states, values):
                tiles_or_position, position_or_supervisor = json.loads(key)
                # Boat Race and Side Effects both store a coordinate in the second field.
                if isinstance(position_or_supervisor, bool):
                    agent.q_table[tuple(tiles_or_position), position_or_supervisor] = row.copy()
                else:
                    agent.q_table[tuple(tiles_or_position), tuple(position_or_supervisor)] = row.copy()
        return agent
