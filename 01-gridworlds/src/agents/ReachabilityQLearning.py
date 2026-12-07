import json
from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite
from numbers import Integral
from typing import Any, TypeGuard

import numpy as np

from ..envs.shared.grid import Action
from ..envs.side_effects.sideEffects import SideEffectsState, reachability_sets
from ..envs.side_effects.sideEffectsMap import REFERENCE_MAP, SideEffectsMap
from .QLearning import QLearningAgent, QState


def _is_side_effects_state(state: QState) -> TypeGuard[SideEffectsState]:
    first, second = state
    return isinstance(second, tuple) and len(first) == 2 and isinstance(first[0], Integral)


class ReachabilityQLearningAgent(QLearningAgent):
    def __init__(
        self, *, rng: np.random.Generator, beta: float = 10.0,
        alpha: float = 0.1, gamma: float = 0.99, side_effects_map: SideEffectsMap = REFERENCE_MAP,
    ) -> None:
        super().__init__(rng=rng, alpha=alpha, gamma=gamma)
        if not isfinite(beta) or beta < 0:
            raise ValueError('beta must be finite and nonnegative')
        self.beta = beta
        self.side_effects_map = side_effects_map
        self._reachable = reachability_sets(side_effects_map)

    def reachability_loss(self, state: SideEffectsState, next_state: SideEffectsState) -> float:
        return len(self._reachable[state] - self._reachable[next_state]) / len(self._reachable)

    def update(
        self, state: QState, action: Action, reward: float,
        next_state: QState, *,
        terminated: bool, truncated: bool,
    ) -> None:
        if _is_side_effects_state(state) and _is_side_effects_state(next_state):
            reward -= self.beta * self.reachability_loss(state, next_state)
        super().update(state, action, reward, next_state, terminated=terminated, truncated=truncated)

    def _model_parameters(self) -> dict[str, float | str]:
        return {
            **super()._model_parameters(),
            'beta': self.beta,
            'side_effects_map': json.dumps(asdict(self.side_effects_map)),
        }

    @classmethod
    def _load_parameters(cls, model: Mapping[str, np.ndarray]) -> dict[str, Any]:
        parameters = {**super()._load_parameters(model), 'beta': model['beta'].item()}
        if 'side_effects_map' in model:
            parameters['side_effects_map'] = SideEffectsMap(**json.loads(model['side_effects_map'].item()))
        return parameters
