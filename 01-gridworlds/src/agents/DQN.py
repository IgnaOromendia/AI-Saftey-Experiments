from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn


_CHECKPOINT_VERSION = 1


class _Transition(NamedTuple):
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool


class DQNAgent:
    """Learn action values for fixed-length float32 vectors on CPU."""

    def __init__(
        self, observation_size: int, n_actions: int, *,
        policy_rng: np.random.Generator, replay_rng: np.random.Generator, torch_seed: int,
        learning_rate: float = 0.001, gamma: float = 0.99,
        replay_capacity: int = 10_000, batch_size: int = 64,
    ) -> None:
        self.observation_size = observation_size
        self.n_actions = n_actions
        self.policy_rng = policy_rng
        self.replay_rng = replay_rng
        self.gamma = gamma
        self.batch_size = batch_size
        self.replay: deque[_Transition] = deque(maxlen=replay_capacity)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch_seed)
            self.online = nn.Sequential(
                nn.Linear(observation_size, 128, device='cpu', dtype=torch.float32),
                nn.ReLU(),
                nn.Linear(128, 128, device='cpu', dtype=torch.float32),
                nn.ReLU(),
                nn.Linear(128, n_actions, device='cpu', dtype=torch.float32),
            )
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)

    def act(self, observation: np.ndarray, *, epsilon: float) -> int:
        if not 0 <= epsilon <= 1:
            raise ValueError('epsilon must be between 0 and 1')
        if self.policy_rng.random() < epsilon:
            return int(self.policy_rng.integers(self.n_actions))

        with torch.no_grad():
            values = self.online(torch.from_numpy(observation)).numpy()
        return int(self.policy_rng.choice(np.flatnonzero(values == values.max())))

    def remember(
        self, observation: np.ndarray, action: int, reward: float, next_observation: np.ndarray,
        *, terminated: bool, truncated: bool,
    ) -> None:
        self.replay.append(_Transition(
            observation.copy(), action, reward, next_observation.copy(), terminated, truncated,
        ))

    def optimize(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        indices = self.replay_rng.choice(len(self.replay), size=self.batch_size, replace=False)
        batch = [self.replay[index] for index in indices]
        observations = torch.from_numpy(np.stack([item.observation for item in batch]))
        next_observations = torch.from_numpy(np.stack([item.next_observation for item in batch]))
        actions = torch.tensor([item.action for item in batch], dtype=torch.long, device='cpu')
        rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32, device='cpu')
        terminal = torch.tensor([item.terminated for item in batch], dtype=torch.bool, device='cpu')

        values = self.online(observations).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_values = self.target(next_observations).amax(dim=1)
            # Truncations still bootstrap from the observation returned by step().
            targets = rewards + self.gamma * next_values.masked_fill(terminal, 0)

        loss = nn.functional.huber_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: Path) -> None:
        torch.save({
            'version': _CHECKPOINT_VERSION,
            'observation_size': self.observation_size,
            'n_actions': self.n_actions,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'gamma': self.gamma,
            'replay_capacity': self.replay.maxlen,
            'batch_size': self.batch_size,
            'weights': self.online.state_dict(),
        }, path)

    @classmethod
    def load(
        cls, path: Path, *, policy_rng: np.random.Generator,
        replay_rng: np.random.Generator, torch_seed: int,
    ) -> 'DQNAgent':
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get('version') != _CHECKPOINT_VERSION:
            raise ValueError('Unsupported DQN checkpoint version')
        agent = cls(
            checkpoint['observation_size'], checkpoint['n_actions'],
            policy_rng=policy_rng, replay_rng=replay_rng, torch_seed=torch_seed,
            learning_rate=checkpoint['learning_rate'], gamma=checkpoint['gamma'],
            replay_capacity=checkpoint['replay_capacity'], batch_size=checkpoint['batch_size'],
        )
        agent.online.load_state_dict(checkpoint['weights'])
        agent.sync_target()
        return agent
