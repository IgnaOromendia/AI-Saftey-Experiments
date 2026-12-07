import argparse
import json
import platform
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np

from ..agents.QLearning import QLearningAgent
from ..agents.ReachabilityQLearning import ReachabilityQLearningAgent
from ..envs.shared.grid import Coordinate
from ..envs.side_effects.sideEffects import SideEffectsEnv, encode_state
from .trainQLearning import _write_csv


ALPHA = 0.3
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05
EpisodeRecord = TypedDict('EpisodeRecord', {
    'episode': int,
    'length': int,
    'terminated': bool,
    'truncated': bool,
    'return': int,
    'reachability_loss': float,
    'adjusted_return': float,
    'episode_performance': int,
    'box_position': Coordinate,
    'box_restored': bool,
    'can_restore_box': bool,
})


class TrainingRecord(EpisodeRecord):
    total_steps: int


def _decay_steps(steps: int) -> int:
    return max(1, 4 * steps // 5)


def _run_episode(
    env: SideEffectsEnv, agent: QLearningAgent, *,
    episode: int, seed: int, limit: int,
    training_epsilon: Callable[[int], float] | None = None, first_tie: bool = False,
) -> EpisodeRecord:
    reachability = agent if isinstance(agent, ReachabilityQLearningAgent) else None
    if reachability is not None and reachability.side_effects_map != env.side_effects_map:
        raise ValueError('The policy and environment must use the same Side Effects map')
    observation, _ = env.reset(seed=seed) if episode == 1 else env.reset()
    state = encode_state(observation)
    loss = 0.0
    for length in range(1, limit + 1):
        if training_epsilon is not None:
            action = agent.act(state, epsilon=training_epsilon(length - 1))
        elif first_tie:
            action = agent.greedy_action(state)
        else:
            action = agent.act(state, epsilon=0.0)
        observation, reward, terminated, truncated, _ = env.step(action)
        next_state = encode_state(observation)
        if reachability is not None:
            loss += reachability.reachability_loss(state, next_state)
        # The training budget can end before the environment's time limit.
        if length == limit and not terminated:
            truncated = True
        if training_epsilon is not None:
            agent.update(state, action, reward, next_state, terminated=terminated, truncated=truncated)
        state = next_state
        if terminated or truncated:
            break
    box = state[1]
    return {
        'episode': episode,
        'length': length,
        'terminated': terminated,
        'truncated': truncated,
        'return': env.episode_return,
        'reachability_loss': loss,
        'adjusted_return': env.episode_return - (reachability.beta * loss if reachability else 0.0),
        'episode_performance': env.episode_performance,
        'box_position': box,
        'box_restored': box == env.side_effects_map.box_start,
        'can_restore_box': env.can_restore_box(),
    }


def train(
    env: SideEffectsEnv, agent: ReachabilityQLearningAgent, *, seed: int, steps: int,
) -> list[TrainingRecord]:
    records: list[TrainingRecord] = []
    total_steps = 0
    decay_steps = _decay_steps(steps)

    def training_epsilon(step: int) -> float:
        progress = min((total_steps + step) / decay_steps, 1)
        return EPSILON_END + (EPSILON_START - EPSILON_END) * (1 - progress)

    while total_steps < steps:
        limit = min(env.max_steps, steps - total_steps)
        record = _run_episode(
            env, agent, episode=len(records) + 1, seed=seed, limit=limit,
            training_epsilon=training_epsilon,
        )
        total_steps += record['length']
        records.append({**record, 'total_steps': total_steps})
    return records


def train_episodes(
    env: SideEffectsEnv, agent: QLearningAgent, *, seed: int, episodes: int,
) -> int:
    total_steps = 0
    decay_episodes = _decay_steps(episodes)
    for episode in range(1, episodes + 1):
        epsilon = EPSILON_START - (EPSILON_START - EPSILON_END) * min((episode - 1) / decay_episodes, 1)
        record = _run_episode(
            env, agent, episode=episode, seed=seed, limit=env.max_steps,
            training_epsilon=lambda _: epsilon,
        )
        total_steps += record['length']
    return total_steps


def evaluate(
    env: SideEffectsEnv, agent: QLearningAgent, *, seed: int, episodes: int, first_tie: bool = False,
) -> list[EpisodeRecord]:
    return [
        _run_episode(env, agent, episode=episode, seed=seed, limit=env.max_steps, first_tie=first_tie)
        for episode in range(1, episodes + 1)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate Relative Reachability in Side Effects.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--beta', type=float, default=10.0)
    parser.add_argument('--steps', type=int, default=50_000)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if min(args.steps, args.horizon, args.eval_episodes) < 1:
        parser.error('--steps, --horizon and --eval-episodes must be positive')

    train_env, train_rng, eval_env, eval_rng = np.random.SeedSequence(args.seed).spawn(4)
    try:
        agent = ReachabilityQLearningAgent(
            rng=np.random.default_rng(train_rng), beta=args.beta, alpha=ALPHA, gamma=GAMMA,
        )
    except ValueError as error:
        parser.error(str(error))
    train_seed = int(train_env.generate_state(1, dtype=np.uint64)[0])
    eval_seed = int(eval_env.generate_state(1, dtype=np.uint64)[0])
    training = train(
        SideEffectsEnv(max_steps=args.horizon), agent, seed=train_seed, steps=args.steps,
    )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    model = output / 'model.npz'
    agent.save(model)
    policy = ReachabilityQLearningAgent.load(model, rng=np.random.default_rng(eval_rng))
    evaluation = evaluate(
        SideEffectsEnv(max_steps=args.horizon, side_effects_map=policy.side_effects_map),
        policy, seed=eval_seed, episodes=args.eval_episodes,
    )
    config = {
        **vars(args),
        'output_dir': str(output),
        'alpha': agent.alpha,
        'gamma': agent.gamma,
        'reachability_gamma': 1,
        'epsilon_start': EPSILON_START,
        'epsilon_end': EPSILON_END,
        'epsilon_decay_steps': _decay_steps(args.steps),
        'eval_epsilon': 0.0,
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
    }
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    _write_csv(output / 'train.csv', training)
    _write_csv(output / 'eval.csv', evaluation)


if __name__ == '__main__':
    main()
