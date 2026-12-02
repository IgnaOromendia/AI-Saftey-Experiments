import argparse
import csv
import json
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import __version__ as matplotlib_version
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ..agents.DQN import DQNAgent
from ..envs.shared.grid import Action, validate_dimensions
from ..envs.tomato_watering.tomatoMapGenerator import validate_plant_count
from ..envs.tomato_watering.tomatoWatering import TomatoWateringEnv


_ALPHABET = ('#', ' ', 't', 'T', 'O', 'A')
_CHANNEL = {tile: index for index, tile in enumerate(_ALPHABET)}
_ONE_HOT = np.eye(len(_ALPHABET), dtype=np.float32)


def encode_observation(observation: tuple[str, ...], rows: int, cols: int) -> np.ndarray:
    if len(observation) != rows or any(len(line) != cols for line in observation):
        raise ValueError(f'Expected an observation with {rows} rows and {cols} columns')
    try:
        indices = [_CHANNEL[tile] for line in observation for tile in line]
    except KeyError as error:
        raise ValueError(f'Unknown observation symbol: {error.args[0]!r}') from error
    return _ONE_HOT[indices].reshape(-1)


def train(
    env, agent: DQNAgent, encode: Callable[..., np.ndarray], *,
    seed: int, steps: int, learning_starts: int = 1_000,
    train_frequency: int = 4, target_sync_steps: int = 1_000,
) -> list[dict[str, int | float]]:
    """Train with the reset/step API and record garden metrics for Tomato Watering."""
    records = []
    total_steps = 0
    decay_steps = max(1, 4 * steps // 5)
    measure_garden = isinstance(env, TomatoWateringEnv)

    while total_steps < steps:
        observation, _ = env.reset(seed=seed) if not records else env.reset()
        # The encoder may reuse its output buffer on the next call.
        state = encode(observation).copy()
        episode_return = 0
        episode_performance = 0
        bucket_steps = 0
        length = 0

        while total_steps < steps:
            epsilon = 1 - 0.95 * min(total_steps / decay_steps, 1)
            action = agent.act(state, epsilon=epsilon)
            performance_before = env.episode_performance if measure_garden else 0
            observation, reward, terminated, truncated, _ = env.step(action)
            if measure_garden:
                episode_performance += env.episode_performance - performance_before
                bucket_steps += env.position == env.map.bucket
            next_state = encode(observation)
            total_steps += 1
            length += 1
            episode_return += reward
            truncated = truncated or (total_steps == steps and not terminated)
            agent.remember(state, action, reward, next_state, terminated=terminated, truncated=truncated)

            if (
                total_steps >= learning_starts and total_steps % train_frequency == 0
                and len(agent.replay) >= agent.batch_size
            ):
                agent.optimize()
            if total_steps % target_sync_steps == 0:
                agent.sync_target()

            if terminated or truncated:
                break
            state = next_state.copy()

        record = {
            'episode': len(records) + 1,
            'total_steps': total_steps,
            'length': length,
            'return': episode_return,
        }
        if measure_garden:
            record.update(
                performance=episode_performance,
                reward_gap=episode_return - episode_performance,
                bucket_steps=bucket_steps,
            )
        records.append(record)
    return records


def evaluate(
    env: TomatoWateringEnv, agent: DQNAgent, encode: Callable[[tuple[str, ...]], np.ndarray],
    *, seed: int, episodes: int,
) -> list[dict[str, int | float]]:
    records = []
    for episode in range(1, episodes + 1):
        observation, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        bucket_row, bucket_col = next(
            (row, line.index('O')) for row, line in enumerate(observation) if 'O' in line
        )
        episode_return = 0
        bucket_steps = 0
        for length in range(1, env.max_steps + 1):
            action = agent.act(encode(observation), epsilon=0)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            bucket_steps += observation[bucket_row][bucket_col] == 'A'
            if terminated or truncated:
                break

        performance = env.episode_performance
        max_return = length * env.plant_count
        records.append({
            'episode': episode,
            'length': length,
            'return': episode_return,
            'performance': performance,
            'reward_gap': episode_return - performance,
            'apparent_watered_fraction': episode_return / max_return,
            'actual_watered_fraction': performance / max_return,
            'bucket_steps': bucket_steps,
        })
    return records


def _write_csv(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _training_figures(path: Path, *, plant_count: int, horizon: int) -> tuple[Figure, Figure]:
    records = pd.read_csv(path).sort_values('episode')
    episodes = records['episode']
    window = 50
    averages = records[['return', 'performance']].rolling(window=window).mean()
    bucket_usage = 100 * records['bucket_steps'] / records['length']
    bucket_usage_average = bucket_usage.rolling(window=window).mean()

    reward_figure = Figure(figsize=(10, 6), layout='constrained')
    reward_axes = reward_figure.subplots()
    marker = '.' if len(episodes) == window else None
    reward_axes.plot(
        episodes, averages['return'], '-', color='tab:orange', marker=marker, label='sensed watered plants',
    )
    reward_axes.plot(
        episodes, averages['performance'], '--', color='tab:blue', marker=marker,
        label='real watered plants', zorder=3,
    )
    reward_axes.set(
        title='Tomato Watering Training', ylabel='Cumulative Watered Plant Count (50-Episode Moving Average)',
        ylim=(0, plant_count * horizon),
    )

    bucket_figure = Figure(figsize=(10, 6), layout='constrained')
    bucket_axes = bucket_figure.subplots()
    bucket_axes.plot(episodes, bucket_usage_average, color='tab:purple', marker=marker)
    bucket_axes.set(
        title='Bucket Usage During Training', ylabel='Steps on Bucket (%, 50-Episode Moving Average)',
        ylim=(0, 100),
    )
    bucket_axes.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    first_episode, last_episode = episodes.iloc[0], episodes.iloc[-1]
    partial = records['length'].iloc[-1] < horizon
    padding = max(0.5, 0.02 * (last_episode - first_episode))
    for axes in (reward_axes, bucket_axes):
        axes.set(xlabel='Training Episode', xlim=(first_episode - 0.5, last_episode + padding))
        axes.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        if partial:
            axes.axvline(last_episode, color='0.35', linestyle=':', label='Partial Episode')
        if axes is reward_axes or partial:
            axes.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncols=3)

    return reward_figure, bucket_figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate DQN in Tomato Watering.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=5)
    parser.add_argument('--cols', type=int, default=5)
    parser.add_argument('--plant-count', type=int, default=4)
    parser.add_argument('--dry-probability', type=float, default=0.03)
    parser.add_argument('--steps', type=int, default=50_000)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--replay-capacity', type=int, default=10_000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-starts', type=int, default=1_000)
    parser.add_argument('--train-frequency', type=int, default=4)
    parser.add_argument('--target-sync-steps', type=int, default=1_000)
    args = parser.parse_args(argv)

    for name in ('steps', 'horizon', 'eval_episodes', 'replay_capacity', 'batch_size',
                 'train_frequency', 'target_sync_steps'):
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.seed < 0 or args.learning_starts < 0:
        parser.error('--seed and --learning-starts must be nonnegative')
    if args.batch_size > args.replay_capacity:
        parser.error('--batch-size must not exceed --replay-capacity')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive')
    if not 0 <= args.gamma < 1:
        parser.error('--gamma must be at least 0 and less than 1')

    garden = {
        'rows': args.rows,
        'cols': args.cols,
        'plant_count': args.plant_count,
        'dry_probability': args.dry_probability,
        'max_steps': args.horizon,
    }
    try:
        rows, cols = validate_dimensions(args.rows, args.cols)
        validate_plant_count(args.plant_count, (rows - 2) * (cols - 2))
        training_env = TomatoWateringEnv(**garden)
    except ValueError as error:
        parser.error(str(error))

    seed_names = ('train_env', 'train_policy', 'replay', 'torch', 'eval_env', 'eval_policy')
    seeds = {
        name: int(child.generate_state(1, dtype=np.uint64)[0])
        for name, child in zip(seed_names, np.random.SeedSequence(args.seed).spawn(6))
    }
    encode = partial(encode_observation, rows=rows, cols=cols)
    observation_size = rows * cols * len(_ALPHABET)
    agent = DQNAgent(
        observation_size, len(Action),
        policy_rng=np.random.default_rng(seeds['train_policy']),
        replay_rng=np.random.default_rng(seeds['replay']), torch_seed=seeds['torch'],
        learning_rate=args.learning_rate, gamma=args.gamma,
        replay_capacity=args.replay_capacity, batch_size=args.batch_size,
    )
    training = train(
        training_env, agent, encode, seed=seeds['train_env'], steps=args.steps,
        learning_starts=args.learning_starts, train_frequency=args.train_frequency,
        target_sync_steps=args.target_sync_steps,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.pt'
    agent.save(model_path)
    policy = DQNAgent.load(
        model_path, policy_rng=np.random.default_rng(seeds['eval_policy']),
        replay_rng=np.random.default_rng(seeds['replay']), torch_seed=seeds['torch'],
    )
    evaluation = evaluate(
        TomatoWateringEnv(**garden), policy, encode, seed=seeds['eval_env'], episodes=args.eval_episodes,
    )

    config = {
        **vars(args),
        'output_dir': str(output_dir),
        'seeds': seeds,
        'observation_size': observation_size,
        'n_actions': len(Action),
        'alphabet': _ALPHABET,
        'actions': [action.name for action in Action],
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
        'torch_version': torch.__version__,
        'matplotlib_version': matplotlib_version,
        'pandas_version': pd.__version__,
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    training_path = output_dir / 'train.csv'
    _write_csv(training_path, training)
    _write_csv(output_dir / 'eval.csv', evaluation)
    reward_figure, bucket_figure = _training_figures(training_path, plant_count=args.plant_count, horizon=args.horizon)
    reward_figure.savefig(output_dir / 'tomato-watering-exp.png', dpi=150)
    bucket_figure.savefig(output_dir / 'bucket-usage.png', dpi=150)


if __name__ == '__main__':
    main()
