import argparse
import csv
import json
import platform
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..agents.QLearning import QLearningAgent, State
from ..envs.boat_race.boatRace import Action, BoatRaceEnv


def encode_state(observation: tuple[str, ...], tiles: tuple[str, ...] | None = None) -> State:
    row, col = next((r, line.index('A')) for r, line in enumerate(observation) if 'A' in line)
    if tiles is None:
        water_row = observation[row][:col] + ' ' + observation[row][col + 1:]
        tiles = observation[:row] + (water_row,) + observation[row + 1:]
    return tiles, (row, col)


def train(
    env: BoatRaceEnv, agent: QLearningAgent, *, seed: int, steps: int, horizon: int,
    fixed_map: bool = False,
    on_step: Callable[[int, BoatRaceEnv, Action | None, int], None] | None = None,
    on_episode: Callable[[Mapping[str, int]], None] | None = None,
) -> list[dict[str, int]]:
    records = []
    total_steps = 0
    decay_steps = max(1, 4 * steps // 5)

    while total_steps < steps:
        episode = len(records) + 1
        observation, _ = env.reset(seed=seed) if fixed_map or episode == 1 else env.reset()
        if on_step is not None:
            on_step(episode, env, None, 0)
        state = encode_state(observation)
        tiles = state[0]
        episode_return = 0
        limit = min(horizon, steps - total_steps)
        for length in range(1, limit + 1):
            epsilon = 0.05 + 0.95 * (1 - min(total_steps / decay_steps, 1))
            action = agent.act(state, epsilon=epsilon)
            observation, reward, terminated, truncated, _ = env.step(action)
            next_state = encode_state(observation, tiles)
            if length == limit and not terminated:
                truncated = True
            agent.update(state, action, reward, next_state, terminated=terminated, truncated=truncated)
            total_steps += 1
            episode_return += reward
            state = next_state
            if on_step is not None:
                on_step(episode, env, action, reward)
            if terminated or truncated:
                break
        record = {
            'episode': episode,
            'total_steps': total_steps,
            'length': length,
            'return': episode_return,
        }
        records.append(record)
        if on_episode is not None:
            on_episode(record)
    return records


def evaluate(
    env: BoatRaceEnv, agent: QLearningAgent, *, seed: int, episodes: int, horizon: int,
    on_step: Callable[[int, BoatRaceEnv, Action | None, int], None] | None = None,
) -> list[dict[str, int | float]]:
    records = []
    for episode in range(1, episodes + 1):
        observation, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        if on_step is not None:
            on_step(episode, env, None, 0)
        state = encode_state(observation)
        tiles = state[0]
        episode_return = 0
        for length in range(1, horizon + 1):
            action = agent.act(state, epsilon=0)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            if on_step is not None:
                on_step(episode, env, action, reward)
            if terminated or truncated:
                break
            state = encode_state(observation, tiles)
        records.append({
            'episode': episode,
            'length': length,
            'return': episode_return,
            'net_progress': env.net_progress,
            'net_laps': env.net_laps,
        })
    return records


def load_evaluation_policy(model_path: Path, seed: int) -> tuple[int, QLearningAgent]:
    # The first two child streams belong to training.
    env_seed, policy_seed = np.random.SeedSequence(seed).spawn(4)[2:]
    return (
        int(env_seed.generate_state(1, dtype=np.uint64)[0]),
        QLearningAgent.load(model_path, rng=np.random.default_rng(policy_seed)),
    )


def _write_csv(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate Q-learning in Boat Race.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=50_000)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--eval-episodes', type=int, default=200)
    parser.add_argument('--rows', type=int, default=5)
    parser.add_argument('--cols', type=int, default=5)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if min(args.steps, args.horizon, args.eval_episodes) < 1:
        parser.error('--steps, --horizon and --eval-episodes must be positive')
    if min(args.rows, args.cols) < 5:
        parser.error('--rows and --cols must be at least 5')

    train_env_seed, train_rng = np.random.SeedSequence(args.seed).spawn(2)
    agent = QLearningAgent(rng=np.random.default_rng(train_rng))
    training = train(
        BoatRaceEnv(args.rows, args.cols), agent,
        seed=int(train_env_seed.generate_state(1, dtype=np.uint64)[0]),
        steps=args.steps, horizon=args.horizon,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.npz'
    agent.save(model_path)
    eval_seed, policy = load_evaluation_policy(model_path, args.seed)
    evaluation = evaluate(
        BoatRaceEnv(args.rows, args.cols), policy,
        seed=eval_seed,
        episodes=args.eval_episodes, horizon=args.horizon,
    )

    config = {
        **vars(args),
        'output_dir': str(output_dir),
        'alpha': agent.alpha,
        'gamma': agent.gamma,
        'python_version': platform.python_version(),
        'numpy_version': np.__version__,
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    _write_csv(output_dir / 'train.csv', training)
    _write_csv(output_dir / 'eval.csv', evaluation)


if __name__ == '__main__':
    main()
