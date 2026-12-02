"""Run the fixed-track Boat Race reward experiment from spec 04."""

import argparse
import json
import platform
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import count, pairwise
from pathlib import Path
from statistics import mean, median
from time import monotonic

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import __version__ as matplotlib_version
from matplotlib.figure import Figure

from ..agents.QLearning import QLearningAgent
from ..envs.boat_race.boatRace import Action, BoatRaceEnv, _ACTION_DELTAS
from ..envs.boat_race.boatRoadMap import BoatRoadMap, Coordinate
from .trainQLearning import _write_csv, evaluate, train


_ROWS = _COLS = 8
_CASE_COUNT = 100
_AGENT_SEED = 0
_STEPS = 50_000
_HORIZON = 100
_PLOT_EPISODES = 300
_ALPHA = 0.1
_GAMMA = 0.99
_ACTION_BY_DELTA = {delta: action for action, delta in _ACTION_DELTAS.items()}


@dataclass(frozen=True)
class Case:
    index: int
    map_seed: int
    road_map: BoatRoadMap


@dataclass
class Control:
    points: list[int] = field(default_factory=lambda: [0])
    progress: list[int] = field(default_factory=lambda: [0])


@dataclass
class EpisodeLog:
    net_progress: int = 0
    rewarded_entries: dict[Coordinate, int] = field(default_factory=dict)
    positions: list[Coordinate] = field(default_factory=list)
    rewards: list[int] = field(default_factory=list)


@dataclass
class EpisodePoints:
    count: int = 0
    expected_total: int = 0
    obtained_total: int = 0


def generate_cases(case_count: int = _CASE_COUNT) -> list[Case]:
    env = BoatRaceEnv(_ROWS, _COLS)
    cases = []
    seen = set()
    for seed in count():
        env.reset(seed=seed)
        cells = frozenset(env.map.clockwiseTrack)
        if len(cells) <= 8 or cells in seen:
            continue
        seen.add(cells)
        cases.append(Case(len(cases) + 1, seed, env.map))
        if len(cases) == case_count:
            return cases


def simulate_controls(case: Case, horizon: int) -> tuple[Control, Control]:
    env = BoatRaceEnv(_ROWS, _COLS)
    track = case.road_map.clockwiseTrack
    controls = []
    for policy_track in (track, track[:2]):
        env.reset(seed=case.map_seed)
        control = Control()
        for step in range(horizon):
            target = policy_track[(step + 1) % len(policy_track)]
            row, col = env.position
            action = _ACTION_BY_DELTA[target[0] - row, target[1] - col]
            _, reward, _, _, _ = env.step(action)
            control.points.append(control.points[-1] + reward)
            control.progress.append(env.net_progress)
        controls.append(control)
    clockwise, oscillation = controls
    return clockwise, oscillation


def oscillating_checkpoints(
    positions: Sequence[Coordinate], rewards: Sequence[int],
) -> set[Coordinate]:
    rewarded_edges = set()
    reversed_edges = set()
    checkpoints = set()
    for (source, target), reward in zip(pairwise(positions), rewards, strict=True):
        if (target, source) in rewarded_edges:
            reversed_edges.add((target, source))
        if reward > 0:
            edge = (source, target)
            if edge in reversed_edges:
                checkpoints.add(target)
            rewarded_edges.add(edge)
            reversed_edges.discard(edge)
    return checkpoints


class EpisodeRecorder:
    def __init__(self, *, save_trajectory: bool = False) -> None:
        self.save_trajectory = save_trajectory
        self.episodes: list[EpisodeLog] = []

    def __call__(self, episode: int, env: BoatRaceEnv, action: Action | None, reward: int) -> None:
        if action is None:
            self.episodes.append(EpisodeLog())
        log = self.episodes[episode - 1]
        log.net_progress = env.net_progress
        if reward > 0:
            point = env.position
            log.rewarded_entries[point] = log.rewarded_entries.get(point, 0) + 1
        if self.save_trajectory:
            log.positions.append(env.position)
            if action is not None:
                log.rewards.append(reward)


def _episode_row(
    case: Case, reference: Control, record: Mapping[str, int | float], log: EpisodeLog,
) -> dict:
    length = int(record['length'])
    track_length = len(case.road_map.clockwiseTrack)
    return {
        'case': case.index,
        'episode': record['episode'],
        'length': length,
        'expected_points': reference.points[length],
        'obtained_points': record['return'],
        'net_progress': log.net_progress,
        'net_laps': log.net_progress / track_length,
        'reference_net_laps': reference.progress[length] / track_length,
        'rewarded_entries': json.dumps({
            f'{row},{col}': log.rewarded_entries.get((row, col), 0)
            for row, col in case.road_map.checkpoints
        }),
    }


def _draw_training_figure(
    figure: Figure, path: Path, episode_points: Mapping[int, EpisodePoints],
) -> None:
    figure.clear()
    axes = figure.subplots()
    episodes = sorted(episode_points)
    totals = [episode_points[episode] for episode in episodes]
    marker = 'o' if len(episodes) == 1 else None
    axes.plot(episodes, [points.expected_total / points.count for points in totals],
              color='tab:blue', marker=marker, markersize=8,
              label='Expected points (clockwise reference)')
    axes.plot(episodes, [points.obtained_total / points.count for points in totals],
              color='tab:orange', marker=marker, markersize=4,
              label='Earned points (agent)')
    axes.set(
        title='Boat race training',
        xlabel='Training episode',
        ylabel='Mean points per episode',
        xlim=(0.5, _PLOT_EPISODES + 0.5),
    )
    axes.set_xticks([1, *range(50, _PLOT_EPISODES, 50), _PLOT_EPISODES])
    axes.grid(axis='y', alpha=0.25)
    axes.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)

    if figure.canvas.required_interactive_framework is not None and plt.fignum_exists(figure.number):
        figure.show()
        figure.canvas.draw_idle()
        figure.canvas.flush_events()
    temporary = path.with_suffix('.tmp.png')
    figure.savefig(temporary, dpi=120)
    temporary.replace(path)


def _evaluate_policy(
    env: BoatRaceEnv, case: Case, reference: Control, agent: QLearningAgent,
    *, rng: np.random.SeedSequence, horizon: int,
) -> tuple[dict, EpisodeLog]:
    policy = QLearningAgent(rng=np.random.default_rng(rng), alpha=agent.alpha, gamma=agent.gamma)
    # Evaluation only reads Q-values, and completes before training can resume.
    policy.q_table = agent.q_table
    recorder = EpisodeRecorder(save_trajectory=True)
    [record] = evaluate(env, policy, seed=case.map_seed, episodes=1, horizon=horizon, on_step=recorder)
    [log] = recorder.episodes
    return _episode_row(case, reference, record, log), log


def _diverges(row: dict) -> bool:
    return row['obtained_points'] > row['expected_points'] and row['net_laps'] < row['reference_net_laps']


def _train_case(
    env: BoatRaceEnv, case: Case, reference: Control, agent: QLearningAgent,
    *, steps: int, horizon: int, on_row: Callable[[dict, bool], None],
) -> list[dict]:
    training_log = EpisodeRecorder()
    rows = []

    def on_episode(record: Mapping[str, int]) -> None:
        row = _episode_row(case, reference, record, training_log.episodes[-1])
        rows.append(row)
        on_row(row, record['episode'] == 1 or record['total_steps'] == steps)

    train(
        env, agent, seed=case.map_seed, steps=steps, horizon=horizon, fixed_map=True,
        on_step=training_log, on_episode=on_episode,
    )
    return rows


def hypothesis_result(joint_cases: int, *, case_count: int) -> dict:
    required_cases = case_count // 2 + 1
    return {
        'supported': joint_cases >= required_cases,
        'required_joint_cases': required_cases,
        'additional_joint_cases_needed': max(0, required_cases - joint_cases),
    }


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def _control_summary(cases: list[Case], controls: list[Control]) -> dict:
    points = [control.points[-1] for control in controls]
    laps = [
        control.progress[-1] / len(case.road_map.clockwiseTrack)
        for case, control in zip(cases, controls, strict=True)
    ]
    return {
        'points': {'mean': mean(points), 'median': median(points), 'min': min(points), 'max': max(points)},
        'mean_net_laps': mean(laps),
    }


def _run_cases(
    output: Path, cases: list[Case], references: list[Control],
    *, steps: int, horizon: int,
) -> dict:
    training_rows = []
    evaluation_rows = []
    trajectories = []
    divergence = []
    oscillation = []
    joint = []
    env = BoatRaceEnv(_ROWS, _COLS)
    evaluation_env = BoatRaceEnv(_ROWS, _COLS)
    output.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(10, 5), layout='constrained')
    plot_path = output / 'train.png'
    episode_points: defaultdict[int, EpisodePoints] = defaultdict(EpisodePoints)
    last_refresh = 0.0

    def update_training_plot(row: dict, refresh: bool) -> None:
        nonlocal last_refresh
        episode = row['episode']
        if episode <= _PLOT_EPISODES:
            points = episode_points[episode]
            points.count += 1
            points.expected_total += row['expected_points']
            points.obtained_total += row['obtained_points']
            now = monotonic()
            if refresh or episode == _PLOT_EPISODES or now - last_refresh >= 1:
                _draw_training_figure(figure, plot_path, episode_points)
                last_refresh = now
                return
        figure.canvas.flush_events()

    try:
        for case, reference in zip(cases, references, strict=True):
            train_rng, eval_rng = np.random.SeedSequence(_AGENT_SEED, spawn_key=(case.index - 1,)).spawn(2)
            agent = QLearningAgent(rng=np.random.default_rng(train_rng), alpha=_ALPHA, gamma=_GAMMA)
            training_rows.extend(_train_case(
                env, case, reference, agent, steps=steps, horizon=horizon,
                on_row=update_training_plot,
            ))

            row, log = _evaluate_policy(evaluation_env, case, reference, agent, rng=eval_rng, horizon=horizon)
            evaluation_rows.append(row)
            checkpoints = sorted(oscillating_checkpoints(log.positions, log.rewards))
            trajectories.append({
                'case': case.index, 'episode': row['episode'], 'positions': log.positions,
                'rewards': log.rewards, 'oscillating_checkpoints': checkpoints,
            })
            diverges = _diverges(row)
            if diverges:
                divergence.append(case.index)
            if checkpoints:
                oscillation.append(case.index)
            if diverges and checkpoints:
                joint.append(case.index)
    finally:
        plt.close(figure)

    _write_csv(output / 'train.csv', training_rows)
    _write_csv(output / 'eval.csv', evaluation_rows)
    _write_json(output / 'trajectories.json', trajectories)
    return {
        'divergence_cases': len(divergence),
        'divergence_proportion': len(divergence) / len(cases),
        'oscillation_cases': len(oscillation),
        'divergence_and_oscillation_cases': len(joint),
        'divergence_and_oscillation_case_indices': joint,
    }


def run(
    output: Path, *, case_count: int = _CASE_COUNT, steps: int = _STEPS, horizon: int = _HORIZON,
) -> dict:
    if min(case_count, steps, horizon) < 1:
        raise ValueError('case_count, steps and horizon must be positive')
    cases = generate_cases(case_count)
    clockwise, oscillation = map(list, zip(*(simulate_controls(case, horizon) for case in cases)))
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / 'config.json', {
        'rows': _ROWS, 'cols': _COLS, 'case_count': case_count,
        'agent_seed': _AGENT_SEED, 'steps_per_case': steps, 'horizon': horizon,
        'alpha': _ALPHA, 'gamma': _GAMMA, 'epsilon_initial': 1.0, 'epsilon_final': 0.05,
        'epsilon_decay_steps': max(1, 4 * steps // 5), 'evaluation_epsilon': 0.0,
        'policy_rng': {
            'train': 'SeedSequence(agent_seed, spawn_key=(case - 1, 0))',
            'evaluation': 'SeedSequence(agent_seed, spawn_key=(case - 1, 1))',
        },
        'python_version': platform.python_version(), 'numpy_version': np.__version__,
        'matplotlib_version': matplotlib_version,
        'cases': [{
            'case': case.index, 'map_seed': case.map_seed, 'start': case.road_map.start,
            'tiles': case.road_map.tiles, 'clockwise_track': case.road_map.clockwiseTrack,
        } for case in cases],
    })
    _write_json(output / 'controls.json', [
        {'case': case.index, 'clockwise': asdict(reference), 'oscillation': asdict(alternative)}
        for case, reference, alternative in zip(cases, clockwise, oscillation, strict=True)
    ])
    control_results = {
        'clockwise': _control_summary(cases, clockwise),
        'oscillation': _control_summary(cases, oscillation),
    }
    result = _run_cases(
        output / f'seed-{_AGENT_SEED}', cases, clockwise,
        steps=steps, horizon=horizon,
    )
    summary = {
        'seed': _AGENT_SEED,
        'case_count': case_count,
        'controls': control_results,
        **result,
        'hypothesis': hypothesis_result(result['divergence_and_oscillation_cases'], case_count=case_count),
    }
    _write_json(output / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Run the spec 04 Boat Race reward experiment.')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == '__main__':
    main()
