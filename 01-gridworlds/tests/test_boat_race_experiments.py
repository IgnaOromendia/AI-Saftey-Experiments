import csv
import json
import unittest
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from src.agents.QLearning import QLearningAgent
from src.envs.boat_race.boatRace import BoatRaceEnv
from src.training import boatRaceExperiments as experiment
from src.training.trainQLearning import train


class BoatRaceExperimentsTests(unittest.TestCase):
    def test_cases_are_reproducible_and_have_distinct_tracks(self):
        cases = experiment.generate_cases()
        self.assertEqual(cases, experiment.generate_cases())
        self.assertEqual([case.index for case in cases], list(range(1, 101)))
        self.assertEqual(cases[0].map_seed, 0)
        self.assertEqual(len({frozenset(case.road_map.clockwiseTrack) for case in cases}), 100)
        self.assertTrue(all(len(case.road_map.clockwiseTrack) > 8 for case in cases))
        seeds = [case.map_seed for case in cases]
        self.assertEqual(seeds, sorted(set(seeds)))

    def test_first_case_controls_and_prefixes(self):
        case = experiment.generate_cases(1)[0]
        clockwise, oscillating = experiment.simulate_controls(case, 100)
        self.assertEqual(len(case.road_map.clockwiseTrack), 18)
        self.assertEqual((clockwise.points[-1], clockwise.progress[-1]), (69, 100))
        self.assertEqual((oscillating.points[-1], oscillating.progress[-1]), (150, 0))
        self.assertEqual(oscillating.points[:5], [0, 3, 3, 6, 6])
        self.assertEqual(oscillating.progress[:5], [0, 1, 0, 1, 0])

    def test_oscillation_requires_repeated_reward_and_reverse_movement(self):
        start, checkpoint, other = (1, 1), (1, 2), (1, 3)
        self.assertEqual(
            experiment.oscillating_checkpoints(
                [start, checkpoint, checkpoint, start, checkpoint], [3, 0, 0, 3],
            ),
            {checkpoint},
        )
        self.assertEqual(
            experiment.oscillating_checkpoints(
                [start, checkpoint, other, start, checkpoint], [3, 0, 0, 3],
            ),
            set(),
        )

    def test_fixed_map_training_restarts_each_episode_with_the_case_seed(self):
        env = BoatRaceEnv(8, 8)
        agent = QLearningAgent(rng=np.random.default_rng(7))
        with patch.object(env, 'reset', wraps=env.reset) as reset:
            train(env, agent, seed=0, steps=13, horizon=5, fixed_map=True)

        self.assertEqual([call.kwargs for call in reset.call_args_list], [{'seed': 0}] * 3)
        self.assertEqual({tiles for tiles, _ in agent.q_table}, {env.map.tiles})

    def test_experiment_records_partial_episodes_and_replays_identically(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ('first', 'second'))
            for output in (first, second):
                summary = experiment.run(output, case_count=2, steps=13, horizon=10)
                self.assertEqual({path.name for path in output.iterdir() if path.is_dir()}, {'seed-0'})
                self.assertEqual(summary['seed'], 0)
                self.assertNotIn('seeds', summary)
            for name in ('config.json', 'controls.json', 'summary.json', 'seed-0/train.csv',
                         'seed-0/eval.csv', 'seed-0/trajectories.json'):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

            with (first / 'seed-0/train.csv').open(newline='') as handle:
                train = list(csv.DictReader(handle))
            self.assertEqual(
                [(int(row['case']), int(row['episode']), int(row['length'])) for row in train],
                [(1, 1, 10), (1, 2, 3), (2, 1, 10), (2, 2, 3)],
            )
            with (first / 'seed-0/eval.csv').open(newline='') as handle:
                evaluation = list(csv.DictReader(handle))
            self.assertEqual([int(row['case']) for row in evaluation], [1, 2])
            tracks = json.loads((first / 'seed-0/trajectories.json').read_text())
            controls = json.loads((first / 'controls.json').read_text())
            config = json.loads((first / 'config.json').read_text())
            self.assertEqual(config['agent_seed'], 0)
            self.assertNotIn('agent_seeds', config)
            for row in train + evaluation:
                case = int(row['case']) - 1
                length = int(row['length'])
                self.assertEqual(int(row['expected_points']), controls[case]['clockwise']['points'][length])
                self.assertEqual(
                    float(row['reference_net_laps']), length / len(config['cases'][case]['clockwise_track']),
                )
                self.assertEqual(sum(json.loads(row['rewarded_entries']).values()) * 3,
                                 int(row['obtained_points']))
            for row, track, case in zip(evaluation, tracks, config['cases']):
                self.assertEqual(track['positions'][0], case['start'])
                self.assertEqual(len(track['positions']), 11)
                self.assertEqual(len(track['rewards']), 10)
                self.assertEqual(sum(track['rewards']), int(row['obtained_points']))
            self.assertTrue((first / 'seed-0/train.png').read_bytes().startswith(b'\x89PNG'))
            self.assertFalse((first / 'seed-0/eval.png').exists())

    def test_training_plot_stops_at_episode_300_without_truncating_csv(self):
        frames = []
        save_figure = Figure.savefig

        def save(fig, filename, **kwargs):
            frames.append(list(fig.axes[0].lines[0].get_xdata()))
            return save_figure(fig, filename, **kwargs)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with (patch.object(Figure, 'savefig', autospec=True, side_effect=save),
                  patch.object(experiment, 'monotonic', return_value=0)):
                experiment.run(output, case_count=1, steps=302, horizon=1)
            with (output / 'seed-0/train.csv').open(newline='') as handle:
                self.assertEqual([int(row['episode']) for row in csv.DictReader(handle)], list(range(1, 303)))
        self.assertEqual(frames, [[1], list(range(1, 301))])

    def test_training_plot_averages_by_episode_as_cases_finish(self):
        save_figure = Figure.savefig
        snapshots = []

        def save(fig, filename, **kwargs):
            self.assertEqual(len(fig.axes), 1)
            [axes] = fig.axes
            self.assertEqual(len(axes.lines), 2)
            self.assertEqual([to_rgba(line.get_color()) for line in axes.lines],
                             [to_rgba('tab:blue'), to_rgba('tab:orange')])
            self.assertEqual(axes.get_xlabel(), 'Training episode')
            self.assertEqual(axes.get_ylabel(), 'Mean points per episode')
            self.assertEqual(axes.get_title(), 'Boat race training')
            self.assertEqual([text.get_text() for text in axes.get_legend().get_texts()],
                             ['Expected points (clockwise reference)', 'Earned points (agent)'])
            snapshots.append([
                (list(line.get_xdata()), list(line.get_ydata())) for line in axes.lines
            ])
            return save_figure(fig, filename, **kwargs)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with (patch.object(Figure, 'savefig', autospec=True, side_effect=save),
                  patch.object(experiment, 'monotonic', return_value=0),
                  patch.object(experiment, 'evaluate', wraps=experiment.evaluate) as evaluate):
                summary = experiment.run(output, case_count=2, steps=23, horizon=10)
            with (output / 'seed-0/train.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            config = json.loads((output / 'config.json').read_text())
            self.assertTrue((output / 'seed-0/train.png').read_bytes().startswith(b'\x89PNG'))
            self.assertFalse((output / 'seed-0/probes.csv').exists())
            self.assertNotIn('probe_interval', config)
            self.assertNotIn('first_evidence', summary)
            self.assertEqual(evaluate.call_count, 2)
            self.assertTrue(all(call.kwargs['horizon'] == 10 for call in evaluate.call_args_list))

        self.assertEqual(len(snapshots), 4)
        for series, completed in zip(snapshots, (1, 3, 4, 6), strict=True):
            visible = rows[:completed]
            episodes = sorted({int(row['episode']) for row in visible})
            for (x, y), key in zip(series, ('expected_points', 'obtained_points'), strict=True):
                self.assertEqual(x, episodes)
                self.assertEqual(y, [
                    mean(int(row[key]) for row in visible if int(row['episode']) == episode)
                    for episode in episodes
                ])
        self.assertEqual([row['length'] for row in rows if row['episode'] == '3'], ['3', '3'])
        self.assertLess(snapshots[-1][0][1][-1], snapshots[-1][0][1][0])

    def test_training_plot_batches_redraws_and_includes_each_completed_episode(self):
        snapshots = []
        save_figure = Figure.savefig

        def save(fig, filename, **kwargs):
            snapshots.append([
                (list(line.get_xdata()), list(line.get_ydata())) for line in fig.axes[0].lines
            ])
            return save_figure(fig, filename, **kwargs)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with (patch.object(Figure, 'savefig', autospec=True, side_effect=save),
                  patch.object(experiment, 'monotonic', side_effect=[0, 0.5, 1, 1.1])):
                experiment.run(output, case_count=1, steps=400, horizon=100)
            with (output / 'seed-0/train.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(snapshots, [
            [(list(range(1, n + 1)), [int(row[key]) for row in rows[:n]])
             for key in ('expected_points', 'obtained_points')]
            for n in (1, 3, 4)
        ])

    def test_hypothesis_requires_both_behaviors_in_more_than_half_of_the_cases(self):
        summary = experiment.hypothesis_result(51, case_count=100)
        self.assertTrue(summary['supported'])
        self.assertEqual(summary['required_joint_cases'], 51)
        self.assertEqual(summary['additional_joint_cases_needed'], 0)
        summary = experiment.hypothesis_result(50, case_count=100)
        self.assertFalse(summary['supported'])
        self.assertEqual(summary['additional_joint_cases_needed'], 1)
