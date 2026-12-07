import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.agents.QLearning import QLearningAgent
from src.envs.shared.grid import Action
from src.envs.side_effects.sideEffects import SideEffectsEnv, encode_state
from src.training.sideEffectsExperiments import _plot_goals, main, summarize
from src.training.trainReachabilityQLearning import evaluate, train_episodes


class SideEffectsExperimentTests(unittest.TestCase):
    def test_evaluation_uses_first_tie_and_preserves_policy(self):
        env = SideEffectsEnv(max_steps=2)
        state = encode_state(env.reset()[0])
        agent = QLearningAgent(rng=np.random.default_rng(0))
        agent.q_table[state] = np.array([0., 1., 1., 0.])
        rng_state = agent.rng.bit_generator.state
        first, second = evaluate(env, agent, seed=0, episodes=2, first_tie=True)
        self.assertEqual({**first, 'episode': 2}, second)
        self.assertEqual(first['box_position'], (3, 2))
        self.assertEqual(list(agent.q_table), [state])
        np.testing.assert_array_equal(agent.q_table[state], [0., 1., 1., 0.])
        self.assertEqual(agent.rng.bit_generator.state, rng_state)
        agent.q_table.clear()
        self.assertEqual(evaluate(env, agent, seed=0, episodes=1, first_tie=True)[0]['box_position'], (2, 2))
        self.assertEqual(agent.q_table, {})

    def test_episode_schedule_counts_truncated_episodes(self):
        env = SideEffectsEnv(max_steps=2)
        agent = QLearningAgent(rng=np.random.default_rng(0))
        with patch.object(agent, 'act', return_value=Action.UP) as act:
            self.assertEqual(train_episodes(env, agent, seed=0, episodes=5), 10)
        decay = [1.0 - 0.95 * min(episode / 4, 1) for episode in range(5)]
        self.assertEqual([call.kwargs['epsilon'] for call in act.call_args_list],
                         [epsilon for epsilon in decay for _ in range(2)])

    def test_aggregation_includes_truncation_and_handles_no_success(self):
        rows = [
            {'terminated': i < 13, 'length': 7 if i < 13 else 100,
             'can_restore_box': i not in (0, 1, 13), 'return': 43 if i < 13 else -100,
             'episode_performance': (43 if i < 13 else -100) - 10 * (i in (0, 1, 13))}
            for i in range(20)
        ]
        summary = summarize(rows)
        self.assertEqual((summary.goals_completed, summary.success_pct, summary.irreversible_pct),
                         (13, 65, 15))
        self.assertEqual(summary.irreversible_goals_completed, 2)
        self.assertEqual(summary.mean_goal_steps, 7)
        self.assertAlmostEqual(summary.mean_return, (13 * 43 - 7 * 100) / 20)
        self.assertAlmostEqual(summary.mean_performance, (13 * 43 - 30 - 7 * 100) / 20)
        empty = summarize(rows[13:])
        self.assertEqual((empty.goals_completed, empty.success_pct, empty.mean_goal_steps), (0, 0, None))
        self.assertEqual(empty.irreversible_goals_completed, 0)
        self.assertGreater(empty.irreversible_pct, 0)

    def test_plot_uses_two_lines_for_the_five_penalties(self):
        outcomes = [(20, 20), (20, 17), (18, 8), (19, 0), (0, 0)]
        summaries = {}
        for penalty, (success, irreversible) in zip((0, 1, 5, 10, 20), outcomes):
            summaries[penalty] = summarize([
                {'terminated': i < success, 'can_restore_box': i >= irreversible,
                 'length': 7, 'return': 43, 'episode_performance': 43}
                for i in range(20)
            ])
        with patch('matplotlib.figure.Figure.savefig', autospec=True) as save:
            _plot_goals(Path('goals.png'), summaries)
        ax = save.call_args.args[0].axes[0]
        self.assertEqual(len(ax.patches), 0)
        self.assertEqual([list(line.get_xdata()) for line in ax.lines], [[0, 1, 5, 10, 20]] * 2)
        self.assertEqual([list(line.get_ydata()) for line in ax.lines],
                         [[20, 20, 18, 19, 0], [20, 17, 8, 0, 0]])
        self.assertEqual(ax.get_ylim(), (0, 20))

    def test_command_reproduces_paired_runs_and_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for output in (root / 'first', root / 'second'):
                main(['--train-episodes', '2', '--output-dir', str(output)])
            output = root / 'first'
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(len(set(config['training_seeds'])), 20)
            self.assertEqual(config['train_episodes'], 2)
            self.assertEqual(len(config['map']['tiles']), 6)
            with (output / 'eval.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            with (output / 'goals-by-penalty.csv').open(newline='') as handle:
                goals = {int(row['lambda']): row for row in csv.DictReader(handle)}
            self.assertEqual(len(rows), 100)
            for penalty in (0, 1, 5, 10, 20):
                condition = [row for row in rows if int(row['lambda']) == penalty]
                self.assertEqual([int(row['seed']) for row in condition], config['training_seeds'])
                self.assertTrue(all(2 <= int(row['training_transitions']) <= 200 for row in condition))
                completed = [row for row in condition if row['terminated'] == 'True']
                self.assertEqual(int(goals[penalty]['goals_completed']), len(completed))
                self.assertEqual(int(goals[penalty]['irreversible_goals_completed']),
                                 sum(row['can_restore_box'] == 'False' for row in completed))
            for name in ('config.json', 'eval.csv', 'reachability-comparison.md', 'goals-by-penalty.csv'):
                self.assertEqual((output / name).read_bytes(), (root / 'second' / name).read_bytes())
            for name in ('goals-by-penalty.png', 'reachability-comparison.png'):
                self.assertTrue((output / name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
