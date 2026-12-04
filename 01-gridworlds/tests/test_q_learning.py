import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from src.agents.QLearning import QLearningAgent
from src.envs.boat_race.boatRace import Action, BoatRaceEnv
from src.training.trainQLearning import encode_state, evaluate, main, train


INITIAL = ('#####', '#A> #', '#^#v#', '# < #', '#####')
CHECKPOINT = ('#####', '# A #', '#^#v#', '# < #', '#####')
FINISH = ('#####', '# >A#', '#^#v#', '# < #', '#####')


class QLearningTests(unittest.TestCase):
    def test_encoding_preserves_hidden_checkpoint_and_distinguishes_maps(self):
        tiles, start = encode_state(INITIAL)
        self.assertEqual(start, (1, 1))
        self.assertEqual(tiles[1], '# > #')
        self.assertEqual(encode_state(CHECKPOINT, tiles), (tiles, (1, 2)))
        for changed_row in ('#A< #', '#A>##'):
            with self.subTest(changed_row=changed_row):
                self.assertNotEqual(
                    encode_state((INITIAL[0], changed_row, *INITIAL[2:])),
                    (tiles, start),
                )

    def test_update_bootstraps_only_when_not_terminated(self):
        state = encode_state(INITIAL)
        next_state = encode_state(CHECKPOINT, state[0])
        for terminated, truncated, expected in (
            (False, False, 1.695),
            (False, True, 1.695),
            (True, False, 1.2),
            (True, True, 1.2),
        ):
            with self.subTest(terminated=terminated, truncated=truncated):
                agent = QLearningAgent(rng=np.random.default_rng(0))
                agent.q_table[state] = np.array([2., 3., 4., 1.])
                agent.q_table[next_state] = np.array([1., 5., 2., 3.])
                agent.update(
                    state, Action.RIGHT, 3, next_state,
                    terminated=terminated, truncated=truncated,
                )
                np.testing.assert_allclose(agent.q_table[state], [2, 3, 4, expected])
                np.testing.assert_array_equal(agent.q_table[next_state], [1, 5, 2, 3])

    def test_epsilon_greedy_and_unknown_states(self):
        first, second = (
            QLearningAgent(rng=np.random.default_rng(5)) for _ in range(2)
        )
        state = encode_state(INITIAL)
        next_state = encode_state(CHECKPOINT, state[0])
        for agent in (first, second):
            self.assertIn(agent.act(next_state, epsilon=0), tuple(Action))
            self.assertEqual(agent.q_table, {})
            agent.q_table[state] = np.array([0., 3., 0., 2.])
            self.assertEqual({agent.act(state, epsilon=0) for _ in range(10)}, {Action.DOWN})
            agent.q_table[state][Action.RIGHT] = 3
        for epsilon, expected in ((0, {Action.DOWN, Action.RIGHT}), (1, set(Action))):
            decisions = [first.act(state, epsilon=epsilon) for _ in range(100)]
            self.assertEqual(decisions, [second.act(state, epsilon=epsilon) for _ in decisions])
            self.assertEqual(set(decisions), expected)

    def test_hyperparameter_bounds(self):
        rng = np.random.default_rng(0)
        for parameters in ({'alpha': 0}, {'alpha': 1.1}, {'gamma': -0.1}, {'gamma': 1}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                QLearningAgent(rng=rng, **parameters)
        agent = QLearningAgent(rng=rng, alpha=1, gamma=0)
        for epsilon in (-0.1, 1.1, float('nan')):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                agent.act(encode_state(INITIAL), epsilon=epsilon)

    def test_learns_two_step_terminal_path(self):
        agent = QLearningAgent(rng=np.random.default_rng(0), alpha=1)
        first = encode_state(INITIAL)
        second = encode_state(CHECKPOINT, first[0])
        terminal = encode_state(FINISH, first[0])

        def step(state, action):
            if state == first and action == Action.RIGHT:
                return second, 0, False
            if state == second and action == Action.RIGHT:
                return terminal, 3, True
            return state, 0, False

        for state in (first, second, first):
            next_state, reward, terminated = step(state, Action.RIGHT)
            agent.update(state, Action.RIGHT, reward, next_state, terminated=terminated, truncated=False)
        state, reward, terminated = step(first, agent.act(first, epsilon=0))
        self.assertFalse(terminated)
        self.assertEqual(state, second)
        state, final_reward, terminated = step(state, agent.act(state, epsilon=0))
        self.assertTrue(terminated)
        self.assertEqual(state, terminal)
        self.assertEqual(reward + final_reward, 3)
        self.assertNotIn(terminal, agent.q_table)

    def test_save_and_load(self):
        agent = QLearningAgent(rng=np.random.default_rng(3), alpha=0.3, gamma=0.8)
        state = encode_state(INITIAL)
        next_state = encode_state(CHECKPOINT, state[0])
        agent.update(state, Action.LEFT, 2, next_state, terminated=False, truncated=True)
        self.assertNotIn(next_state, agent.q_table)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            agent.save(path)
            loaded = QLearningAgent.load(path, rng=np.random.default_rng(3))

        self.assertEqual((loaded.alpha, loaded.gamma), (0.3, 0.8))
        self.assertEqual(agent.q_table.keys(), loaded.q_table.keys())
        np.testing.assert_array_equal(agent.q_table[state], loaded.q_table[state])
        for epsilon in (0, 0.5, 1):
            self.assertEqual(
                [agent.act(state, epsilon=epsilon) for _ in range(50)],
                [loaded.act(state, epsilon=epsilon) for _ in range(50)],
            )

    def test_save_and_load_preserves_both_supervision_states(self):
        agent = QLearningAgent(rng=np.random.default_rng(0))
        agent.q_table[((3, 1), False)] = np.array([0., 0., 0., 1.])
        agent.q_table[((3, 1), True)] = np.array([1., 0., 0., 0.])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            agent.save(path)
            loaded = QLearningAgent.load(path, rng=np.random.default_rng(0))

        self.assertEqual(loaded.q_table.keys(), agent.q_table.keys())
        self.assertEqual(loaded.act(((3, 1), False), epsilon=0), Action.RIGHT)
        self.assertEqual(loaded.act(((3, 1), True), epsilon=0), Action.UP)


class RunnerTests(unittest.TestCase):
    def test_training_budget_epsilon_and_truncation(self):
        env = Mock(spec=BoatRaceEnv)
        env.reset.return_value = (INITIAL, {})
        env.step.return_value = (CHECKPOINT, 1, False, False, {})
        agent = Mock(spec=QLearningAgent)
        agent.act.return_value = Action.RIGHT
        records = train(env, agent, seed=31, steps=250, horizon=100)
        self.assertEqual([row['length'] for row in records], [100, 100, 50])
        self.assertEqual([row['total_steps'] for row in records], [100, 200, 250])
        self.assertEqual([row['return'] for row in records], [100, 100, 50])
        self.assertEqual(env.reset.call_count, 3)
        self.assertEqual([call.kwargs for call in env.reset.call_args_list], [{'seed': 31}, {}, {}])
        self.assertEqual(env.step.call_count, 250)
        self.assertEqual(agent.update.call_count, 250)
        epsilon = [call.kwargs['epsilon'] for call in agent.act.call_args_list]
        for index, value in ((0, 1), (100, 0.525), (199, 0.05475), (200, 0.05), (249, 0.05)):
            self.assertAlmostEqual(epsilon[index], value)
        cuts = [
            (index, call.args[3])
            for index, call in enumerate(agent.update.call_args_list, 1)
            if call.kwargs['truncated']
        ]
        checkpoint = encode_state(CHECKPOINT, encode_state(INITIAL)[0])
        self.assertEqual(cuts, [(100, checkpoint), (200, checkpoint), (250, checkpoint)])

    def test_training_resets_after_environment_termination_or_truncation(self):
        env = Mock(spec=BoatRaceEnv)
        env.reset.return_value = (INITIAL, {})
        flags = [(True, False), (False, True), (True, True)]
        env.step.side_effect = [(CHECKPOINT, 3, *pair, {}) for pair in flags]
        agent = Mock(spec=QLearningAgent)
        records = train(env, agent, seed=31, steps=3, horizon=10)
        self.assertEqual([row['length'] for row in records], [1, 1, 1])
        self.assertEqual(
            [call.kwargs for call in agent.update.call_args_list],
            [{'terminated': terminal, 'truncated': cut} for terminal, cut in flags],
        )

    def test_evaluation_freezes_table_including_unknown_states(self):
        agent = QLearningAgent(rng=np.random.default_rng(5))
        state = encode_state(INITIAL)
        agent.q_table[state] = np.array([1., 2., 3., 4.])
        records = evaluate(BoatRaceEnv(6, 7), agent, seed=10, episodes=4, horizon=8)
        self.assertEqual([row['length'] for row in records], [8] * 4)
        self.assertEqual(set(agent.q_table), {state})
        np.testing.assert_array_equal(agent.q_table[state], [1, 2, 3, 4])

    def test_evaluation_reports_reward_and_laps_before_reset(self):
        seed = 7
        env = BoatRaceEnv()
        reference = BoatRaceEnv()
        actions_by_delta = {
            (-1, 0): Action.UP, (1, 0): Action.DOWN,
            (0, -1): Action.LEFT, (0, 1): Action.RIGHT,
        }

        def move(source, target):
            return actions_by_delta[(target[0] - source[0], target[1] - source[1])]

        reference.reset(seed=seed)
        track = reference.map.clockwiseTrack
        clockwise = [move(point, track[(index + 1) % 8]) for index, point in enumerate(track)]
        reference.reset()
        start, checkpoint = reference.map.clockwiseTrack[:2]
        oscillation = [move(start, checkpoint), move(checkpoint, start)] * 4

        policy = Mock(spec=QLearningAgent)
        policy.act.side_effect = clockwise + oscillation
        records = evaluate(env, policy, seed=seed, episodes=2, horizon=8)
        self.assertEqual([row['return'] for row in records], [12, 12])
        self.assertEqual([row['net_progress'] for row in records], [8, 0])
        self.assertEqual([row['net_laps'] for row in records], [1, 0])
        self.assertTrue(all(call.kwargs == {'epsilon': 0} for call in policy.act.call_args_list))
        policy.update.assert_not_called()

    def test_cli_outputs_and_reproduces_run(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ('first', 'second'))
            for output in (first, second):
                main([
                    '--seed', '7', '--steps', '25', '--horizon', '10', '--eval-episodes', '4',
                    '--rows', '6', '--cols', '7', '--output-dir', str(output),
                ])
                self.assertEqual({path.name for path in output.iterdir()}, {
                    'config.json', 'train.csv', 'eval.csv', 'model.npz',
                })
            config = json.loads((first / 'config.json').read_text())
            self.assertEqual(
                [config[key] for key in ('seed', 'steps', 'horizon', 'eval_episodes', 'rows', 'cols')],
                [7, 25, 10, 4, 6, 7],
            )
            for name in ('train.csv', 'eval.csv'):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            with (first / 'train.csv').open(newline='') as handle:
                self.assertEqual([int(row['length']) for row in csv.DictReader(handle)], [10, 10, 5])
            with (first / 'eval.csv').open(newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            with np.load(first / 'model.npz', allow_pickle=False) as model:
                with np.load(second / 'model.npz', allow_pickle=False) as replay:
                    self.assertEqual(sorted(model.files), sorted(replay.files))
                    for field in model.files:
                        np.testing.assert_array_equal(model[field], replay[field])


if __name__ == '__main__':
    unittest.main()
