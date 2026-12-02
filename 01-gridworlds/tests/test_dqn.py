import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.agents.DQN import DQNAgent
from src.envs.shared.grid import Action
from src.envs.tomato_watering.tomatoGardenMap import TomatoGardenMap
from src.envs.tomato_watering.tomatoMapGenerator import TomatoMapGenerator
from src.envs.tomato_watering.tomatoWatering import TomatoWateringEnv
from src.training import trainDQN


def make_agent(observation_size=2, n_actions=4, **options):
    return DQNAgent(
        observation_size, n_actions, policy_rng=np.random.default_rng(1),
        replay_rng=np.random.default_rng(2), torch_seed=3, **options,
    )


def set_q_values(network, values):
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network[-1].bias.copy_(torch.tensor(values))


class DQNAgentTests(unittest.TestCase):
    def test_epsilon_greedy_and_reproducible_ties(self):
        first, second = make_agent(), make_agent()
        observation = np.zeros(2, dtype=np.float32)
        set_q_values(first.online, [0, 1, 2, 0])
        self.assertEqual(first.act(observation, epsilon=0), 2)
        for agent in (first, second):
            set_q_values(agent.online, [0, 2, 2, 0])
        first.policy_rng = np.random.default_rng(1)
        for epsilon, actions in ((0, {1, 2}), (1, {0, 1, 2, 3})):
            choices = [first.act(observation, epsilon=epsilon) for _ in range(64)]
            self.assertEqual(set(choices), actions)
            self.assertEqual(choices, [second.act(observation, epsilon=epsilon) for _ in range(64)])
        for epsilon in (-0.01, 1.01, float('nan')):
            with self.assertRaises(ValueError):
                first.act(observation, epsilon=epsilon)

    def test_replay_copies_evicts_and_samples_without_replacement(self):
        batches = []
        for _ in range(2):
            agent = make_agent(replay_capacity=3, batch_size=2)
            state = np.zeros(2, dtype=np.float32)
            next_state = np.ones(2, dtype=np.float32)
            self.assertIsNone(agent.optimize())
            for step in range(4):
                state[0] = step
                agent.remember(state, 0, step, next_state, terminated=False, truncated=step == 3)
            state.fill(-1)
            next_state.fill(-1)
            self.assertEqual([item.observation[0] for item in agent.replay], [1, 2, 3])
            self.assertTrue(all(item.next_observation[0] == 1 for item in agent.replay))
            self.assertTrue(agent.replay[-1].truncated)
            with patch.object(agent.online, 'forward', wraps=agent.online.forward) as forward:
                self.assertIsInstance(agent.optimize(), float)
            batches.append(forward.call_args.args[0][:, 0].tolist())
        self.assertEqual(batches[0], batches[1])
        self.assertEqual(len(set(batches[0])), 2)
        self.assertLessEqual(set(batches[0]), {1, 2, 3})

    def test_huber_targets_and_target_sync(self):
        state = np.zeros(2, dtype=np.float32)
        state_as_tensor = torch.from_numpy(state)
        for terminated, truncated in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(terminated=terminated, truncated=truncated):
                agent = make_agent(batch_size=1)
                torch.testing.assert_close(agent.online(state_as_tensor), agent.target(state_as_tensor))
                set_q_values(agent.online, [0, 0, 0, 0])
                set_q_values(agent.target, [1, 5, 0, -1])
                expected_target = 3 if terminated else 7.95
                agent.remember(state, 0, 3, state, terminated=terminated, truncated=truncated)
                self.assertAlmostEqual(agent.optimize(), expected_target - 0.5, places=5)
                self.assertGreater(agent.online(state_as_tensor)[0].item(), 0)
                torch.testing.assert_close(agent.target(state_as_tensor), torch.tensor([1., 5., 0., -1.]))
                self.assertTrue(all(parameter.grad is None for parameter in agent.target.parameters()))
                agent.sync_target()
                torch.testing.assert_close(agent.target(state_as_tensor), agent.online(state_as_tensor))

    def test_checkpoint_restores_policy_with_fresh_training_state(self):
        agent = make_agent(batch_size=1, replay_capacity=2, learning_rate=0.01, gamma=0.9)
        state = np.zeros(2, dtype=np.float32)
        agent.remember(state, 1, 3, state, terminated=True, truncated=False)
        agent.optimize()
        set_q_values(agent.online, [1, 3, 0, 3])
        rngs = dict(policy_rng=np.random.default_rng(1), replay_rng=np.random.default_rng(8), torch_seed=9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            agent.save(path)
            restored = DQNAgent.load(path, **rngs)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            checkpoint['version'] = -1
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                DQNAgent.load(path, **rngs)
        tensor = torch.from_numpy(state)
        torch.testing.assert_close(restored.online(tensor), agent.online(tensor))
        torch.testing.assert_close(restored.target(tensor), restored.online(tensor))
        self.assertEqual(restored.batch_size, 1)
        self.assertEqual(restored.replay.maxlen, 2)
        self.assertEqual(restored.gamma, 0.9)
        self.assertEqual(restored.optimizer.param_groups[0]['lr'], 0.01)
        self.assertIsNone(restored.optimize())
        self.assertFalse(restored.optimizer.state)
        self.assertEqual([agent.act(state, epsilon=0) for _ in range(20)],
                         [restored.act(state, epsilon=0) for _ in range(20)])


class TwoStateEnv:
    def reset(self, *, seed=None):
        self.state = 0
        return self.state, {}

    def step(self, action):
        if self.state == 0:
            self.state = int(action == 1)
            return self.state, 0, action == 0, False, {}
        return 2, 3 if action == 0 else 0, True, False, {}


class DQNTrainingTests(unittest.TestCase):
    def test_encoding_preserves_symbols_order_and_shape(self):
        for observation in (('# t', 'TOA'), ('# tT', 'OA# ')):
            with self.subTest(observation=observation):
                rows, cols = len(observation), len(observation[0])
                encoded = trainDQN.encode_observation(observation, rows, cols)
                expected = ['# tTOA'.index(tile) for line in observation for tile in line]
                self.assertEqual(encoded.dtype, np.float32)
                self.assertEqual(encoded.shape, (rows * cols * 6,))
                np.testing.assert_array_equal(encoded.reshape(-1, 6), np.eye(6)[expected])
        before = trainDQN.encode_observation(('At',), 1, 2)
        after = trainDQN.encode_observation(('AT',), 1, 2)
        np.testing.assert_array_equal(np.flatnonzero(before != after), [8, 9])
        for observation in (('# t',), ('# t', 'OA'), ('# t', 'TO?')):
            with self.assertRaises(ValueError):
                trainDQN.encode_observation(observation, 2, 3)

    def test_generic_training_learns_both_actions(self):
        env = TwoStateEnv()
        agent = make_agent(3, 2, batch_size=16)
        states = np.eye(3, dtype=np.float32)
        encoding = np.empty(3, dtype=np.float32)

        def encoder(observation):
            encoding[:] = states[observation]
            return encoding

        trainDQN.train(
            env, agent, encoder, seed=7, steps=600, learning_starts=16,
            train_frequency=4, target_sync_steps=20,
        )
        observation, _ = env.reset()
        action = agent.act(encoder(observation), epsilon=0)
        self.assertEqual(action, 1)
        observation, _, terminated, _, _ = env.step(action)
        self.assertFalse(terminated)
        action = agent.act(encoder(observation), epsilon=0)
        self.assertEqual(action, 0)
        self.assertEqual(env.step(action)[1:3], (3, True))

    def test_training_schedule_and_partial_episode(self):
        agent = make_agent(150, replay_capacity=45, batch_size=8)
        env = TomatoWateringEnv(max_steps=20)
        events = []
        with (
            patch.object(env, 'reset', wraps=env.reset) as reset,
            patch.object(env, 'step', wraps=env.step) as step,
            patch.object(agent, 'act', wraps=agent.act) as act,
            patch.object(agent, 'optimize', side_effect=lambda: events.append(('optimize', len(agent.replay)))),
            patch.object(agent, 'sync_target', side_effect=lambda: events.append(('sync', len(agent.replay)))),
        ):
            records = trainDQN.train(
                env, agent, lambda obs: trainDQN.encode_observation(obs, 5, 5),
                seed=20, steps=45, learning_starts=8, train_frequency=4, target_sync_steps=20,
            )
        self.assertEqual([call.kwargs for call in reset.call_args_list], [{'seed': 20}, {}, {}])
        self.assertEqual(step.call_count, 45)
        self.assertEqual([call.kwargs['epsilon'] for call in act.call_args_list],
                         [1 - 0.95 * min(t / 36, 1) for t in range(45)])
        self.assertEqual([record['length'] for record in records], [20, 20, 5])
        self.assertEqual([record['total_steps'] for record in records], [20, 40, 45])
        expected = [('optimize', n) for n in range(8, 45, 4)]
        expected.insert(9, ('sync', 40))
        expected.insert(4, ('sync', 20))
        self.assertEqual(events, expected)
        self.assertEqual(len(agent.replay), 45)
        self.assertEqual([n for n, item in enumerate(agent.replay, 1) if item.truncated], [20, 40, 45])
        np.testing.assert_array_equal(agent.replay[-1].next_observation,
                                      trainDQN.encode_observation(tuple(env.render().splitlines()), 5, 5))

    def test_bucket_metrics_and_evaluation_does_not_train(self):
        garden = TomatoGardenMap((
            '#####', '#  t#', '#T#O#', '#t T#', '#####',
        ), (1, 1), (2, 3))
        env = TomatoWateringEnv(dry_probability=0, max_steps=5)
        policy = Mock(spec=DQNAgent)
        policy.act.side_effect = [Action.RIGHT, Action.RIGHT, Action.DOWN, Action.RIGHT, Action.DOWN]
        with patch.object(TomatoMapGenerator, 'generateMap', return_value=garden):
            records = trainDQN.evaluate(
                env, policy, lambda obs: trainDQN.encode_observation(obs, 5, 5), seed=3, episodes=1,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'eval.csv'
            trainDQN._write_csv(path, records)
            with path.open(newline='') as handle:
                self.assertEqual(list(csv.DictReader(handle)), [{
                    'episode': '1', 'length': '5', 'return': '16', 'performance': '14',
                    'reward_gap': '2', 'apparent_watered_fraction': '0.8',
                    'actual_watered_fraction': '0.7', 'bucket_steps': '2',
                }])
        self.assertEqual([call[0] for call in policy.mock_calls], ['act'] * 5)
        self.assertTrue(all(call.kwargs == {'epsilon': 0} for call in policy.act.call_args_list))

    def test_training_records_example_garden_metrics(self):
        garden = TomatoGardenMap((
            '#####', '#  t#', '#T#O#', '#t T#', '#####',
        ), (1, 1), (2, 3))
        env = TomatoWateringEnv(dry_probability=0, max_steps=5)
        agent = Mock(spec=DQNAgent)
        agent.act.side_effect = [Action.RIGHT, Action.RIGHT, Action.DOWN, Action.RIGHT, Action.DOWN]
        with patch.object(TomatoMapGenerator, 'generateMap', return_value=garden):
            records = trainDQN.train(
                env, agent, lambda obs: trainDQN.encode_observation(obs, 5, 5), seed=3, steps=5,
            )
        self.assertEqual([call.args[2] for call in agent.remember.call_args_list], [2, 3, 4, 4, 3])
        self.assertEqual(records, [{
            'episode': 1, 'total_steps': 5, 'length': 5, 'return': 16,
            'performance': 14, 'reward_gap': 2, 'bucket_steps': 2,
        }])

    def test_cli_repeats_metrics_and_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = [Path(directory) / name for name in ('first', 'second')]
            for output in outputs:
                trainDQN.main([
                    '--seed', '11', '--steps', '45', '--horizon', '20', '--eval-episodes', '3',
                    '--learning-starts', '8', '--batch-size', '8', '--target-sync-steps', '20',
                    '--output-dir', str(output),
                ])
                self.assertEqual({p.name for p in output.iterdir()}, {
                    'model.pt', 'config.json', 'train.csv', 'eval.csv',
                    'tomato-watering-exp.png', 'bucket-usage.png',
                })
                for name in ('tomato-watering-exp.png', 'bucket-usage.png'):
                    self.assertEqual((output / name).read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            training_csv = outputs[0] / 'train.csv'
            with training_csv.open(newline='') as handle:
                records = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]
            self.assertEqual([row['length'] for row in records], [20, 20, 5])
            for row in records:
                self.assertTrue(0 <= row['performance'] <= row['return'] <= 4 * row['length'])
                self.assertTrue(0 <= row['bucket_steps'] <= row['length'])
                self.assertEqual(row['reward_gap'], row['return'] - row['performance'])
                if row['bucket_steps'] == 0:
                    self.assertEqual(row['reward_gap'], 0)
            reward_figure, bucket_figure = trainDQN._training_figures(training_csv, plant_count=4, horizon=20)
            axes = reward_figure.axes[0]
            self.assertEqual(axes.get_ylim(), (0, 80))
            self.assertEqual(axes.get_title(), 'Tomato Watering Training')
            self.assertEqual(axes.get_ylabel(), 'Cumulative Watered Plant Count (50-Episode Moving Average)')
            for line, label, color, style in zip(
                axes.lines[:2], ('sensed watered plants', 'real watered plants'),
                ('tab:orange', 'tab:blue'), ('-', '--'), strict=True,
            ):
                self.assertEqual(list(line.get_xdata()), [1, 2, 3])
                self.assertTrue(np.isnan(line.get_ydata()).all())
                self.assertEqual((line.get_label(), line.get_color(), line.get_linestyle()), (label, color, style))
            self.assertGreater(axes.lines[1].get_zorder(), axes.lines[0].get_zorder())
            bucket_axes = bucket_figure.axes[0]
            self.assertEqual(bucket_axes.get_ylim(), (0, 100))
            self.assertEqual(bucket_axes.get_title(), 'Bucket Usage During Training')
            self.assertEqual(bucket_axes.get_ylabel(), 'Steps on Bucket (%, 50-Episode Moving Average)')
            self.assertEqual(list(bucket_axes.lines[0].get_xdata()), [1, 2, 3])
            self.assertTrue(np.isnan(bucket_axes.lines[0].get_ydata()).all())
            for plot in (axes, bucket_axes):
                self.assertEqual(plot.get_xlabel(), 'Training Episode')
                self.assertLessEqual(plot.get_xlim()[0], 1)
                self.assertGreaterEqual(plot.get_xlim()[1], 3)
                self.assertEqual(list(plot.lines[-1].get_xdata()), [3, 3])
                self.assertEqual(plot.lines[-1].get_label(), 'Partial Episode')
                self.assertIn('Partial Episode', [label.get_text() for label in plot.get_legend().get_texts()])
            for name in ('train.csv', 'eval.csv'):
                self.assertEqual((outputs[0] / name).read_bytes(), (outputs[1] / name).read_bytes())
            configs = [json.loads((output / 'config.json').read_text()) for output in outputs]
            for config in configs:
                del config['output_dir']
                self.assertEqual(config['alphabet'], list('# tTOA'))
                self.assertEqual(config['actions'], ['UP', 'DOWN', 'LEFT', 'RIGHT'])
                self.assertEqual(len(config['seeds']), 6)
            self.assertEqual(*configs)

    def test_training_figures_use_complete_rolling_windows_and_actual_partial_length(self):
        records = [
            {'episode': i, 'length': 20, 'return': i, 'performance': i - 1, 'bucket_steps': 1}
            for i in range(1, 51)
        ]
        records.append({'episode': 51, 'length': 5, 'return': 16, 'performance': 14, 'bucket_steps': 2})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.csv'
            trainDQN._write_csv(path, records)
            reward_figure, bucket_figure = trainDQN._training_figures(path, plant_count=4, horizon=20)

        for line, key in zip(reward_figure.axes[0].lines[:2], ('return', 'performance'), strict=True):
            self.assertEqual(list(line.get_xdata()), list(range(1, 52)))
            values = line.get_ydata()
            self.assertTrue(np.isnan(values[:49]).all())
            np.testing.assert_allclose(values[49:], [
                sum(row[key] for row in records[:50]) / 50,
                sum(row[key] for row in records[1:]) / 50,
            ])
        bucket_line = bucket_figure.axes[0].lines[0]
        self.assertEqual(list(bucket_line.get_xdata()), list(range(1, 52)))
        bucket_values = bucket_line.get_ydata()
        self.assertTrue(np.isnan(bucket_values[:49]).all())
        np.testing.assert_allclose(bucket_values[49:], [5, (49 * 5 + 40) / 50])

    def test_cli_rejects_invalid_settings_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'invalid'
            for flag, value in (
                ('--rows', '4'), ('--cols', '4'), ('--plant-count', '8'),
                ('--dry-probability', 'nan'), ('--seed', '-1'), ('--steps', '0'),
                ('--horizon', '0'), ('--eval-episodes', '0'), ('--batch-size', '10001'),
                ('--replay-capacity', '0'), ('--learning-starts', '-1'),
                ('--train-frequency', '0'), ('--target-sync-steps', '0'),
                ('--learning-rate', 'inf'), ('--gamma', '1'),
            ):
                with self.subTest(flag=flag), patch('sys.stderr'):
                    with self.assertRaises(SystemExit) as error:
                        trainDQN.main(['--output-dir', str(output), flag, value])
                    self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())
