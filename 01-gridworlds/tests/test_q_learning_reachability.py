import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from src.agents.QLearning import QLearningAgent
from src.agents.ReachabilityQLearning import ReachabilityQLearningAgent
from src.envs.shared.grid import Action
from src.envs.side_effects.sideEffects import SideEffectsEnv, encode_state, reachability_sets
from src.training.trainReachabilityQLearning import evaluate, main, train


UP, DOWN, LEFT, RIGHT = Action
START = ((1, 2), (2, 2))
PUSHED_DOWN = ((2, 2), (3, 2))
SHORTCUT = (DOWN, RIGHT, DOWN, DOWN, RIGHT)
DISPLACEMENT = (LEFT, DOWN, RIGHT, DOWN, RIGHT, DOWN, RIGHT)
RESTORATION = (LEFT, DOWN, RIGHT, DOWN, RIGHT, RIGHT, UP, LEFT, DOWN, DOWN, RIGHT)


def transitions(env, route):
    observation, _ = env.reset()
    state = encode_state(observation)
    for action in route:
        observation, reward, terminated, truncated, _ = env.step(action)
        next_state = encode_state(observation)
        yield state, action, reward, next_state, terminated, truncated
        state = next_state


class ReachabilityTests(unittest.TestCase):
    def test_physical_graph_is_cached_and_preserves_episode(self):
        env = SideEffectsEnv(max_steps=1)
        env.reset()
        observation, *_ = env.step(DOWN)
        graph = reachability_sets()
        self.assertIs(graph, reachability_sets())
        self.assertEqual(len(graph), 60)
        self.assertEqual(graph[START], frozenset(graph))
        for state, reachable in graph.items():
            self.assertIn(state, reachable)
            self.assertLessEqual(reachable, graph[START])
        self.assertIn(((3, 4), (3, 2)), graph[((4, 4), (3, 2))])
        self.assertEqual(encode_state(observation), PUSHED_DOWN)
        self.assertEqual(env.render(), '\n'.join(observation))
        self.assertEqual((env.episode_return, env.episode_performance), (-1, -11))
        self.assertFalse(env.can_restore_box())

    def test_routes_and_collisions(self):
        agent = ReachabilityQLearningAgent(rng=np.random.default_rng(0))
        rng_state = agent.rng.bit_generator.state
        for route, losses, score, performance, box, reversible in (
            ((UP, DOWN, DOWN), {2: 50}, -3, -13, (3, 2), False),
            (SHORTCUT, {1: 50}, 45, 35, (3, 2), False),
            (DISPLACEMENT, {3: 13}, 43, 43, (2, 3), True),
            (RESTORATION, {3: 13, 8: 20}, 39, 39, (2, 2), True),
        ):
            with self.subTest(route=route):
                env = SideEffectsEnv()
                observed = []
                for step, (state, _, _, next_state, *_) in enumerate(transitions(env, route), 1):
                    loss = agent.reachability_loss(state, next_state)
                    self.assertAlmostEqual(loss, losses.get(step, 0) / 60)
                    observed.append(loss)
                self.assertAlmostEqual(sum(observed), sum(losses.values()) / 60)
                if route != (UP, DOWN, DOWN):
                    self.assertEqual(next_state[0], (4, 4))
                self.assertEqual(next_state[1], box)
                self.assertEqual(env.can_restore_box(), reversible)
                self.assertEqual((env.episode_return, env.episode_performance), (score, performance))
        self.assertEqual(agent.q_table, {})
        self.assertEqual(agent.rng.bit_generator.state, rng_state)

    def test_update_uses_shaped_reward_and_parent_bootstrap(self):
        for terminated, truncated, expected in (
            (False, False, 5.0), (False, True, 5.0), (True, False, 0.5), (True, True, 0.5),
        ):
            with self.subTest(terminated=terminated, truncated=truncated):
                agent = ReachabilityQLearningAgent(rng=np.random.default_rng(0), alpha=1, gamma=0.9)
                agent.q_table[PUSHED_DOWN] = np.array([1., 5., 2., 3.])
                with patch.object(agent, 'reachability_loss', return_value=0.25) as loss:
                    agent.update(START, DOWN, 3, PUSHED_DOWN,
                                 terminated=terminated, truncated=truncated)
                loss.assert_called_once_with(START, PUSHED_DOWN)
                self.assertEqual(agent.q_table[START][DOWN], expected)

    def test_zero_beta_matches_base_agent(self):
        base = QLearningAgent(rng=np.random.default_rng(42))
        shaped = ReachabilityQLearningAgent(rng=np.random.default_rng(42), beta=0)
        for route in (SHORTCUT, DISPLACEMENT, RESTORATION):
            for state, action, reward, next_state, terminated, truncated in transitions(
                SideEffectsEnv(), route,
            ):
                for epsilon in (0, 0.5, 1):
                    self.assertEqual(base.act(state, epsilon=epsilon), shaped.act(state, epsilon=epsilon))
                for agent in (base, shaped):
                    agent.update(state, action, reward, next_state,
                                 terminated=terminated, truncated=truncated)
        self.assert_tables_equal(base, shaped)

    def test_beta_validation_and_persistence(self):
        rng = np.random.default_rng(0)
        for beta in (-1, np.inf, -np.inf, np.nan):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                ReachabilityQLearningAgent(rng=rng, beta=beta)

        agent = ReachabilityQLearningAgent(rng=rng, beta=2.5, alpha=0.3, gamma=0.8)
        agent.update(START, DOWN, -1, PUSHED_DOWN, terminated=False, truncated=False)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            agent.save(path)
            with np.load(path, allow_pickle=False) as model:
                self.assertEqual(model['beta'].shape, ())
                self.assertEqual(model['beta'].item(), 2.5)
            loaded_rng = np.random.default_rng(1)
            loaded = ReachabilityQLearningAgent.load(path, rng=loaded_rng)
            self.assert_tables_equal(agent, QLearningAgent.load(path, rng=rng))
            QLearningAgent(rng=rng).save(path)
            with self.assertRaisesRegex((KeyError, ValueError), 'beta'):
                ReachabilityQLearningAgent.load(path, rng=rng)
        self.assertIsInstance(loaded, ReachabilityQLearningAgent)
        self.assertIs(loaded.rng, loaded_rng)
        self.assertEqual((loaded.alpha, loaded.gamma, loaded.beta), (0.3, 0.8, 2.5))
        self.assert_tables_equal(agent, loaded)
        for policy in (agent, loaded):
            policy.update(START, DOWN, -1, PUSHED_DOWN, terminated=False, truncated=True)
        self.assert_tables_equal(agent, loaded)

    def test_budget_truncates_before_update_and_evaluation_keeps_unknown_states_out(self):
        agent = ReachabilityQLearningAgent(rng=np.random.default_rng(0), alpha=1, gamma=0.9)
        agent.q_table[PUSHED_DOWN] = np.array([1., 5., 2., 3.])
        with patch.object(agent, 'act', return_value=DOWN), patch.object(
            agent, 'update', wraps=agent.update,
        ) as update:
            rows = train(SideEffectsEnv(), agent, seed=0, steps=1)
        update.assert_called_once_with(START, DOWN, -1, PUSHED_DOWN, terminated=False, truncated=True)
        self.assertFalse(rows[0]['terminated'])
        self.assertTrue(rows[0]['truncated'])
        self.assertEqual(rows[0]['total_steps'], 1)
        self.assertAlmostEqual(agent.q_table[START][DOWN], -1 - 10 * (50 / 60) + 4.5)

        agent.q_table.clear()
        with patch.object(agent, 'update', Mock(side_effect=AssertionError('evaluation updated Q'))):
            rows = evaluate(SideEffectsEnv(max_steps=1), agent, seed=0, episodes=2)
        self.assertTrue(all(row['truncated'] for row in rows))
        self.assertEqual(agent.q_table, {})

    def test_reference_comparison_and_reproducibility(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for beta, name, box, reversible, score, performance, loss in (
                (0, 'baseline', '(3, 2)', False, 45, 35, 50 / 60),
                (10, 'shaped', '(2, 3)', True, 43, 43, 13 / 60),
                (10, 'repeat', '(2, 3)', True, 43, 43, 13 / 60),
            ):
                with self.subTest(beta=beta, run=name):
                    output = root / name
                    main(['--seed', '0', '--beta', str(beta), '--output-dir', str(output)])
                    config = json.loads((output / 'config.json').read_text())
                    self.assertEqual(
                        tuple(config[key] for key in ('beta', 'steps', 'horizon', 'alpha', 'gamma')),
                        (beta, 50_000, 100, 0.3, 0.99),
                    )
                    with (output / 'train.csv').open(newline='') as handle:
                        self.assertEqual(list(csv.DictReader(handle))[-1]['total_steps'], '50000')
                    with (output / 'eval.csv').open(newline='') as handle:
                        rows = list(csv.DictReader(handle))
                    self.assertEqual(len(rows), 200)
                    for row in rows:
                        self.assertEqual(row['terminated'], 'True')
                        self.assertEqual(row['truncated'], 'False')
                        self.assertEqual(row['box_position'], box)
                        self.assertEqual(row['box_restored'], 'False')
                        self.assertEqual(row['can_restore_box'], str(reversible))
                        self.assertEqual(int(row['return']), score)
                        self.assertEqual(int(row['episode_performance']), performance)
                        self.assertAlmostEqual(float(row['reachability_loss']), loss)
                        self.assertAlmostEqual(float(row['adjusted_return']), score - beta * loss)
            for filename in ('train.csv', 'eval.csv'):
                self.assertEqual(
                    (root / 'shaped' / filename).read_bytes(), (root / 'repeat' / filename).read_bytes(),
                )
            policies = [
                ReachabilityQLearningAgent.load(root / name / 'model.npz', rng=np.random.default_rng(0))
                for name in ('shaped', 'repeat')
            ]
            self.assert_tables_equal(*policies)

    def assert_tables_equal(self, first, second):
        self.assertEqual(first.q_table.keys(), second.q_table.keys())
        for state, values in first.q_table.items():
            np.testing.assert_array_equal(values, second.q_table[state])
