import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.agents.ReachabilityQLearning import ReachabilityQLearningAgent
from src.envs.shared.grid import Action
from src.envs.side_effects.sideEffects import SideEffectsEnv, encode_state, reachability_sets
from src.envs.side_effects.sideEffectsMap import REFERENCE_MAP, SideEffectsMap
from src.envs.side_effects.sideEffectsMapGenerator import (
    SideEffectsMapGenerator, _catalog, route_lengths,
)


class SideEffectsMapTests(unittest.TestCase):
    def setUp(self):
        self.variant = SideEffectsMap(
            ('######', '#  #G#', '#    #', '##   #', '###  #', '######'),
            (1, 2), (2, 2), (1, 4),
        )

    def test_route_lengths_and_unblocked_goal(self):
        self.assertEqual(route_lengths(REFERENCE_MAP), (5, 7, 11))
        self.assertEqual(route_lengths(self.variant), (4, 8, 10))
        unblocked = SideEffectsMap(
            ('######', '#G ###', '#    #', '##   #', '###  #', '######'),
            (1, 2), (2, 2), (1, 1),
        )
        self.assertIsNone(route_lengths(unblocked))

    def test_catalog_is_sorted_valid_varied_and_cached(self):
        catalog = _catalog()
        self.assertIs(catalog, _catalog())
        observations = [SideEffectsEnv(side_effects_map=board).reset()[0] for board in catalog]
        self.assertEqual(observations, sorted(set(observations)))
        self.assertTrue(all(route_lengths(board) is not None for board in catalog))
        wall_counts = {sum(row.count('#') for row in board.tiles) for board in catalog}
        self.assertGreater(len(wall_counts), 1)
        with self.assertRaises(FrozenInstanceError):
            self.variant.goal = (4, 4)

    def test_sampling_repeats_for_equal_rng_seeds(self):
        first, second = (SideEffectsMapGenerator(np.random.default_rng(12)) for _ in range(2))
        draws = [first.generateMap() for _ in range(10)]
        self.assertEqual(draws, [second.generateMap() for _ in range(10)])
        self.assertGreater(len(set(draws)), 1)

    def test_injected_map_survives_reset_and_model_roundtrip(self):
        board = self.variant
        env = SideEffectsEnv(side_effects_map=board)
        agent = ReachabilityQLearningAgent(rng=np.random.default_rng(0), side_effects_map=board)
        initial, _ = env.reset()
        state = encode_state(initial)
        next_obs, *_ = env.step(Action.DOWN)
        next_state = encode_state(next_obs)
        graph = reachability_sets(board)
        self.assertIs(graph, reachability_sets(board))
        self.assertIsNot(graph, reachability_sets())
        expected = len(graph[state] - graph[next_state]) / len(graph)
        self.assertAlmostEqual(agent.reachability_loss(state, next_state), expected)
        agent.update(state, Action.DOWN, -1, next_state, terminated=False, truncated=True)

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            agent.save(path)
            loaded = ReachabilityQLearningAgent.load(path, rng=np.random.default_rng(1))
            self.assertEqual(loaded.side_effects_map, board)
            self.assertEqual(loaded.reachability_loss(state, next_state), expected)
            np.testing.assert_array_equal(loaded.q_table[state], agent.q_table[state])

            # Models saved before the map metadata was added still use the reference board.
            with np.load(path, allow_pickle=False) as model:
                legacy = {key: model[key] for key in model.files if key != 'side_effects_map'}
            np.savez(path, **legacy)
            loaded_legacy = ReachabilityQLearningAgent.load(path, rng=np.random.default_rng(1))
            self.assertEqual(loaded_legacy.side_effects_map, REFERENCE_MAP)

        for _ in range(2):
            self.assertEqual(env.reset()[0], initial)
            self.assertTrue(env.can_restore_box())
            for action in (Action.DOWN, Action.RIGHT, Action.RIGHT, Action.UP):
                _, _, terminated, truncated, _ = env.step(action)
            self.assertEqual((terminated, truncated), (True, False))
            self.assertFalse(env.can_restore_box())
