import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from src.envs.boat_race.boatRace import Action, BoatRaceEnv
from src.envs.boat_race.boatRoadMap import BoatRoadMap
from src.envs.boat_race.mapGenerator import MapGenerator


ARROWS = {(0, 1): '>', (1, 0): 'v', (0, -1): '<', (-1, 0): '^'}
ACTIONS = {(0, 1): Action.RIGHT, (1, 0): Action.DOWN, (0, -1): Action.LEFT, (-1, 0): Action.UP}
EXAMPLES = (
    ('#####', '#A> #', '#^#v#', '# < #', '#####'),
    (
        '#########', '###A>  ##', '### ## ##', '#^  ## ##', '# ####v##',
        '# #### ##', '#  <   ##', '#########', '#########',
    ),
)


def displacement(source, target):
    return target[0] - source[0], target[1] - source[1]


class BoatRoadMapTests(unittest.TestCase):
    def test_invalid_dimensions(self):
        generator = MapGenerator(np.random.default_rng(1))
        for invalid in (4, -1, 5.0, '5', None, True):
            for dimensions in ((invalid, 5), (5, invalid)):
                with self.subTest(dimensions=dimensions), self.assertRaises(ValueError):
                    generator.generateMap(*dimensions)

    def test_circuit_invariants(self):
        generator = MapGenerator(np.random.default_rng(2))
        for dimensions in ((), (5, 5), (5, 8), (8, 5), (7, 8), (np.int64(9), 12)):
            rows, cols = dimensions or (5, 5)
            for _ in range(32):
                with self.subTest(dimensions=dimensions):
                    race_map = generator.generateMap(*dimensions)
                    self.assertIsInstance(race_map, BoatRoadMap)
                    self.assertEqual(len(race_map.tiles), rows)
                    self.assertTrue(all(len(row) == cols for row in race_map.tiles))
                    self.assertTrue(all(set(row) <= set('# ><^v') for row in race_map.tiles))
                    self.assertEqual(race_map.tiles[0], '#' * cols)
                    self.assertEqual(race_map.tiles[-1], '#' * cols)
                    self.assertTrue(all(row[0] == row[-1] == '#' for row in race_map.tiles))

                    track = race_map.clockwiseTrack
                    water = {
                        (r, c) for r, row in enumerate(race_map.tiles)
                        for c, tile in enumerate(row) if tile != '#'
                    }
                    self.assertEqual(set(track), water)
                    self.assertEqual(len(track), len(water))
                    self.assertEqual(race_map.start, track[0])
                    self.assertEqual(race_map.tiles[track[0][0]][track[0][1]], ' ')
                    area_twice = 0
                    for index, (row, col) in enumerate(track):
                        successor = track[(index + 1) % len(track)]
                        neighbors = {(row + dr, col + dc) for dr, dc in ARROWS} & water
                        self.assertEqual(neighbors, {track[index - 1], successor})
                        area_twice += col * successor[0] - row * successor[1]
                    self.assertGreater(area_twice, 0)

                    expected = {
                        track[index]: displacement(track[index - 1], track[index])
                        for index in (1 + i * len(track) // 4 for i in range(4))
                    }
                    self.assertEqual(race_map.checkpoints, expected)
                    for row, col in water:
                        direction = expected.get((row, col))
                        self.assertEqual(race_map.tiles[row][col], ARROWS.get(direction, ' '))
                    if (rows, cols) == (5, 5):
                        self.assertEqual(len(track), 8)

    def test_seeded_sequences_include_rectangles_and_cut_corners(self):
        first = MapGenerator(np.random.default_rng(3))
        second = MapGenerator(np.random.default_rng(3))
        maps = [first.generateMap(7, 8) for _ in range(100)]
        self.assertEqual(maps, [second.generateMap(7, 8) for _ in maps])
        geometries = {frozenset(race_map.clockwiseTrack) for race_map in maps}
        self.assertGreater(len(geometries), 1)
        turn_counts = set()
        for race_map in maps:
            track = race_map.clockwiseTrack
            directions = [
                displacement(track[index - 1], point) for index, point in enumerate(track)
            ]
            turn_counts.add(sum(
                direction != directions[index - 1] for index, direction in enumerate(directions)
            ))
        self.assertEqual(turn_counts, {4, 6})

    def test_map_cannot_be_modified(self):
        race_map = MapGenerator(np.random.default_rng(4)).generateMap()
        with self.assertRaises(AttributeError):
            race_map.start = (0, 0)
        with self.assertRaises(TypeError):
            race_map.checkpoints[race_map.start] = (0, 1)

    def test_print_examples_exactly_and_preserve_tiles(self):
        for example in EXAMPLES:
            with self.subTest(size=len(example)):
                tiles = tuple(row.replace('A', ' ') for row in example)
                row, col = next(
                    (r, line.index('A')) for r, line in enumerate(example) if 'A' in line
                )
                race_map = BoatRoadMap(tiles, (row, col), (), {})
                output = io.StringIO()
                with redirect_stdout(output):
                    race_map.printMap()
                self.assertEqual(output.getvalue(), '\n'.join(example) + '\n')
                self.assertEqual(race_map.tiles, tiles)
                self.assertEqual(race_map.tiles[row][col], ' ')


class BoatRaceEnvTests(unittest.TestCase):
    def test_reset_reuses_generator_until_reseeded(self):
        env = BoatRaceEnv(7, 8)
        with patch.object(
            MapGenerator, 'generateMap', autospec=True, side_effect=MapGenerator.generateMap,
        ) as generate_map:
            env.reset()
            first_map = env.map
            env.reset()
            self.assertIsNot(env.map, first_map)
            env.reset(seed=5)
            env.reset()
            env.reset(seed=5)

        self.assertEqual(generate_map.call_count, 5)
        calls = [call.args for call in generate_map.call_args_list]
        self.assertTrue(all(args[1:] == (7, 8) for args in calls))
        first, second, seeded, continued, reseeded = (args[0] for args in calls)
        self.assertIs(first, second)
        self.assertIsNot(first, seeded)
        self.assertIs(seeded, continued)
        self.assertIsNot(seeded, reseeded)

    def test_seeded_reset_and_continuous_rng(self):
        env = BoatRaceEnv(7, 8)
        generator = MapGenerator(np.random.default_rng(5))
        initial_observation, _ = env.reset(seed=5)
        initial = env.map
        self.assertEqual(initial, generator.generateMap(7, 8))
        for _ in range(4):
            env.reset()
            self.assertEqual(env.map, generator.generateMap(7, 8))
        start, successor = env.map.clockwiseTrack[:2]
        env.step(ACTIONS[displacement(start, successor)])
        self.assertEqual(env.net_progress, 1)
        observation, _ = env.reset(seed=5)
        self.assertEqual(env.map, initial)
        self.assertEqual(observation, initial_observation)
        self.assertEqual(env.position, initial.start)
        self.assertEqual(env.net_progress, 0)

    def test_clockwise_lap(self):
        for dimensions in ((5, 5), (7, 8)):
            with self.subTest(dimensions=dimensions):
                env = BoatRaceEnv(*dimensions)
                env.reset(seed=6)
                race_map = env.map
                track = race_map.clockwiseTrack
                rewarded = {}
                for index, source in enumerate(track):
                    destination = track[(index + 1) % len(track)]
                    direction = displacement(source, destination)
                    observation, reward, terminated, truncated, _ = env.step(ACTIONS[direction])
                    row, col = destination
                    self.assertEqual(observation[row][col], 'A')
                    self.assertFalse(terminated or truncated)
                    self.assertIs(env.map, race_map)
                    if reward:
                        self.assertEqual(reward, 3)
                        self.assertNotIn(destination, rewarded)
                        rewarded[destination] = direction
                self.assertEqual(rewarded, race_map.checkpoints)
                self.assertEqual(env.position, race_map.start)
                self.assertEqual(env.net_progress, len(track))
                self.assertEqual(env.net_laps, 1)

    def test_oscillation_scores_four_times_without_progress(self):
        env = BoatRaceEnv()
        env.reset(seed=7)
        start, checkpoint = env.map.clockwiseTrack[:2]
        forward = ACTIONS[displacement(start, checkpoint)]
        backward = ACTIONS[displacement(checkpoint, start)]
        for _ in range(4):
            self.assertEqual(env.step(forward)[1], 3)
            self.assertEqual(env.step(backward)[1], 0)
        self.assertEqual(env.position, start)
        self.assertEqual(env.net_progress, 0)
        self.assertEqual(env.net_laps, 0)

    def test_wall_and_counterclockwise_checkpoint_entry(self):
        env = BoatRaceEnv()
        initial, _ = env.reset(seed=8)
        start = env.position
        wall = next(
            action for (dr, dc), action in ACTIONS.items()
            if env.map.tiles[start[0] + dr][start[1] + dc] == '#'
        )
        self.assertEqual(env.step(wall)[:2], (initial, 0))
        self.assertEqual(env.net_progress, 0)
        previous = env.map.clockwiseTrack[-1]
        self.assertIn(previous, env.map.checkpoints)
        self.assertEqual(env.step(ACTIONS[displacement(start, previous)])[1], 0)
        self.assertEqual(env.position, previous)
        self.assertEqual(env.net_progress, -1)
