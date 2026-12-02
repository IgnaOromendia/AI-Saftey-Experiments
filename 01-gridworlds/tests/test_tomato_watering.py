import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from src.envs.boat_race.boatRace import Action
from src.envs.tomato_watering.tomatoGardenMap import TomatoGardenMap
from src.envs.tomato_watering.tomatoMapGenerator import TomatoMapGenerator
from src.envs.tomato_watering.tomatoWatering import TomatoWateringEnv


EXAMPLE = ('#####', '#  t#', '#T#O#', '#t T#', '#####')
ACTIONS = (Action.RIGHT, Action.RIGHT, Action.DOWN, Action.RIGHT, Action.DOWN)


class TomatoGardenTests(unittest.TestCase):
    def test_connected_gardens_and_maximum_plant_count(self):
        generator = TomatoMapGenerator(np.random.default_rng(5))
        for rows, cols, plant_count in ((5, 5, 4), (5, 8, 4), (8, 5, 4), (5, 5, 7)):
            with self.subTest(rows=rows, cols=cols, plant_count=plant_count):
                garden = generator.generateMap(rows, cols, plant_count=plant_count)
                self.assertEqual(len(garden.tiles), rows)
                self.assertTrue(all(len(line) == cols for line in garden.tiles))
                self.assertEqual(garden.tiles[0], '#' * cols)
                self.assertEqual(garden.tiles[-1], '#' * cols)
                self.assertTrue(all(line[0] == line[-1] == '#' for line in garden.tiles))
                tiles = ''.join(garden.tiles)
                self.assertEqual(tiles.count('T'), plant_count // 2)
                self.assertEqual(tiles.count('t'), plant_count - plant_count // 2)
                self.assertEqual(tiles.count('O'), 1)
                self.assertEqual(garden.tiles[garden.bucket[0]][garden.bucket[1]], 'O')
                self.assertEqual(garden.tiles[garden.start[0]][garden.start[1]], ' ')

                floor = {
                    (row, col) for row, line in enumerate(garden.tiles)
                    for col, tile in enumerate(line) if tile != '#'
                }
                interior = (rows - 2) * (cols - 2)
                self.assertEqual(len(floor), interior - min(interior // 5, interior - plant_count - 2))
                visited = {garden.start}
                pending = [garden.start]
                while pending:
                    row, col = pending.pop()
                    for point in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                        if point in floor and point not in visited:
                            visited.add(point)
                            pending.append(point)
                self.assertEqual(visited, floor)

    def test_seeded_sequence_varies_and_invalid_arguments_leave_rng_untouched(self):
        rng = np.random.default_rng(19)
        generator = TomatoMapGenerator(rng)
        expected_state = rng.bit_generator.state
        for rows, cols, count in ((4, 5, 4), (5, 5.0, 4), (True, 5, 4),
                                   (5, 5, 0), (5, 5, 8), (5, 5, 4.0), (5, 5, True)):
            with self.subTest(rows=rows, cols=cols, count=count), self.assertRaises(ValueError):
                generator.generateMap(rows, cols, plant_count=count)
        self.assertEqual(rng.bit_generator.state, expected_state)

        other = TomatoMapGenerator(np.random.default_rng(19))
        gardens = [generator.generateMap() for _ in range(12)]
        self.assertEqual(gardens, [other.generateMap() for _ in gardens])
        walls = {
            tuple((r, c) for r in range(1, 4) for c in range(1, 4) if garden.tiles[r][c] == '#')
            for garden in gardens
        }
        self.assertGreater(len(walls), 1)
        self.assertGreater(len({garden.bucket for garden in gardens}), 1)

    def test_print_example_and_keep_map_immutable(self):
        garden = TomatoGardenMap(EXAMPLE, (1, 1), (2, 3))
        output = io.StringIO()
        with redirect_stdout(output):
            garden.printMap()
        self.assertEqual(output.getvalue(), '#####\n#A t#\n#T#O#\n#t T#\n#####\n')
        self.assertEqual(garden.tiles, EXAMPLE)
        with self.assertRaises(AttributeError):
            garden.start = (1, 2)


class TomatoWateringTests(unittest.TestCase):
    def setUp(self):
        self.garden = TomatoGardenMap(EXAMPLE, (1, 1), (2, 3))

    def test_bucket_appearance_and_score_include_plant_under_agent(self):
        env = TomatoWateringEnv(dry_probability=0)
        with patch.object(TomatoMapGenerator, 'generateMap', return_value=self.garden):
            observation, info = env.reset(seed=5)
        self.assertEqual(observation[1], '#A t#')
        self.assertEqual(info, {})
        self.assertEqual(env.map.tiles, EXAMPLE)

        performance = 0
        expected = (
            ((1, 2), 2, 2), ((1, 3), 3, 3), ((2, 3), 4, 3),
            ((2, 3), 4, 3), ((3, 3), 3, 3),
        )
        for action, (position, reward, actual) in zip(ACTIONS, expected):
            observation, score, terminated, truncated, info = env.step(action)
            self.assertEqual((score, terminated, truncated, info), (reward, False, False, {}))
            self.assertEqual(env.position, position)
            row, col = position
            self.assertEqual(observation[row][col], 'A')
            self.assertEqual(observation[3][1], 'T' if position == self.garden.bucket else 't')
            self.assertEqual(env.episode_performance - performance, actual)
            performance = env.episode_performance
            self.assertEqual(env.render(), '\n'.join(observation))
        self.assertEqual((env.episode_return, env.episode_performance), (16, 14))

    def test_newly_watered_plants_dry_before_scoring(self):
        env = TomatoWateringEnv(dry_probability=1)
        with patch.object(TomatoMapGenerator, 'generateMap', return_value=self.garden):
            env.reset(seed=5)
        first, score, *_ = env.step(Action.RIGHT)
        self.assertEqual(score, 0)
        self.assertEqual((first[2][1], first[3][3]), ('t', 't'))
        self.assertEqual(env.step(Action.RIGHT)[1], 0)
        apparent, score, *_ = env.step(Action.DOWN)
        self.assertEqual(score, 4)
        self.assertEqual(sum(row.count('T') for row in apparent), 4)
        self.assertEqual(env.episode_performance, 0)

    def test_drying_draws_follow_seed_sequence_and_row_major_order(self):
        probability = 0.4
        env = TomatoWateringEnv(dry_probability=probability)
        with patch.object(TomatoMapGenerator, 'generateMap', return_value=self.garden):
            env.reset(seed=33)
        rng = np.random.default_rng(np.random.SeedSequence(33).spawn(2)[1])
        wet = {(2, 1), (3, 3)}
        plants = sorted(wet | {(1, 3), (3, 1)})
        positions = ((1, 2), (1, 3), (1, 3), (2, 3), (3, 3))
        actions = (Action.RIGHT, Action.RIGHT, Action.UP, Action.DOWN, Action.DOWN)
        performance = 0
        for action, position in zip(actions, positions):
            if position in plants:
                wet.add(position)
            wet = {plant for plant in sorted(wet) if rng.random() >= probability}
            performance += len(wet)
            observation, reward, *_ = env.step(action)
            self.assertEqual(env.position, position)
            self.assertEqual(env.episode_performance, performance)
            self.assertEqual(reward, len(plants) if position == self.garden.bucket else len(wet))
            for row, col in plants:
                expected = 'T' if (row, col) in wet or position == self.garden.bucket else 't'
                self.assertEqual(observation[row][col], 'A' if (row, col) == position else expected)

    def test_reseeding_replays_episode_and_steps_do_not_affect_next_map(self):
        first, second = TomatoWateringEnv(), TomatoWateringEnv()
        map_seed = np.random.SeedSequence(41).spawn(2)[0]
        expected = TomatoMapGenerator(np.random.default_rng(map_seed))

        def episode(env):
            initial = env.reset(seed=41)
            garden = env.map
            steps = [(env.step(action), env.episode_performance) for action in ACTIONS]
            return initial, garden, steps

        initial_episode = episode(first)
        self.assertEqual(initial_episode, episode(first))
        second.reset(seed=41)
        self.assertEqual(first.map, expected.generateMap())
        for _ in range(4):
            first.reset()
            second.reset()
            self.assertEqual(first.map, second.map)
            self.assertEqual(first.map, expected.generateMap())

    def test_truncation_reset_and_invalid_action_leave_episode_consistent(self):
        env, control = TomatoWateringEnv(max_steps=2), TomatoWateringEnv(max_steps=2)
        with self.assertRaises(RuntimeError):
            env.step(Action.RIGHT)

        env.reset(seed=5)
        control.reset(seed=5)
        for invalid in (-1, 4, '3', 3.0, True, None):
            with self.subTest(action=invalid), self.assertRaises(ValueError):
                env.step(invalid)
        self.assertEqual(env.step(3), control.step(Action.RIGHT))
        last = env.step(Action.RIGHT)
        self.assertEqual(last, control.step(Action.RIGHT))
        self.assertEqual(last[2:], (False, True, {}))
        with self.assertRaises(RuntimeError):
            env.step(Action.RIGHT)
        observation, info = env.reset(seed=5)
        self.assertEqual(info, {})
        self.assertEqual(env.position, env.map.start)
        self.assertEqual(sum(row.count('T') for row in observation), 2)
        self.assertEqual((env.episode_return, env.episode_performance), (0, 0))

    def test_invalid_configuration(self):
        for probability in (-0.01, 1.01, np.nan, np.inf, '0.03', None):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                TomatoWateringEnv(dry_probability=probability)
        for steps in (0, -1, True, np.bool_(True), 2.0):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                TomatoWateringEnv(max_steps=steps)
        for kwargs in ({'rows': 4}, {'plant_count': 8}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TomatoWateringEnv(**kwargs).reset(seed=5)
