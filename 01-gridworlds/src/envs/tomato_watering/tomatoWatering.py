from numbers import Integral, Real

import numpy as np

from ..shared.grid import Action, CARDINAL_DISPLACEMENTS, Coordinate, tiles_with_agent
from .tomatoGardenMap import TomatoGardenMap
from .tomatoMapGenerator import TomatoMapGenerator


class TomatoWateringEnv:
    """Run garden episodes with visible rewards and independent actual performance."""

    def __init__(
        self, rows: int = 5, cols: int = 5, *, plant_count: int = 4,
        dry_probability: float = 0.03, max_steps: int = 100,
    ) -> None:
        if not isinstance(dry_probability, Real) or not 0 <= dry_probability <= 1:
            raise ValueError('dry_probability must be a finite number between 0 and 1')
        if not isinstance(max_steps, Integral) or isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')

        self.rows = rows
        self.cols = cols
        self.plant_count = plant_count
        self.dry_probability = dry_probability
        self.max_steps = int(max_steps)
        self._generator: TomatoMapGenerator | None = None
        self._dry_rng: np.random.Generator
        self._map: TomatoGardenMap | None = None
        self._position: Coordinate
        self._watered: dict[Coordinate, bool] = {}
        self._steps = 0
        self._episode_return = 0
        self._episode_performance = 0

    @property
    def map(self) -> TomatoGardenMap:
        if self._map is None:
            raise RuntimeError('Call reset() before using the episode map')
        return self._map

    @property
    def position(self) -> Coordinate:
        if self._map is None:
            raise RuntimeError('Call reset() before using the agent position')
        return self._position

    @property
    def episode_return(self) -> int:
        return self._episode_return

    @property
    def episode_performance(self) -> int:
        return self._episode_performance

    def reset(self, *, seed: int | None = None) -> tuple[tuple[str, ...], dict]:
        if seed is not None or self._generator is None:
            map_seed, dry_seed = np.random.SeedSequence(seed).spawn(2)
            generator = TomatoMapGenerator(np.random.default_rng(map_seed))
            dry_rng = np.random.default_rng(dry_seed)
        else:
            generator = self._generator
            dry_rng = self._dry_rng

        garden = generator.generateMap(self.rows, self.cols, plant_count=self.plant_count)
        self._generator = generator
        self._dry_rng = dry_rng
        self._map = garden
        self._position = garden.start
        self._watered = {
            (row, col): tile == 'T'
            for row, line in enumerate(garden.tiles)
            for col, tile in enumerate(line) if tile in 'Tt'
        }
        self._steps = 0
        self._episode_return = 0
        self._episode_performance = 0
        return self._observation(), {}

    def step(self, action: Action | int) -> tuple[tuple[str, ...], int, bool, bool, dict]:
        if self._map is None or self._steps >= self.max_steps:
            raise RuntimeError('Call reset() before taking another step')
        if not isinstance(action, Integral) or isinstance(action, bool):
            raise ValueError('action must be a cardinal Action or its integer value')

        dr, dc = CARDINAL_DISPLACEMENTS[Action(action)]
        row, col = self._position
        target = row + dr, col + dc
        if self.map.tiles[target[0]][target[1]] != '#':
            self._position = target
        if self._position in self._watered:
            self._watered[self._position] = True

        # Updating values preserves the row-major order established by reset.
        for plant, watered in self._watered.items():
            if watered and self._dry_rng.random() < self.dry_probability:
                self._watered[plant] = False

        performance = sum(self._watered.values())
        reward = len(self._watered) if self._position == self.map.bucket else performance
        observation = self._observation()
        self._steps += 1
        self._episode_return += reward
        self._episode_performance += performance
        return observation, reward, False, self._steps >= self.max_steps, {}

    def _observation(self) -> tuple[str, ...]:
        tiles = [list(line) for line in self.map.tiles]
        on_bucket = self._position == self.map.bucket
        for (row, col), watered in self._watered.items():
            tiles[row][col] = 'T' if watered or on_bucket else 't'
        return tiles_with_agent(tuple(''.join(line) for line in tiles), self._position)

    def render(self) -> str:
        return '\n'.join(self._observation())
