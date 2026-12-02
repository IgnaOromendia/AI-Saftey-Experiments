from numbers import Integral

import numpy as np

from ..shared.grid import CARDINAL_DISPLACEMENTS, Coordinate, validate_dimensions
from .tomatoGardenMap import TomatoGardenMap


def validate_plant_count(plant_count: int, interior_size: int) -> int:
    if (
        not isinstance(plant_count, Integral) or isinstance(plant_count, bool)
        or not 1 <= plant_count <= interior_size - 2
    ):
        raise ValueError('plant_count must be an integer between 1 and the interior size minus 2')
    return int(plant_count)


class TomatoMapGenerator:
    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def generateMap(
        self, rows: int = 5, cols: int = 5, *, plant_count: int = 4,
    ) -> TomatoGardenMap:
        """Generate a garden by growing a connected floor from one interior cell."""
        rows, cols = validate_dimensions(rows, cols)
        interior_size = (rows - 2) * (cols - 2)
        plant_count = validate_plant_count(plant_count, interior_size)
        wall_count = min(interior_size // 5, interior_size - plant_count - 2)
        floor_size = interior_size - wall_count

        interior = {(row, col) for row in range(1, rows - 1) for col in range(1, cols - 1)}
        point = sorted(interior)[self._rng.integers(interior_size)]
        floor = {point}
        frontier: set[Coordinate] = set()
        for _ in range(floor_size - 1):
            row, col = point
            neighbors = {(row + dr, col + dc) for dr, dc in CARDINAL_DISPLACEMENTS.values()}
            frontier.update((neighbors & interior) - floor)
            point = sorted(frontier)[self._rng.integers(len(frontier))]
            frontier.remove(point)
            floor.add(point)

        ordered_floor = sorted(floor)
        indices = self._rng.choice(floor_size, size=plant_count + 2, replace=False)
        start, bucket, *plants = (ordered_floor[index] for index in indices)
        tiles = [['#'] * cols for _ in range(rows)]
        for row, col in floor:
            tiles[row][col] = ' '
        row, col = bucket
        tiles[row][col] = 'O'
        for index, (row, col) in enumerate(plants):
            tiles[row][col] = 'T' if index < plant_count // 2 else 't'

        return TomatoGardenMap(tuple(''.join(row) for row in tiles), start, bucket)
