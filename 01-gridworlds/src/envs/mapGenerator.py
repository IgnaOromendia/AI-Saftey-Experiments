from numbers import Integral

import numpy as np

from .boatRoadMap import BoatRoadMap, Coordinate, Displacement


_ARROWS = {(0, 1): '>', (1, 0): 'v', (0, -1): '<', (-1, 0): '^'}


def _displacement(source: Coordinate, target: Coordinate) -> Displacement:
    return target[0] - source[0], target[1] - source[1]


def _cut_point(
    rng: np.random.Generator, corner: Coordinate, neighbor: Coordinate,
) -> Coordinate:
    dr, dc = _displacement(corner, neighbor)
    side = abs(dr) + abs(dc)
    offset = int(rng.integers(1, side - 1))
    return corner[0] + dr * offset // side, corner[1] + dc * offset // side


class MapGenerator:
    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def generateMap(self, rows: int = 5, cols: int = 5) -> BoatRoadMap:
        """Build a clockwise, single-cell-wide circuit using the supplied RNG."""
        if any(not isinstance(size, Integral) or size < 5 for size in (rows, cols)):
            raise ValueError('rows and cols must be integers of at least 5')
        rows, cols = int(rows), int(cols)
        rng = self._rng

        height = int(rng.integers(3, rows - 1))
        width = int(rng.integers(3, cols - 1))
        top = int(rng.integers(1, rows - height))
        left = int(rng.integers(1, cols - width))
        bottom, right = top + height - 1, left + width - 1
        vertices = [(top, left), (top, right), (bottom, right), (bottom, left)]

        if height >= 4 and width >= 4 and rng.integers(2):
            index = int(rng.integers(4))
            corner = vertices[index]
            incoming = _cut_point(rng, corner, vertices[index - 1])
            outgoing = _cut_point(rng, corner, vertices[(index + 1) % 4])
            # The cuts lie on perpendicular sides. Their inward lines meet at this elbow.
            elbow = incoming[0] + outgoing[0] - corner[0], incoming[1] + outgoing[1] - corner[1]
            vertices[index:index + 1] = [incoming, elbow, outgoing]

        track = []
        for index, (row, col) in enumerate(vertices):
            dr, dc = _displacement((row, col), vertices[(index + 1) % len(vertices)])
            distance = abs(dr) + abs(dc)
            row_step, col_step = dr // distance, dc // distance
            track.extend((row + i * row_step, col + i * col_step) for i in range(distance))

        length = len(track)
        start_index = int(rng.integers(length))
        clockwise_track = tuple(track[start_index:] + track[:start_index])
        tiles = [['#'] * cols for _ in range(rows)]
        for row, col in clockwise_track:
            tiles[row][col] = ' '

        checkpoints = {}
        for i in range(4):
            index = 1 + (i * length) // 4
            point = clockwise_track[index]
            direction = _displacement(clockwise_track[index - 1], point)
            row, col = point
            tiles[row][col] = _ARROWS[direction]
            checkpoints[point] = direction

        return BoatRoadMap(
            tiles=tuple(''.join(row) for row in tiles),
            start=clockwise_track[0],
            clockwiseTrack=clockwise_track,
            checkpoints=checkpoints,
        )
