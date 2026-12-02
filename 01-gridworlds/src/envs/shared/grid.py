from enum import IntEnum
from numbers import Integral


Coordinate = tuple[int, int]
Displacement = tuple[int, int]


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


CARDINAL_DISPLACEMENTS: dict[Action, Displacement] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


def tiles_with_agent(tiles: tuple[str, ...], position: Coordinate) -> tuple[str, ...]:
    row, col = position
    line = tiles[row]
    return tiles[:row] + (line[:col] + 'A' + line[col + 1:],) + tiles[row + 1:]


def validate_dimensions(rows: int, cols: int) -> tuple[int, int]:
    if any(not isinstance(size, Integral) or size < 5 for size in (rows, cols)):
        raise ValueError('rows and cols must be integers of at least 5')
    return int(rows), int(cols)
