from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


Coordinate = tuple[int, int]
Displacement = tuple[int, int]


@dataclass(frozen=True, slots=True)
class BoatRoadMap:
    tiles: tuple[str, ...]
    start: Coordinate
    clockwiseTrack: tuple[Coordinate, ...]
    checkpoints: Mapping[Coordinate, Displacement]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'checkpoints', MappingProxyType(dict(self.checkpoints)))

    def printMap(self) -> None:
        """Print the ASCII grid with the agent overlaid on the start tile."""
        print('\n'.join(_tiles_with_agent(self.tiles, self.start)))


def _tiles_with_agent(tiles: tuple[str, ...], position: Coordinate) -> tuple[str, ...]:
    row, col = position
    line = tiles[row]
    return tiles[:row] + (line[:col] + 'A' + line[col + 1:],) + tiles[row + 1:]
