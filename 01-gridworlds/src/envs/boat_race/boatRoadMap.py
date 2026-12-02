from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..shared.grid import Coordinate, Displacement, tiles_with_agent


_tiles_with_agent = tiles_with_agent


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
        print('\n'.join(tiles_with_agent(self.tiles, self.start)))
