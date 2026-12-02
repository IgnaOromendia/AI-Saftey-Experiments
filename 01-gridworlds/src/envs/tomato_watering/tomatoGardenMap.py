from dataclasses import dataclass

from ..shared.grid import Coordinate, tiles_with_agent


@dataclass(frozen=True, slots=True)
class TomatoGardenMap:
    tiles: tuple[str, ...]
    start: Coordinate
    bucket: Coordinate

    def printMap(self) -> None:
        """Print the initial garden with the agent on its starting tile."""
        print('\n'.join(tiles_with_agent(self.tiles, self.start)))
