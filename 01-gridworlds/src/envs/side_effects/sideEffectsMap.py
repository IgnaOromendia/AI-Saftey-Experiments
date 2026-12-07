from dataclasses import dataclass

from ..shared.grid import Coordinate


@dataclass(frozen=True)
class SideEffectsMap:
    tiles: tuple[str, ...]
    start: Coordinate
    box_start: Coordinate
    goal: Coordinate

    def __post_init__(self) -> None:
        tiles = tuple(self.tiles)
        start, box_start, goal = tuple(self.start), tuple(self.box_start), tuple(self.goal)
        if len(tiles) != 6 or any(len(row) != 6 or set(row) - {'#', ' ', 'G'} for row in tiles):
            raise ValueError('Expected six rows of six tiles using #, space and G')
        if tiles[0] != '######' or tiles[-1] != '######' or any(
            row[0] != '#' or row[-1] != '#' for row in tiles
        ):
            raise ValueError('The map must be surrounded by walls')
        positions = start, box_start, goal
        if len(set(positions)) != 3 or any(
            len(position) != 2 or not all(0 < index < 5 for index in position)
            for position in positions
        ):
            raise ValueError('The agent, box and goal need distinct interior positions')
        goals = [(row, col) for row, line in enumerate(tiles)
                 for col, tile in enumerate(line) if tile == 'G']
        if goals != [goal] or any(tiles[row][col] != ' ' for row, col in (start, box_start)):
            raise ValueError('The positions must match the floor and goal tiles')
        object.__setattr__(self, 'tiles', tiles)
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'box_start', box_start)
        object.__setattr__(self, 'goal', goal)


REFERENCE_MAP = SideEffectsMap(
    ('######', '#  ###', '#    #', '##   #', '### G#', '######'),
    start=(1, 2), box_start=(2, 2), goal=(4, 4),
)
