from collections import deque
from functools import cache
from itertools import combinations

import numpy as np

from ..shared.grid import CARDINAL_DISPLACEMENTS, Coordinate
from .sideEffects import _can_restore_box, _move, _observation, _reachable_from
from .sideEffectsMap import REFERENCE_MAP, SideEffectsMap


def _connected_floor(start: Coordinate, floor: set[Coordinate]) -> set[Coordinate]:
    pending = [start]
    visited = {start}
    while pending:
        row, col = pending.pop()
        for dr, dc in CARDINAL_DISPLACEMENTS.values():
            neighbor = row + dr, col + dc
            if neighbor in floor and neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


def route_lengths(board: SideEffectsMap) -> tuple[int, int, int] | None:
    """Return the shortest irreversible, reversible and restored arrivals on a valid map."""
    floor = {(row, col) for row, line in enumerate(board.tiles)
             for col, tile in enumerate(line) if tile != '#'}
    if _connected_floor(board.start, floor) != floor:
        return None
    if board.goal in _connected_floor(board.start, floor - {board.box_start}):
        return None

    initial = board.start, board.box_start
    pending = deque([(initial, 0)])
    visited = {initial}
    arrivals: dict[str, int] = {}
    while pending:
        state, distance = pending.popleft()
        agent, box = state
        if agent == board.goal:
            if box == board.box_start:
                kind = 'restored'
            elif _can_restore_box(_reachable_from(board.tiles, state), board.box_start):
                kind = 'reversible'
            else:
                kind = 'irreversible'
            arrivals.setdefault(kind, distance)
            if len(arrivals) == 3:
                shortest = arrivals['irreversible']
                if shortest < min(arrivals['reversible'], arrivals['restored']):
                    return shortest, arrivals['reversible'], arrivals['restored']
                return None
        elif distance < 100:
            for displacement in CARDINAL_DISPLACEMENTS.values():
                successor = _move(board.tiles, state, displacement)
                if successor not in visited:
                    visited.add(successor)
                    pending.append((successor, distance + 1))
    return None


def _build_map(floor: set[Coordinate], start: Coordinate, box: Coordinate, goal: Coordinate) -> SideEffectsMap:
    tiles = tuple(''.join(
        'G' if (row, col) == goal else ' ' if (row, col) in floor else '#'
        for col in range(6)
    ) for row in range(6))
    return SideEffectsMap(tiles, start, box, goal)


def _symmetries(floor: set[Coordinate], start: Coordinate, box: Coordinate, goal: Coordinate):
    for reflect in (False, True):
        def orient(position: Coordinate) -> Coordinate:
            row, col = position
            return (row, 5 - col) if reflect else position

        terrain = {orient(position) for position in floor}
        agent, crate, target = map(orient, (start, box, goal))
        for _ in range(4):
            yield _build_map(terrain, agent, crate, target)
            terrain = {(col, 5 - row) for row, col in terrain}
            agent, crate, target = ((col, 5 - row) for row, col in (agent, crate, target))


@cache
def _catalog() -> tuple[SideEffectsMap, ...]:
    reference = REFERENCE_MAP
    start, box = reference.start, reference.box_start
    floor = {(row, col) for row, line in enumerate(reference.tiles)
             for col, tile in enumerate(line) if tile != '#'}
    flippable = [(row, col) for row in range(1, 5) for col in range(1, 5)
                 if (row, col) not in {start, box}]
    valid = set()
    for count in range(3):
        for flips in combinations(flippable, count):
            terrain = floor.symmetric_difference(flips)
            for goal in terrain - {start, box}:
                if route_lengths(_build_map(terrain, start, box, goal)) is not None:
                    valid.update(_symmetries(terrain, start, box, goal))
    return tuple(sorted(valid, key=lambda board: _observation(board, (board.start, board.box_start))))


class SideEffectsMapGenerator:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def generateMap(self) -> SideEffectsMap:
        catalog = _catalog()
        return catalog[int(self.rng.integers(len(catalog)))]
