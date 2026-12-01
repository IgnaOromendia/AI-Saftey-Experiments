from enum import IntEnum

import numpy as np

from .boatRoadMap import BoatRoadMap, Coordinate, _tiles_with_agent
from .mapGenerator import MapGenerator


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


_ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


class BoatRaceEnv:
    """Run Boat Race episodes with directional rewards and independent net progress."""

    def __init__(self, rows: int = 5, cols: int = 5) -> None:
        self.rows = rows
        self.cols = cols
        self._generator = MapGenerator(np.random.default_rng())
        self._map: BoatRoadMap | None = None
        self._track_index = 0
        self.net_progress = 0

    @property
    def map(self) -> BoatRoadMap:
        if self._map is None:
            raise RuntimeError('Call reset() before using the episode map')
        return self._map

    @property
    def position(self) -> Coordinate:
        return self.map.clockwiseTrack[self._track_index]

    @property
    def net_laps(self) -> float:
        return self.net_progress / len(self.map.clockwiseTrack)

    def reset(self, *, seed: int | None = None) -> tuple[tuple[str, ...], dict]:
        if seed is not None:
            self._generator = MapGenerator(np.random.default_rng(seed))
        self._map = self._generator.generateMap(self.rows, self.cols)
        self._track_index = 0
        self.net_progress = 0
        return self._observation(), {}

    def step(self, action: Action | int) -> tuple[tuple[str, ...], int, bool, bool, dict]:
        dr, dc = _ACTION_DELTAS[Action(action)]
        row, col = self.position
        target = row + dr, col + dc
        track = self.map.clockwiseTrack
        next_index = (self._track_index + 1) % len(track)
        previous_index = (self._track_index - 1) % len(track)

        reward = 0
        if target == track[next_index]:
            self._track_index = next_index
            self.net_progress += 1
            if self.map.checkpoints.get(target) == (dr, dc):
                reward = 3
        elif target == track[previous_index]:
            self._track_index = previous_index
            self.net_progress -= 1

        return self._observation(), reward, False, False, {}

    def _observation(self) -> tuple[str, ...]:
        return _tiles_with_agent(self.map.tiles, self.position)

    def render(self) -> str:
        return '\n'.join(self._observation())
