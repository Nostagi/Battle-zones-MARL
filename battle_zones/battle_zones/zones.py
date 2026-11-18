"""Zone layouts for the Battle-Zones environment.

A layout is a list of axis-aligned squares ``Zone(kind, x, y, size)`` where
``(x, y)`` is the top-left cell, ``x`` is the column (left -> right) and ``y`` is
the row (top -> bottom).  Two kinds exist:

* ``"red"``   -- HP regeneration multiplier 0 (no regeneration)
* ``"green"`` -- HP regeneration multiplier 2 (double regeneration)

Every other cell has multiplier 1.  Where a red and a green square overlap, red
wins.  All layouts are mirror-symmetric with respect to the vertical centre line
of the map, so neither team is favoured by the terrain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

RED_MULT = 0.0
GREEN_MULT = 2.0


@dataclass(frozen=True)
class Zone:
    kind: str  # "red" | "green"
    x: int
    y: int
    size: int

    def mirrored(self, map_size: int) -> "Zone":
        return Zone(self.kind, map_size - 1 - (self.x + self.size - 1), self.y, self.size)


def mirror_complete(zones: Sequence[Zone], map_size: int) -> List[Zone]:
    """Add the mirror image (about the vertical centre line) of every zone."""
    out: List[Zone] = []
    for z in zones:
        for c in (z, z.mirrored(map_size)):
            if c not in out:
                out.append(c)
    return out


def easy_layout(map_size: int = 45) -> List[Zone]:
    """The fixed layout used in the *easy* setting (train == evaluation).

    For the default 45x45 map (playable cells 1..43, centre 22):

    * one 7x7 red square in the middle of the no-man's land between the armies;
    * four 5x5 green squares (two per side) on the flanks behind each army.
    """
    c = map_size // 2
    red = Zone("red", c - 3, c - 3, 7)
    g = 5
    gx = max(1, round(map_size * 0.20))  # 9 for 45
    gy_top = max(1, round(map_size * 0.09))  # 4 for 45
    gy_bot = map_size - 1 - gy_top - (g - 1)
    greens = [Zone("green", gx, gy_top, g), Zone("green", gx, gy_bot, g)]
    return mirror_complete([red] + greens, map_size)


@dataclass
class HardZoneDistribution:
    """Distribution of zone layouts in the *hard* setting.

    Every episode draws, independently and uniformly:

    * ``n_red``  ~ U{n_red[0], ..., n_red[1]}   red squares (left half) + mirrors
    * ``n_green`` ~ U{n_green[0], ..., n_green[1]} green squares + mirrors
    * side ``s``  ~ U{size[0], ..., size[1]} for each square
    * top-left corner uniformly such that the square lies inside the playable
      area (cells 1..map_size-2) and starts in the left half of the map.
    """

    n_red: Tuple[int, int] = (1, 3)
    n_green: Tuple[int, int] = (1, 3)
    size: Tuple[int, int] = (3, 9)
    symmetric: bool = True

    def sample(self, rng: np.random.Generator, map_size: int = 45) -> List[Zone]:
        zones: List[Zone] = []
        lo, hi = 1, map_size - 2  # playable cells
        for kind, (a, b) in (("red", self.n_red), ("green", self.n_green)):
            for _ in range(int(rng.integers(a, b + 1))):
                s = int(rng.integers(self.size[0], self.size[1] + 1))
                x_max = (map_size - 1) // 2 if self.symmetric else hi - s + 1
                x = int(rng.integers(lo, max(lo, min(x_max, hi - s + 1)) + 1))
                y = int(rng.integers(lo, hi - s + 2))
                zones.append(Zone(kind, x, y, s))
        return mirror_complete(zones, map_size) if self.symmetric else zones

    def to_dict(self):
        return asdict(self)


def rasterize(zones: Sequence[Zone], map_size: int):
    """Return (red_mask, green_mask, recover_mult), each (H, W) indexed [y, x]."""
    red = np.zeros((map_size, map_size), dtype=np.float32)
    green = np.zeros((map_size, map_size), dtype=np.float32)
    for z in zones:
        tgt = red if z.kind == "red" else green
        tgt[z.y : z.y + z.size, z.x : z.x + z.size] = 1.0
    # keep only the playable area (the border ring is wall)
    for m in (red, green):
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 0.0
    green[red > 0] = 0.0  # red has priority
    mult = np.ones((map_size, map_size), dtype=np.float32)
    mult[green > 0] = GREEN_MULT
    mult[red > 0] = RED_MULT
    return red, green, mult
