"""Battle-Zones: MAgent2 *battle* with HP-regeneration zones.

Differences with ``magent2.environments.battle_v4``
----------------------------------------------------
* **Zones.**  Red squares: no HP regeneration.  Green squares: 2x HP
  regeneration (0.2 HP/step instead of 0.1).  ``easy`` uses one fixed layout,
  ``hard`` draws a new random layout every episode (see :mod:`battle_zones.zones`).
* **Observation** ``(13, 13, 7)``: the 5 stock channels
  ``[obstacle, my_presence, my_hp, other_presence, other_hp]`` + 2 zone channels
  ``[red_zone, green_zone]`` (masked by the same circular view range).
  Array layout is ``[row = y, col = x, channel]``.
* **Mirrored blue team** (``mirror_blue=True``, default).  The map, armies and
  zones are left/right symmetric.  Blue observations are flipped horizontally and
  blue actions are flipped back, so *every* agent sees the world as if its army
  started on the left.  One policy can therefore play either side.
* **Global state** ``(45, 45, 7)`` for centralised critics: ``[obstacle,
  red_presence, red_hp, blue_presence, blue_hp, red_zone, green_zone]`` with
  layout ``[y, x, c]``.  ``state(team="blue")`` returns the blue-centric,
  mirrored version (own team first).
* ``env.get_stats()`` returns alive counts, kills, deaths and the winner.

Everything else (actions, rewards, HP, damage, PettingZoo Parallel API) is the
stock MAgent2 battle.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from gymnasium.spaces import Box
from gymnasium.utils import EzPickle
from pettingzoo.utils.conversions import parallel_to_aec_wrapper

from .engine import load_engine, set_recover_map
from .zones import HardZoneDistribution, Zone, easy_layout, rasterize

load_engine()

import magent2  # noqa: E402  (must come after load_engine)
from magent2.environments.battle.battle import KILL_REWARD, get_config  # noqa: E402
from magent2.environments.magent_env import magent_parallel_env  # noqa: E402

DEFAULT_MAP_SIZE = 45
DEFAULT_MAX_CYCLES = 500
DEFAULT_REWARD_ARGS = dict(
    step_reward=-0.005,
    dead_penalty=-0.1,
    attack_penalty=-0.1,
    attack_opponent_reward=0.2,
)
VIEW_RADIUS = 6
N_ACTIONS = 21

# Action layout (stock MAgent2): 0..12 moves over the radius-2 disc in raster
# order of (dy, dx) -- action 6 is "stay"; 13..20 attacks on the 8 neighbours.
MOVE_OFFSETS = [(0, -2), (-1, -1), (0, -1), (1, -1), (-2, 0), (-1, 0), (0, 0), (1, 0),
                (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)]  # (dx, dy)
ATTACK_OFFSETS = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
_ALL = MOVE_OFFSETS + ATTACK_OFFSETS
MIRROR_ACTION = np.array(
    [
        (MOVE_OFFSETS if i < 13 else ATTACK_OFFSETS).index((-dx, dy)) + (0 if i < 13 else 13)
        for i, (dx, dy) in enumerate(_ALL)
    ],
    dtype=np.int32,
)


def _view_mask(radius: int = VIEW_RADIUS) -> np.ndarray:
    d = np.arange(-radius, radius + 1)
    return ((d[:, None] ** 2 + d[None, :] ** 2) <= radius * radius + 1e-8).astype(np.float32)


class BattleZonesParallelEnv(magent_parallel_env, EzPickle):
    metadata = {
        "render_modes": ["rgb_array"],
        "name": "battle_zones_v1",
        "render_fps": 5,
    }

    def __init__(
        self,
        setting: str = "easy",
        map_size: int = DEFAULT_MAP_SIZE,
        max_cycles: int = DEFAULT_MAX_CYCLES,
        mirror_blue: bool = True,
        zone_distribution: Optional[HardZoneDistribution] = None,
        zones: Optional[Sequence[Zone]] = None,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
        **reward_args,
    ):
        assert setting in ("easy", "hard"), "setting must be 'easy' or 'hard'"
        assert map_size >= 20, "map_size must be >= 20"
        EzPickle.__init__(self, setting, map_size, max_cycles, mirror_blue,
                          zone_distribution, zones, seed, render_mode, **reward_args)
        self.setting = setting
        self.mirror_blue = mirror_blue
        self.zone_distribution = zone_distribution or HardZoneDistribution()
        self._fixed_zones = list(zones) if zones is not None else None
        self._rng = np.random.default_rng(seed)
        self.reward_args = dict(DEFAULT_REWARD_ARGS, **reward_args)
        self.map_size = map_size
        self._mask = _view_mask()
        self._layout(None)

        gw = magent2.GridWorld(
            get_config(map_size, False, seed, **self.reward_args), map_size=map_size
        )
        reward_vals = np.array([KILL_REWARD] + list(self.reward_args.values()))
        reward_range = [np.minimum(reward_vals, 0).sum(), np.maximum(reward_vals, 0).sum()]
        super().__init__(gw, gw.get_handles(), ["red", "blue"], map_size, max_cycles,
                         reward_range, False, False, render_mode)
        self.state_space = Box(0.0, 2.0, (map_size, map_size, 7), np.float32)
        self._walls = np.zeros((map_size, map_size), np.float32)
        wx, wy = zip(*self.env._get_walls_info())
        self._walls[list(wy), list(wx)] = 1.0
        self.initial_team_sizes = list(self.team_sizes)

    # ------------------------------------------------------------------ layout
    def _layout(self, options):
        opts = options or {}
        if opts.get("zones") is not None:
            zones = list(opts["zones"])
        elif self._fixed_zones is not None:
            zones = self._fixed_zones
        elif self.setting == "easy":
            zones = easy_layout(self.map_size)
        else:
            zones = self.zone_distribution.sample(self._rng, self.map_size)
        self.zones = zones
        self.red_mask, self.green_mask, self.recover_map = rasterize(zones, self.map_size)
        r = VIEW_RADIUS
        self._zone_pad = np.pad(np.stack([self.red_mask, self.green_mask], -1),
                                ((r, r), (r, r), (0, 0)))

    def generate_map(self):
        """Two mirror-symmetric 9x9 armies (for the 45x45 map)."""
        env, W, handles = self.env, self.map_size, self.handles
        set_recover_map(env, self.recover_map)
        n = W * W * 0.04
        side = int(np.sqrt(n)) * 2
        gap = 2
        c = (W - 1) // 2
        ys = range((W - side) // 2, (W - side) // 2 + side, 2)
        left_x = range(c - gap - side, c - gap, 2)
        pos_l = [[x, y, 0] for x in left_x for y in ys if 0 < x < W - 1 and 0 < y < W - 1]
        pos_r = [[W - 1 - x, y, 0] for x, y, _ in pos_l]
        env.add_agents(handles[0], method="custom", pos=pos_l)
        env.add_agents(handles[1], method="custom", pos=pos_r)

    # ------------------------------------------------------------ observation
    def _calc_obs_shapes(self):
        shapes = super()._calc_obs_shapes()
        return [s[:2] + (s[2] + 2,) for s in shapes]

    def _calc_state_shape(self):
        self._minimap_features = 0
        return (self.map_size, self.map_size, 7)

    def _zone_crop(self, pos: np.ndarray) -> np.ndarray:
        k = np.arange(2 * VIEW_RADIUS + 1)
        iy = pos[:, 1][:, None] + k  # padded coords: y - r + r
        ix = pos[:, 0][:, None] + k
        crop = self._zone_pad[iy[:, :, None], ix[:, None, :]]
        return crop * self._mask[None, :, :, None]

    def _compute_observations(self):
        observes = [None] * self.max_num_agents
        for team, handle in enumerate(self.handles):
            ids = self.env.get_agent_id(handle)
            if len(ids) == 0:
                continue
            view, _ = self.env.get_observation(handle)
            zone = self._zone_crop(self.env.get_pos(handle))
            obs = np.concatenate([view, zone], axis=-1).astype(np.float32)
            if team == 1 and self.mirror_blue:
                obs = obs[:, :, ::-1, :]
            for i, o in zip(ids, obs):
                observes[i] = o
        live = set(self.agents)
        return {
            a: (o if o is not None else self._zero_obs[a])
            for a, o in zip(self.possible_agents, observes)
            if a in live
        }

    def state(self, team: str = "red") -> np.ndarray:
        W = self.map_size
        s = np.zeros((W, W, 7), np.float32)
        s[..., 0] = self._walls
        for t, handle in enumerate(self.handles):
            if self.env.get_num(handle) == 0:
                continue
            alive = self.env.get_alive(handle)
            pos = self.env.get_pos(handle)[alive]
            view, _ = self.env.get_observation(handle)
            hp = view[alive, VIEW_RADIUS, VIEW_RADIUS, 2]
            s[pos[:, 1], pos[:, 0], 1 + 2 * t] = 1.0
            s[pos[:, 1], pos[:, 0], 2 + 2 * t] = hp
        s[..., 5] = self.red_mask
        s[..., 6] = self.green_mask
        if team == "blue":
            s = s[:, ::-1, [0, 3, 4, 1, 2, 5, 6]]
        return np.ascontiguousarray(s)

    # ------------------------------------------------------------------ API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._layout(options)
        super().reset(seed=seed)
        # stock magent2 reads team_sizes *before* generate_map(), which leaves them at
        # 0 and makes the first step() after reset send empty action buffers.
        self.team_sizes = [self.env.get_num(h) for h in self.handles]
        self.initial_team_sizes = list(self.team_sizes)
        return self._compute_observations(), {a: {} for a in self.agents}

    def step(self, actions: Dict[str, int]):
        if self.mirror_blue:
            actions = {
                a: (int(MIRROR_ACTION[int(u)]) if a.startswith("blue") else int(u))
                for a, u in actions.items()
            }
        return super().step(actions)

    def alive_counts(self):
        return [int(np.sum(self.env.get_alive(h))) if self.env.get_num(h) else 0
                for h in self.handles]

    def get_stats(self) -> dict:
        """Alive counts, kills/deaths (from red's point of view) and winner."""
        red, blue = self.alive_counts()
        n_red, n_blue = self.initial_team_sizes
        winner = "red" if red > blue else ("blue" if blue > red else "draw")
        return dict(
            red_alive=red, blue_alive=blue,
            red_kills=n_blue - blue, red_deaths=n_red - red,
            blue_kills=n_red - red, blue_deaths=n_blue - blue,
            n_red=n_red, n_blue=n_blue, frames=self.frames, winner=winner,
        )

    # --------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from .render import render_state

        return render_state(self.state())


def parallel_env(setting: str = "easy", **kwargs) -> BattleZonesParallelEnv:
    """PettingZoo ParallelEnv for Battle-Zones (``setting`` = 'easy' | 'hard')."""
    return BattleZonesParallelEnv(setting=setting, **kwargs)


def easy_env(**kwargs) -> BattleZonesParallelEnv:
    return parallel_env("easy", **kwargs)


def hard_env(**kwargs) -> BattleZonesParallelEnv:
    return parallel_env("hard", **kwargs)


def raw_env(setting: str = "easy", **kwargs):
    """AEC version (PettingZoo)."""
    return parallel_to_aec_wrapper(parallel_env(setting, **kwargs))
