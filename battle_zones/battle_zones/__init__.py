"""Battle-Zones: MAgent2 battle with red (no regen) and green (2x regen) zones.

>>> import battle_zones
>>> env = battle_zones.parallel_env("easy")   # or "hard"
>>> obs, info = env.reset(seed=0)
"""

from .engine import load_engine
from .env import (
    MIRROR_ACTION,
    N_ACTIONS,
    BattleZonesParallelEnv,
    easy_env,
    hard_env,
    parallel_env,
    raw_env,
)
from .render import render_state, save_gif
from .zones import HardZoneDistribution, Zone, easy_layout, rasterize

__version__ = "1.0.0"
__all__ = [
    "BattleZonesParallelEnv", "HardZoneDistribution", "MIRROR_ACTION", "N_ACTIONS",
    "Zone", "easy_env", "easy_layout", "hard_env", "load_engine", "parallel_env",
    "rasterize", "raw_env", "render_state", "save_gif",
]
