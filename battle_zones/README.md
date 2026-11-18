# battle_zones

MAgent2 `battle` with HP-regeneration zones — **red squares** (no regeneration) and
**green squares** (2× regeneration) — in two settings:

* `easy`: one fixed, mirror-symmetric layout (training == evaluation);
* `hard`: a new layout every episode (`HardZoneDistribution`: 1–3 red and 1–3 green
  squares of side 3–9, uniformly placed, mirrored about the vertical centre line).

```bash
pip install magent2==0.3.4
pip install ./battle_zones          # compiles the patched engine with g++ (~10 s)
```

```python
import battle_zones as bz
env = bz.parallel_env("hard")       # PettingZoo ParallelEnv, 81 vs 81
obs, info = env.reset(seed=0)       # obs[agent]: (13, 13, 7)
```

* Observation channels: `obstacle, my_team, my_hp, enemy, enemy_hp, red_zone, green_zone`
  (layout `[y, x, c]`). Global state `env.state()`: `(45, 45, 7)`.
* Blue observations/actions are mirrored (`mirror_blue=True`), so one policy can play both sides.
* `env.get_stats()` → alive counts, kills, deaths, winner.

## Engine patch

`battle_zones/csrc` is the C++ engine of MAgent2 0.3.4 (MIT, see `LICENSE.magent2`) with one
addition, tagged `[battle_zones]`: a `recover_map` config key holding a per-cell
regeneration multiplier used in `GridWorld::step` (`Agent::starve(mult)`). The library is
loaded with hidden symbols / `-Bsymbolic` and swapped into `magent2.gridworld`, so the
stock MAgent2 Python API is unchanged.

The env also fixes a stock `magent2` quirk: `reset()` read the team sizes before adding
agents, so the first `step()` after each reset sent empty action buffers.
