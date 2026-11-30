# **battle_zones**

**Warning:** This game directory must not be modified under any circumstances. Its integrity is protected by an explicit code of honour.

## **Overview**

`battle_zones` is a MAgent2 `battle` environment featuring health regeneration zones. Red squares disable health regeneration, while green squares provide a 2× health regeneration multiplier. The environment supports two difficulty settings:

`easy` uses a fixed, mirror-symmetric map. The training and evaluation environments share the same layout.

`hard` generates a new map at the beginning of every episode using `HardZoneDistribution`. Each map contains 1–3 red zones and 1–3 green zones. Each zone is a square with a side length of 3–9 cells. Zone positions are sampled uniformly, subject to the constraint that the layout is mirrored across the vertical centre line.

## **Installation**

Install the required MAgent2 version and the `battle_zones` package:

```terminal
pip install magent2==0.3.4
pip install ./battle_zones
```

The second command compiles the patched C++ engine using `g++` following [this setup](./setup.py). Compilation typically takes approximately 10 seconds.

## **Usage**

The environment is compatible with the PettingZoo `ParallelEnv` API. Each episode starts with 81 agents on each team.

```python
import battle_zones as bzenv = bz.parallel_env("hard")obs, info = env.reset(seed=0)
```

Each agent's observation has shape `(13, 13, 7)`. The global state returned by `env.state()` has shape `(45, 45, 7)`.

### **Observation channels**

The observation tensor uses the layout `[y, x, c]`, where `c` indexes the following channels in order:

`obstacle, my_team, my_hp, enemy, enemy_hp, red_zone, green_zone`

### **Team symmetry**

Blue team observations and actions are mirrored using `mirror_blue=True`. This allows a single policy to control both teams while preserving the symmetry of the environment.

### **Episode statistics**

`env.get_stats()` returns the episode statistics, including the number of surviving agents, kills, deaths, and the winning team.

## **Engine patch**

The C++ engine is located in `battle_zones/csrc`. It is based on MAgent2 version 0.3.4, licensed under the MIT License. See `LICENSE.magent2` for the original license.

The engine includes one modification, marked with `[battle_zones]`: a `recover_map` configuration key that stores a health regeneration multiplier for each map cell. During `GridWorld::step`, the multiplier is passed to `Agent::starve(mult)` to determine the agent's health regeneration rate.

The patched engine is compiled with hidden symbols and `-Bsymbolic`, then loaded in place of `magent2.gridworld`. This preserves the existing MAgent2 Python API without requiring changes to the standard interface.

The environment also fixes an existing MAgent2 issue in which `reset()` reads team sizes before agents are added. As a result, the first `step()` following each reset would receive empty action buffers. The patched environment corrects this behavior so that the first step receives the expected actions.
