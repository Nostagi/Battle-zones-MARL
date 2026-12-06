"""Kho đối thủ Prioritized Fictitious Self-Play (`PFSPPool`)."""

from __future__ import annotations

import copy

import numpy as np
import torch.nn as nn

from src.common.utils import DEVICE, Policy, RandomPolicy, TorchPolicy


class PFSPPool:
    """Kho đối thủ Tự đấu Có Ưu tiên (Prioritized Fictitious Self-Play - PFSP).
    TUYỆT ĐỐI KHÔNG chứa Staff Base Policy; chỉ gồm RandomPolicy và các bản sao lịch sử của Actor.
    """

    def __init__(self, seed: int, max_snapshots: int = 8):
        self.rng = np.random.default_rng(seed + 900)
        self.random_opp = RandomPolicy(seed=seed + 901)
        self.max_snapshots = max_snapshots
        self.snapshots: dict[int, Policy] = {}
        self.win_ema: dict[int, float] = {}
        self._next_id = 0

    @property
    def count(self) -> int:
        return len(self.snapshots)

    @property
    def broken(self) -> bool:
        if not self.win_ema:
            return False
        return min(self.win_ema.values()) >= 0.9

    def add_snapshot(self, actor_module: nn.Module) -> None:
        if self.count >= self.max_snapshots and self.snapshots:
            rm_id = max(self.snapshots.keys(), key=lambda k: self.win_ema.get(k, 0.5))
            self.snapshots.pop(rm_id, None)
            self.win_ema.pop(rm_id, None)

        snap_id = self._next_id
        self._next_id += 1
        snap_actor = copy.deepcopy(actor_module).to(DEVICE).eval()
        for p in snap_actor.parameters():
            p.requires_grad_(False)

        self.snapshots[snap_id] = TorchPolicy(snap_actor, device=DEVICE, deterministic=False)
        self.win_ema[snap_id] = 0.5

    def sample_opponent(self, warmup_only: bool = False, random_prob: float = 0.1) -> tuple[int | None, Policy]:
        if warmup_only or self.count == 0 or float(self.rng.random()) < random_prob:
            return None, self.random_opp

        names = list(self.snapshots.keys())
        win_rates = np.array([self.win_ema.get(n, 0.5) for n in names], dtype=np.float64)
        weights = 1.0 / (win_rates + 1e-2)
        probs = weights / weights.sum()
        idx = int(self.rng.choice(len(names), p=probs))
        opp_id = names[idx]
        return opp_id, self.snapshots[opp_id]

    def update_outcome(self, opp_snap: int | None, winning: float) -> None:
        if opp_snap is None or opp_snap not in self.win_ema:
            return
        alpha = 0.15
        self.win_ema[opp_snap] = alpha * float(winning) + (1.0 - alpha) * self.win_ema[opp_snap]

    def summary_dict(self) -> dict:
        return {
            "num_snapshots": self.count,
            "win_ema": {k: round(v, 3) for k, v in self.win_ema.items()},
        }
