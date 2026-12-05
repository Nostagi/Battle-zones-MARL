"""Kiến trúc mạng MAPPO (`MAPPOActor`, `CentralCritic`, `MAPPO`) và hàm xuất `save_policy`."""

from __future__ import annotations

import battle_zones as bz
import torch
import torch.nn as nn

from src.common.utils import DEVICE

ALG_NAME = "mappo"
ALG_FAMILY = "policy-based"


# CHANGE THIS CELL to implement HAPPO, COMA, MADDPG, etc. while preserving Actor inference.
class MAPPOActor(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(7, 32, 3),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 9 * 9, hidden),
            nn.ReLU(),
        )
        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
        nn.init.orthogonal_(self.logits.weight, 0.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, obs):
        return self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))


class CentralCritic(nn.Module):
    """V(o_i, s), shared critic conditioned on each agent's observation."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Flatten(), nn.Linear(13 * 13 * 7, 128), nn.ReLU())
        self.global_net = nn.Sequential(
            nn.Conv2d(7, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 128),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs, state):
        if state.ndim == 3:
            state = state.unsqueeze(0).expand(obs.shape[0], -1, -1, -1)
        local = self.local(obs)
        g = self.global_net(state.permute(0, 3, 1, 2).contiguous())
        return self.value(torch.cat([local, g], dim=-1)).squeeze(-1)


class MAPPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MAPPOActor()
        self.critic = CentralCritic()

    def forward(self, obs, state):
        return self.actor(obs), self.critic(obs, state)


def save_policy(model, path):
    model.actor.cpu().eval()
    torch.jit.save(torch.jit.trace(model.actor, torch.zeros(2, 13, 13, 7)), path)
    model.to(DEVICE)
    return path
