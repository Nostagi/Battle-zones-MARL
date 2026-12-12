"""Tiện ích nền BẤT BIẾN khớp hoàn toàn mục `## 2. Imports and Utilities` (ngoài `## 5` và `## 6`) của `policy-based-baseline.ipynb`.

CẢNH BÁO: Tệp này chỉ chứa đúng các hàm/lớp chuẩn từ notebook baseline và KHÔNG ĐƯỢC phép chỉnh sửa
hay bổ sung hàm mới. Mọi hàm tiện ích tự viết hoặc cần tinh chỉnh phải đặt trong `src/common/custom_utils.py`.
"""

from __future__ import annotations

import random

import battle_zones as bz
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Policy:
    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(Policy):
    def __init__(self, n_actions: int = bz.N_ACTIONS, seed: int | None = None):
        self.n, self.rng = n_actions, np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.integers(0, self.n, size=len(obs))


class TorchPolicy(Policy):
    # wraps any module obs (N,13,13,7) -> logits (N,21)
    def __init__(self, module, device=DEVICE, deterministic: bool = False):
        self.m, self.device, self.det = module.to(device).eval(), device, deterministic

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = self.m(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        a = logits.argmax(-1) if self.det else torch.distributions.Categorical(logits=logits).sample()
        return a.cpu().numpy()


def load_policy(path: str, **kw) -> TorchPolicy:
    return TorchPolicy(torch.jit.load(path, map_location=DEVICE), **kw)


def team_names(env, team: str) -> list[str]:
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):
    # dict -> (N, 13, 13, 7) array + alive mask over a fixed list of agent slots
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]
            m[i] = 1.0
    return x, m
