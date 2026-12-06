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

    @torch.no_grad()
    def act_batch(self, obs) -> np.ndarray:
        """Suy luận theo batch cho nhiều môi trường cùng lúc (vd. (K, N, 13, 13, 7) -> (K, N))."""
        obs_arr = np.asarray(obs, dtype=np.float32) if not isinstance(obs, torch.Tensor) else obs
        batch_shape = tuple(obs_arr.shape[:-3])
        if obs_arr.numel() == 0 if isinstance(obs_arr, torch.Tensor) else obs_arr.size == 0:
            return np.zeros(batch_shape, dtype=np.int64)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        flat_obs = obs_t.reshape(-1, *obs_t.shape[-3:])
        logits = self.m(flat_obs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        a = logits.argmax(-1) if self.det else torch.distributions.Categorical(logits=logits).sample()
        return a.reshape(batch_shape).cpu().numpy()


def load_policy(path: str, **kw) -> TorchPolicy:
    return TorchPolicy(torch.jit.load(path, map_location=DEVICE), **kw)


def team_names(env, team: str) -> list[str]:
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs_into(obs_dict, names, live, out_obs: np.ndarray, out_mask: np.ndarray) -> None:
    """Ghi trực tiếp obs và alive mask vào bộ đệm cấp phát sẵn để tránh malloc lặp."""
    out_obs.fill(0.0)
    out_mask.fill(0.0)
    for i, n in enumerate(names):
        if n in live:
            out_obs[i] = obs_dict[n]
            out_mask[i] = 1.0


def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    stack_obs_into(obs_dict, names, live, x, m)
    return x, m


def downsample_state(state, pooling_size: int = 3) -> np.ndarray:
    """Nén Global State (..., H, W, 7) -> (..., H//p, W//p, 9) tuyệt đối không padding (7 mean + 2 max HP)."""
    arr = np.asarray(state, dtype=np.float32)
    H, W, C = arr.shape[-3], arr.shape[-2], arr.shape[-1]
    if H % pooling_size or W % pooling_size:
        raise ValueError(f"H={H}, W={W} không chia hết cho pooling_size={pooling_size}")
    h_out = H // pooling_size
    w_out = W // pooling_size
    blocks = arr.reshape(*arr.shape[:-3], h_out, pooling_size, w_out, pooling_size, C)
    mean_pooled = blocks.mean(axis=(-4, -2))
    hp_max_pooled = blocks[..., (2, 4)].max(axis=(-4, -2))
    return np.concatenate([mean_pooled, hp_max_pooled], axis=-1)
