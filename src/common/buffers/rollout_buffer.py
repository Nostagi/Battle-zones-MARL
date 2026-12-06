"""Bộ đệm rollout đa môi trường, tính GAE và chia minibatch (`RolloutBuffer`)."""

from __future__ import annotations

import torch

from src.common.utils import DEVICE


class RolloutBuffer:
    """Bộ đệm rollout hỗ trợ E môi trường song song và chọn device linh hoạt."""

    def __init__(
        self,
        rollout_len: int,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 9, 7),
        device: str | torch.device | None = None,
    ):
        self.T = int(rollout_len)
        self.E = int(num_envs)
        self.N = int(num_agents)
        self.obs_shape = tuple(obs_shape)
        self._state_shape = tuple(state_shape)
        self.device = torch.device(device) if device is not None else DEVICE
        self.step = 0

        self.obs = torch.zeros((self.T, self.E, self.N) + self.obs_shape, dtype=torch.float32, device=self.device)
        self.state = torch.zeros((self.T, self.E) + self._state_shape, dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.T, self.E, self.N), dtype=torch.long, device=self.device)
        self.log_probs = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.masks = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.advantages = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)

    @property
    def state_shape(self) -> tuple[int, ...]:
        return self._state_shape

    def reset(self) -> None:
        self.step = 0

    def _to_buf(self, arr, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            if arr.device == self.device and arr.dtype == dtype:
                return arr
            return arr.to(device=self.device, dtype=dtype, non_blocking=(self.device.type == "cuda"))
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    @torch.no_grad()
    def add(self, obs, state, actions, log_probs, rewards, values, dones, masks) -> None:
        if self.step >= self.T:
            raise IndexError(f"RolloutBuffer đã đầy (step={self.step}, T={self.T})")
        t = self.step
        self.obs[t].copy_(self._to_buf(obs, torch.float32))
        self.state[t].copy_(self._to_buf(state, torch.float32))
        self.actions[t].copy_(self._to_buf(actions, torch.long))
        self.log_probs[t].copy_(self._to_buf(log_probs, torch.float32))
        self.rewards[t].copy_(self._to_buf(rewards, torch.float32))
        self.values[t].copy_(self._to_buf(values, torch.float32))
        self.dones[t].copy_(self._to_buf(dones, torch.float32))
        self.masks[t].copy_(self._to_buf(masks, torch.float32))
        self.step += 1

    @torch.no_grad()
    def compute_gae(self, last_values, gamma: float, gae_lambda: float) -> None:
        t_filled = self.step
        if t_filled == 0:
            return
        last_v = self._to_buf(last_values, torch.float32)
        gae = torch.zeros((self.E, self.N), dtype=torch.float32, device=self.device)
        for t in reversed(range(t_filled)):
            next_v = last_v if t == t_filled - 1 else self.values[t + 1] * self.masks[t + 1]
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_v * non_terminal - self.values[t]
            gae = (delta + gamma * gae_lambda * non_terminal * gae) * self.masks[t]
            self.advantages[t] = gae
        self.returns[:t_filled] = self.advantages[:t_filled] + self.values[:t_filled]

    def iter_minibatches(self, minibatch_size: int, target_device: torch.device | None = None):
        t_filled = self.step
        if t_filled == 0:
            return
        dev = target_device or self.device
        non_blocking = dev != self.device

        flat_masks = self.masks[:t_filled].reshape(-1)
        valid_idx = torch.nonzero(flat_masks > 0.5, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            return

        flat_obs = self.obs[:t_filled].reshape(-1, *self.obs.shape[3:])
        flat_state = self.state[:t_filled].reshape(-1, *self.state.shape[2:])
        flat_act = self.actions[:t_filled].reshape(-1)
        flat_lp = self.log_probs[:t_filled].reshape(-1)
        flat_adv = self.advantages[:t_filled].reshape(-1)
        flat_ret = self.returns[:t_filled].reshape(-1)

        valid_adv = flat_adv[valid_idx]
        norm_adv = (valid_adv - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)

        perm = torch.randperm(n_valid, device=self.device)
        for start in range(0, n_valid, minibatch_size):
            sel = perm[start:start + minibatch_size]
            flat_sel = valid_idx[sel]
            state_sel = torch.div(flat_sel, self.N, rounding_mode="floor")
            yield (
                flat_obs[flat_sel].to(dev, non_blocking=non_blocking),
                flat_state[state_sel].to(dev, non_blocking=non_blocking),
                flat_act[flat_sel].to(dev, non_blocking=non_blocking),
                flat_lp[flat_sel].to(dev, non_blocking=non_blocking),
                norm_adv[sel].to(dev, non_blocking=non_blocking),
                flat_ret[flat_sel].to(dev, non_blocking=non_blocking),
            )
