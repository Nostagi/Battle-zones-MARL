"""Giao diện thống nhất (`BaseBuffer`) cho các bộ đệm trải nghiệm (Rollout, Replay, Mixed)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from src.common.utils import DEVICE


class BaseBuffer(ABC):
    """Giao diện thống nhất (Unified Interface) cho `RolloutBuffer`, `ReplayBuffer` và `MixedBuffer`."""

    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 9, 7),
        device: str | torch.device | None = None,
    ):
        self.E = int(num_envs)
        self.N = int(num_agents)
        self.obs_shape = tuple(obs_shape)
        self._state_shape = tuple(state_shape)
        self.device = torch.device(device) if device is not None else DEVICE

    @property
    def state_shape(self) -> tuple[int, ...]:
        return self._state_shape

    def _to_buf(self, arr, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            if arr.device == self.device and arr.dtype == dtype:
                return arr
            return arr.to(device=self.device, dtype=dtype, non_blocking=(self.device.type == "cuda"))
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    @abstractmethod
    def __len__(self) -> int:
        """Số lượng transition (cấp env-step) hiện có trong buffer."""

    @abstractmethod
    def reset(self) -> None:
        """Chuẩn bị buffer cho chu kỳ thu thập rollout mới."""

    @abstractmethod
    def clear(self) -> None:
        """Xóa sạch toàn bộ dữ liệu trong buffer."""

    @abstractmethod
    def add(
        self,
        obs,
        state,
        actions,
        log_probs,
        rewards,
        values,
        dones,
        masks,
        next_obs=None,
        next_state=None,
        next_masks=None,
    ) -> None:
        """Thêm 1 bước song song trên E môi trường vào buffer."""

    @abstractmethod
    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Sinh các minibatch transition `(obs, state, act, rew, mask, done, next_obs, next_state, next_mask)`."""
