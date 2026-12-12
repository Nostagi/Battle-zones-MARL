"""Giao diện thống nhất (`BaseBuffer`) cho các bộ đệm trải nghiệm (`RolloutBuffer`, `ReplayBuffer`, `MixedBuffer`)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from src.common.utils import DEVICE

ScalarOrMapping = torch.Tensor | np.ndarray | float | int | dict[str, torch.Tensor | np.ndarray | float | int] | None


class BaseBuffer(ABC):
    """Giao diện thống nhất cho các bộ đệm trải nghiệm trong MARL."""

    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 15, 15),
        device: str | torch.device | None = None,
    ):
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        # Bí danh tương thích với ReplayBuffer hiện hành
        self.E = self.num_envs
        self.N = self.num_agents
        self.obs_shape = tuple(obs_shape)
        self._state_shape = tuple(state_shape)  # Mặc định nhận global state đã nén (9, 15, 15)
        self.device = torch.device(device) if device is not None else DEVICE

    @property
    def state_shape(self) -> tuple[int, ...]:
        return self._state_shape

    def _to_buffer(self, data, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            if data.device == self.device and data.dtype == dtype:
                return data
            return data.to(device=self.device, dtype=dtype, non_blocking=(self.device.type == "cuda"))
        return torch.as_tensor(data, dtype=dtype, device=self.device)

    # Bí danh tương thích cho ReplayBuffer
    def _to_buf(self, data, dtype: torch.dtype) -> torch.Tensor:
        return self._to_buffer(data, dtype)

    def _broadcast_to_agents(self, data, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Chuẩn hóa tensor, mảng NumPy hoặc float vô hướng về kích thước `(num_envs, num_agents)`."""
        target_shape = (self.num_envs, self.num_agents)
        if isinstance(data, (int, float)):
            return torch.full(target_shape, float(data), dtype=dtype, device=self.device)
        tensor = self._to_buffer(data, dtype)
        if tensor.ndim == 0:
            return tensor.expand(target_shape)
        if tensor.ndim == 1 and tensor.shape[0] == self.num_envs:
            return tensor.unsqueeze(-1).expand(target_shape)
        if tuple(tensor.shape) == target_shape:
            return tensor
        return tensor.reshape(target_shape)

    def _resolve_scalar_or_mapping(
        self,
        data: ScalarOrMapping,
        team_weight: float = 0.5,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Quy đổi `Optional[dict | float | Tensor]` về 1 tensor thống nhất `(num_envs, num_agents)`."""
        if data is None:
            return torch.zeros((self.num_envs, self.num_agents), dtype=dtype, device=self.device)
        if isinstance(data, dict):
            if "merged" in data and data["merged"] is not None:
                return self._broadcast_to_agents(data["merged"], dtype=dtype)
            has_team = "team" in data and data["team"] is not None
            has_individual = "individual" in data and data["individual"] is not None
            # Trộn trực tiếp value/reward thành 1 tensor duy nhất khi có cả team và individual
            if has_team and has_individual:
                team_tensor = self._broadcast_to_agents(data["team"], dtype=dtype)
                individual_tensor = self._broadcast_to_agents(data["individual"], dtype=dtype)
                alpha = float(team_weight)
                return alpha * team_tensor + (1.0 - alpha) * individual_tensor
            if has_team:
                return self._broadcast_to_agents(data["team"], dtype=dtype)
            if has_individual:
                return self._broadcast_to_agents(data["individual"], dtype=dtype)
            raise KeyError("Dict giá trị/phần thưởng cần chứa ít nhất một khóa 'team' hoặc 'individual'.")
        return self._broadcast_to_agents(data, dtype=dtype)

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
        rewards: ScalarOrMapping,
        values: ScalarOrMapping,
        dones,
        masks,
        next_obs=None,
        next_state=None,
        next_masks=None,
    ) -> None:
        """Thêm 1 bước song song trên `num_envs` môi trường vào buffer."""

    @abstractmethod
    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Sinh các minibatch transition `(obs, state, actions, rewards, masks, dones, next_obs, next_state, next_masks)`."""
