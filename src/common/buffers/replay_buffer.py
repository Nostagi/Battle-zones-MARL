"""Bộ đệm phát lại FIFO off-policy (`ReplayBuffer`) tuân thủ `BaseBuffer`."""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer


class ReplayBuffer(BaseBuffer):
    """Bộ đệm off-policy lưu trữ theo hàng đợi vòng FIFO, chỉ giữ `capacity` bước gần nhất."""

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 9, 7),
        device: str | torch.device | None = None,
        storage_dtype: str | torch.dtype = torch.float16,
        steps_per_epoch: int | None = None,
    ):
        super().__init__(
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=device,
        )
        self.capacity = int(capacity)
        if isinstance(storage_dtype, str):
            self.storage_dtype = getattr(torch, storage_dtype)
        else:
            self.storage_dtype = storage_dtype
        self.steps_per_epoch = None if steps_per_epoch is None else int(steps_per_epoch)

        self.size = 0
        self.ptr = 0

        self.obs = torch.zeros((self.capacity, self.N) + self.obs_shape, dtype=self.storage_dtype, device=self.device)
        self.next_obs = torch.zeros((self.capacity, self.N) + self.obs_shape, dtype=self.storage_dtype, device=self.device)
        self.state = torch.zeros((self.capacity,) + self._state_shape, dtype=self.storage_dtype, device=self.device)
        self.next_state = torch.zeros((self.capacity,) + self._state_shape, dtype=self.storage_dtype, device=self.device)
        self.actions = torch.zeros((self.capacity, self.N), dtype=torch.uint8, device=self.device)
        self.rewards = torch.zeros((self.capacity, self.N), dtype=torch.float32, device=self.device)
        self.masks = torch.zeros((self.capacity, self.N), dtype=torch.bool, device=self.device)
        self.next_masks = torch.zeros((self.capacity, self.N), dtype=torch.bool, device=self.device)
        self.dones = torch.zeros((self.capacity, self.N), dtype=torch.bool, device=self.device)

    def __len__(self) -> int:
        return self.size

    def reset(self) -> None:
        """Giữ nguyên lịch sử off-policy giữa các iteration (dùng `clear()` để xóa hẳn)."""

    def clear(self) -> None:
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add_batch(
        self,
        obs,
        state,
        actions,
        rewards,
        masks,
        dones,
        next_obs,
        next_state,
        next_masks,
    ) -> None:
        """Chèn đồng thời một lô `(K, ...)` transition vào hàng đợi FIFO."""
        n = int(obs.shape[0])
        if n == 0:
            return

        obs_t = self._to_buf(obs, self.storage_dtype)
        state_t = self._to_buf(state, self.storage_dtype)
        act_t = self._to_buf(actions, torch.uint8)
        rew_t = self._to_buf(rewards, torch.float32)
        mask_t = self._to_buf(masks, torch.bool)
        done_t = self._to_buf(dones, torch.bool)
        nobs_t = self._to_buf(next_obs, self.storage_dtype)
        nstate_t = self._to_buf(next_state, self.storage_dtype)
        nmask_t = self._to_buf(next_masks, torch.bool)

        if n >= self.capacity:
            tail = slice(n - self.capacity, n)
            self.obs.copy_(obs_t[tail])
            self.state.copy_(state_t[tail])
            self.actions.copy_(act_t[tail])
            self.rewards.copy_(rew_t[tail])
            self.masks.copy_(mask_t[tail])
            self.dones.copy_(done_t[tail])
            self.next_obs.copy_(nobs_t[tail])
            self.next_state.copy_(nstate_t[tail])
            self.next_masks.copy_(nmask_t[tail])
            self.size = self.capacity
            self.ptr = 0
            return

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl].copy_(obs_t)
            self.state[sl].copy_(state_t)
            self.actions[sl].copy_(act_t)
            self.rewards[sl].copy_(rew_t)
            self.masks[sl].copy_(mask_t)
            self.dones[sl].copy_(done_t)
            self.next_obs[sl].copy_(nobs_t)
            self.next_state[sl].copy_(nstate_t)
            self.next_masks[sl].copy_(nmask_t)
        else:
            first = self.capacity - self.ptr
            rem = n - first
            sl1 = slice(self.ptr, self.capacity)
            sl2 = slice(0, rem)
            self.obs[sl1].copy_(obs_t[:first])
            self.obs[sl2].copy_(obs_t[first:])
            self.state[sl1].copy_(state_t[:first])
            self.state[sl2].copy_(state_t[first:])
            self.actions[sl1].copy_(act_t[:first])
            self.actions[sl2].copy_(act_t[first:])
            self.rewards[sl1].copy_(rew_t[:first])
            self.rewards[sl2].copy_(rew_t[first:])
            self.masks[sl1].copy_(mask_t[:first])
            self.masks[sl2].copy_(mask_t[first:])
            self.dones[sl1].copy_(done_t[:first])
            self.dones[sl2].copy_(done_t[first:])
            self.next_obs[sl1].copy_(nobs_t[:first])
            self.next_obs[sl2].copy_(nobs_t[first:])
            self.next_state[sl1].copy_(nstate_t[:first])
            self.next_state[sl2].copy_(nstate_t[first:])
            self.next_masks[sl1].copy_(nmask_t[:first])
            self.next_masks[sl2].copy_(nmask_t[first:])

        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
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
        if next_obs is None or next_state is None or next_masks is None:
            raise ValueError("ReplayBuffer.add yêu cầu đầy đủ next_obs, next_state, next_masks.")
        self.add_batch(
            obs=torch.as_tensor(obs),
            state=torch.as_tensor(state),
            actions=torch.as_tensor(actions),
            rewards=torch.as_tensor(rewards),
            masks=torch.as_tensor(masks) > 0.5,
            dones=torch.as_tensor(dones) > 0.5,
            next_obs=torch.as_tensor(next_obs),
            next_state=torch.as_tensor(next_state),
            next_masks=torch.as_tensor(next_masks) > 0.5,
        )

    def _gather_indices(self, idx: torch.Tensor, dev: torch.device):
        non_blocking = dev != self.device
        return (
            self.obs[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.state[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.actions[idx].to(dev, dtype=torch.long, non_blocking=non_blocking),
            self.rewards[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.masks[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.dones[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.next_obs[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.next_state[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
            self.next_masks[idx].to(dev, dtype=torch.float32, non_blocking=non_blocking),
        )

    @torch.no_grad()
    def sample_minibatch(self, batch_size: int, target_device: torch.device | None = None):
        """Lấy ngẫu nhiên 1 minibatch kích thước `batch_size` từ ReplayBuffer."""
        if self.size == 0:
            raise ValueError("ReplayBuffer đang rỗng, không thể sample_minibatch.")
        dev = target_device or self.device
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self._gather_indices(idx, dev)

    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Sinh các minibatch transition từ ReplayBuffer (giới hạn `steps_per_epoch` mẫu mỗi epoch)."""
        if self.size == 0:
            return
        dev = target_device or self.device
        n_draw = self.size if self.steps_per_epoch is None else min(self.size, self.steps_per_epoch)
        perm = torch.randperm(self.size, device=self.device)[:n_draw]
        for start in range(0, n_draw, minibatch_size):
            sel = perm[start : start + minibatch_size]
            yield self._gather_indices(sel, dev)
