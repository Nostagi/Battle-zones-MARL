"""Bộ đệm hỗn hợp (`MixedBuffer`): kết hợp toàn bộ `RolloutBuffer` (policy hiện tại) và bù thêm từ `ReplayBuffer`."""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer
from src.common.buffers.replay_buffer import ReplayBuffer
from src.common.buffers.rollout_buffer import RolloutBuffer


class MixedBuffer(BaseBuffer):
    """Lưu đồng thời Rollout (on-policy hiện tại) và Replay (FIFO off-policy các policy cũ).

    - Khi lấy mẫu mỗi batch/epoch: luôn giữ toàn bộ dữ liệu trong `rollout`, sau đó lấy thêm
      từ `replay` cho đủ `batch_size` mỗi iteration.
    - Khi `reset()` được gọi cho vòng thu thập tiếp theo, toàn bộ dữ liệu trong `rollout`
      sẽ được chuyển sang `replay` thay vì bị xóa bỏ hoàn toàn.
    """

    def __init__(
        self,
        rollout_len: int,
        num_envs: int,
        num_agents: int,
        batch_size: int = 512,
        replay_capacity: int = 4096,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 9, 7),
        rollout_device: str | torch.device = "cuda",
        replay_device: str | torch.device = "cuda",
        storage_dtype: str | torch.dtype = torch.float16,
    ):
        super().__init__(
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=rollout_device,
        )
        self.batch_size = int(batch_size)
        self.rollout = RolloutBuffer(
            rollout_len=rollout_len,
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=self.device,
        )
        self.replay = ReplayBuffer(
            capacity=replay_capacity,
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=replay_device,
            storage_dtype=storage_dtype,
            steps_per_epoch=self.batch_size,
        )

    def __len__(self) -> int:
        return len(self.rollout) + len(self.replay)

    @torch.no_grad()
    def flush_rollout_to_replay(self, last_obs=None, last_state=None, last_alive=None) -> int:
        """Đổ toàn bộ transition hiện có trong `rollout` sang `replay` theo FIFO."""
        if self.rollout.step == 0:
            return 0
        exported = self.rollout.export_transitions(
            last_obs=last_obs,
            last_state=last_state,
            last_alive=last_alive,
        )
        if exported is None:
            return 0
        obs_f, state_f, act_f, rew_f, mask_f, done_f, nobs_f, nstate_f, nmask_f = exported
        self.replay.add_batch(
            obs=obs_f,
            state=state_f,
            actions=act_f,
            rewards=rew_f,
            masks=mask_f > 0.5,
            dones=done_f > 0.5,
            next_obs=nobs_f,
            next_state=nstate_f,
            next_masks=nmask_f > 0.5,
        )
        return int(obs_f.shape[0])

    def reset(self) -> None:
        """Đổ dữ liệu rollout của policy cũ sang ReplayBuffer trước khi reset RolloutBuffer."""
        self.flush_rollout_to_replay()
        self.rollout.reset()

    def clear(self) -> None:
        self.rollout.clear()
        self.replay.clear()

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
        self.rollout.add(
            obs=obs,
            state=state,
            actions=actions,
            log_probs=log_probs,
            rewards=rewards,
            values=values,
            dones=dones,
            masks=masks,
            next_obs=next_obs,
            next_state=next_state,
            next_masks=next_masks,
        )

    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Lấy toàn bộ `RolloutBuffer` và mix thêm từ `ReplayBuffer` cho đủ `batch_size`, rồi chia minibatch."""
        has_rollout = len(self.rollout) > 0
        has_replay = len(self.replay) > 0
        if not has_rollout and not has_replay:
            return

        dev = target_device or self.device
        if not has_rollout:
            yield from self.replay.iter_transition_minibatches(minibatch_size, target_device=dev)
            return

        on_data = self.rollout.export_transitions(
            last_obs=last_obs,
            last_state=last_state,
            last_alive=last_alive,
        )
        n_on = int(on_data[0].shape[0])
        n_off = min(max(0, self.batch_size - n_on), len(self.replay)) if has_replay else 0

        if n_off == 0:
            data = tuple(
                t if t.device == dev else t.to(dev, non_blocking=(dev.type == "cuda"))
                for t in on_data
            )
            total = n_on
        else:
            off_idx = torch.randperm(len(self.replay), device=self.replay.device)[:n_off]
            off_data = self.replay._gather_indices(off_idx, dev)
            data = tuple(
                torch.cat(
                    [t_on if t_on.device == dev else t_on.to(dev, non_blocking=(dev.type == "cuda")), t_off],
                    dim=0,
                )
                for t_on, t_off in zip(on_data, off_data)
            )
            total = n_on + n_off

        perm = torch.randperm(total, device=dev)
        for start in range(0, total, minibatch_size):
            sel = perm[start : start + minibatch_size]
            yield tuple(t[sel] for t in data)
