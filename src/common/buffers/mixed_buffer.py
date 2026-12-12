"""Bộ đệm hỗn hợp (`MixedBuffer`): kết hợp toàn bộ `RolloutBuffer` (policy hiện tại) và bù thêm từ `ReplayBuffer`."""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer, ScalarOrMapping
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
        rollout_length: int,
        num_envs: int,
        num_agents: int,
        batch_size: int = 512,
        replay_capacity: int = 4096,
        obs_shape: tuple[int, ...] = (7, 13, 13),
        state_shape: tuple[int, ...] = (9, 15, 15),
        rollout_device: str | torch.device = "cuda",
        replay_device: str | torch.device = "cuda",
        storage_dtype: str | torch.dtype = torch.float16,
        team_value_weight: float = 0.5,
    ):
        super().__init__(
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=rollout_device,
        )
        self.batch_size = int(batch_size)
        # Kho on-policy cho policy hiện tại (transition off-policy dùng state_fine làm đại diện)
        self.rollout = RolloutBuffer(
            rollout_length=rollout_length,
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            state_coarse_shape=None,
            device=self.device,
            team_value_weight=team_value_weight,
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
        (
            obs_flat,
            state_flat,
            actions_flat,
            rewards_flat,
            masks_flat,
            dones_flat,
            next_obs_flat,
            next_state_flat,
            next_masks_flat,
        ) = exported
        self.replay.add_batch(
            obs=obs_flat,
            state=state_flat,
            actions=actions_flat,
            rewards=rewards_flat,
            masks=masks_flat > 0.5,
            dones=dones_flat > 0.5,
            next_obs=next_obs_flat,
            next_state=next_state_flat,
            next_masks=next_masks_flat > 0.5,
        )
        return int(obs_flat.shape[0])

    def reset(self) -> None:
        """Đổ dữ liệu rollout của policy cũ sang `ReplayBuffer` trước khi reset `RolloutBuffer`."""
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
        rewards: ScalarOrMapping,
        values: ScalarOrMapping,
        dones,
        masks,
        next_obs=None,
        next_state=None,
        next_masks=None,
        action_masks=None,
        truncations=None,
        truncation_values=None,
        state_coarse=None,
        next_state_coarse=None,
    ) -> None:
        """Ghi transition hiện tại vào `self.rollout` (tầng on-policy của MixedBuffer)."""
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
            action_masks=action_masks,
            truncations=truncations,
            truncation_values=truncation_values,
            state_coarse=state_coarse,
            next_state_coarse=next_state_coarse,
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

        target = target_device or self.device
        if not has_rollout:
            yield from self.replay.iter_transition_minibatches(minibatch_size, target_device=target)
            return

        on_policy_data = self.rollout.export_transitions(
            last_obs=last_obs,
            last_state=last_state,
            last_alive=last_alive,
        )
        num_on_policy = int(on_policy_data[0].shape[0])
        num_off_policy = min(max(0, self.batch_size - num_on_policy), len(self.replay)) if has_replay else 0

        if num_off_policy == 0:
            combined_data = tuple(
                tensor if tensor.device == target else tensor.to(target, non_blocking=(target.type == "cuda"))
                for tensor in on_policy_data
            )
            total_transitions = num_on_policy
        else:
            off_policy_indices = torch.randperm(len(self.replay), device=self.replay.device)[:num_off_policy]
            off_policy_data = self.replay._gather_indices(off_policy_indices, target)
            combined_data = tuple(
                torch.cat(
                    [
                        tensor_on
                        if tensor_on.device == target
                        else tensor_on.to(target, non_blocking=(target.type == "cuda")),
                        tensor_off,
                    ],
                    dim=0,
                )
                for tensor_on, tensor_off in zip(on_policy_data, off_policy_data)
            )
            total_transitions = num_on_policy + num_off_policy

        permutation = torch.randperm(total_transitions, device=target)
        for start in range(0, total_transitions, minibatch_size):
            selected = permutation[start : start + minibatch_size]
            yield tuple(tensor[selected] for tensor in combined_data)
