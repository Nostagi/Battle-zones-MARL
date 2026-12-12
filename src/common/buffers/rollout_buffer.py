"""Bộ đệm rollout on-policy thống nhất (`RolloutBuffer`), sẵn sàng kết hợp với `MixedBuffer`.

Chỉ lưu một trường `rewards (T, E, N)` và một trường `values (T, E, N)` duy nhất
(nhận `Tensor | np.ndarray | float | dict{"team": ..., "individual": ...} | None`),
không lưu trùng lặp hai bộ đệm tách biệt.
"""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer, ScalarOrMapping


class RolloutBuffer(BaseBuffer):
    """Bộ đệm rollout đa môi trường, tính GAE trên Gain chung và chia minibatch cho PPO/MixedBuffer."""

    def __init__(
        self,
        rollout_length: int,
        num_envs: int,
        num_agents: int = 81,
        obs_shape: tuple[int, ...] = (7, 13, 13),
        state_shape: tuple[int, ...] = (9, 15, 15),
        state_coarse_shape: tuple[int, ...] | None = (9, 9, 9),
        device: str | torch.device | None = None,
        store_action_masks: bool = True,
        num_actions: int = 21,
        team_value_weight: float = 0.5,
    ):
        super().__init__(
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=device,
        )
        self.rollout_length = int(rollout_length)
        self.step = 0
        self._has_last = False
        self.store_action_masks = bool(store_action_masks)
        self.num_actions = int(num_actions)
        self.team_value_weight = float(team_value_weight)
        self.state_coarse_shape = tuple(state_coarse_shape) if state_coarse_shape is not None else None

        # Bộ nhớ rollout trên DEVICE: lưu state_fine (9, 15, 15) và state_coarse (9, 9, 9) đã nén
        self.obs = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents) + self.obs_shape,  # (T, E, N, 7, 13, 13)
            dtype=torch.float32,
            device=self.device,
        )
        self.state = torch.zeros(
            (self.rollout_length, self.num_envs) + self._state_shape,                 # (T, E, 9, 15, 15)
            dtype=torch.float32,
            device=self.device,
        )
        self.state_coarse: torch.Tensor | None = (
            torch.zeros(
                (self.rollout_length, self.num_envs) + self.state_coarse_shape,       # (T, E, 9, 9, 9)
                dtype=torch.float32,
                device=self.device,
            )
            if self.state_coarse_shape is not None
            else None
        )
        self.actions = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.long,
            device=self.device,
        )
        self.log_probs = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.rewards = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.values = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        # Bộ đệm phụ chẩn đoán riêng từng Critic (chỉ điền khi `values` truyền vào dạng dict)
        self.team_values = torch.zeros(
            (self.rollout_length, self.num_envs),                                     # (T, E)
            dtype=torch.float32,
            device=self.device,
        )
        self.individual_values = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self._has_dual_values = False
        self.dones = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.truncations = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.truncation_values = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.masks = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.advantages = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.returns = torch.zeros(
            (self.rollout_length, self.num_envs, self.num_agents),                    # (T, E, N)
            dtype=torch.float32,
            device=self.device,
        )
        self.action_masks: torch.Tensor | None = (
            torch.ones(
                (self.rollout_length, self.num_envs, self.num_agents, self.num_actions),  # (T, E, N, 21)
                dtype=torch.bool,
                device=self.device,
            )
            if self.store_action_masks
            else None
        )

        # Trạng thái kế tiếp ở bước cuối cùng của rollout (phục vụ transition export / MixedBuffer)
        self.last_obs = torch.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=torch.float32, device=self.device)
        self.last_state = torch.zeros((self.num_envs,) + self._state_shape, dtype=torch.float32, device=self.device)
        self.last_state_coarse: torch.Tensor | None = (
            torch.zeros((self.num_envs,) + self.state_coarse_shape, dtype=torch.float32, device=self.device)
            if self.state_coarse_shape is not None
            else None
        )
        self.last_masks = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=self.device)

    def __len__(self) -> int:
        return self.step * self.num_envs

    def reset(self) -> None:
        self.step = 0
        self._has_last = False
        self._has_dual_values = False

    def clear(self) -> None:
        self.reset()

    @torch.no_grad()
    def set_last(self, last_obs, last_state, last_masks, last_state_coarse=None) -> None:
        """Cập nhật ảnh chụp cuối rollout `(last_obs, last_state, last_masks, last_state_coarse)`."""
        self.last_obs.copy_(self._to_buffer(last_obs, torch.float32))
        self.last_state.copy_(self._to_buffer(last_state, torch.float32))
        if self.last_state_coarse is not None and last_state_coarse is not None:
            self.last_state_coarse.copy_(self._to_buffer(last_state_coarse, torch.float32))
        self.last_masks.copy_(self._to_buffer(last_masks, torch.float32))
        self._has_last = True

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
        """Ghi thêm 1 bước thời gian `(E, ...)` vào vị trí `self.step` của RolloutBuffer."""
        if self.step >= self.rollout_length:
            raise IndexError(f"RolloutBuffer đã đầy (step={self.step}, rollout_length={self.rollout_length})")
        time_index = self.step
        self.obs[time_index].copy_(self._to_buffer(obs, torch.float32))
        self.state[time_index].copy_(self._to_buffer(state, torch.float32))
        if self.state_coarse is not None and state_coarse is not None:
            self.state_coarse[time_index].copy_(self._to_buffer(state_coarse, torch.float32))
        self.actions[time_index].copy_(self._to_buffer(actions, torch.long))
        if log_probs is not None:
            self.log_probs[time_index].copy_(self._to_buffer(log_probs, torch.float32))
        else:
            self.log_probs[time_index].zero_()

        # Quy đổi rewards và values (ScalarOrMapping) thành tensor thống nhất (E, N)
        self.rewards[time_index].copy_(
            self._resolve_scalar_or_mapping(rewards, team_weight=self.team_value_weight, dtype=torch.float32)
        )
        self.values[time_index].copy_(
            self._resolve_scalar_or_mapping(values, team_weight=self.team_value_weight, dtype=torch.float32)
        )
        if isinstance(values, dict) and values.get("team") is not None and values.get("individual") is not None:
            team_tensor = self._to_buffer(values["team"], torch.float32).reshape(self.num_envs)
            individual_tensor = self._broadcast_to_agents(values["individual"], dtype=torch.float32)
            self.team_values[time_index].copy_(team_tensor)
            self.individual_values[time_index].copy_(individual_tensor)
            self._has_dual_values = True
        self.dones[time_index].copy_(self._broadcast_to_agents(dones, dtype=torch.float32))
        if truncations is not None:
            self.truncations[time_index].copy_(self._broadcast_to_agents(truncations, dtype=torch.float32))
        else:
            self.truncations[time_index].zero_()
        if truncation_values is not None:
            self.truncation_values[time_index].copy_(
                self._resolve_scalar_or_mapping(truncation_values, team_weight=self.team_value_weight, dtype=torch.float32)
            )
        else:
            self.truncation_values[time_index].zero_()

        self.masks[time_index].copy_(self._broadcast_to_agents(masks, dtype=torch.float32))
        if self.action_masks is not None:
            if action_masks is not None:
                self.action_masks[time_index].copy_(self._to_buffer(action_masks, torch.bool))
            else:
                self.action_masks[time_index].fill_(True)

        if next_obs is not None and next_state is not None and next_masks is not None:
            self.set_last(next_obs, next_state, next_masks, last_state_coarse=next_state_coarse)
        self.step += 1

    @torch.no_grad()
    def compute_gae(
        self,
        last_values: ScalarOrMapping,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Tính GAE và Gain chung `returns = advantages + values` trên 1 luồng reward/value hợp nhất."""
        filled_steps = self.step
        if filled_steps == 0:
            return
        last_value_tensor = self._resolve_scalar_or_mapping(
            last_values, team_weight=self.team_value_weight, dtype=torch.float32
        )
        gae = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=self.device)
        for time_index in reversed(range(filled_steps)):
            step_next_value = (
                last_value_tensor
                if time_index == filled_steps - 1
                else self.values[time_index + 1] * self.masks[time_index + 1]
            )
            trace_mask = 1.0 - self.dones[time_index]
            is_truncation = (self.dones[time_index] > 0.5) & (self.truncations[time_index] > 0.5)
            next_value = torch.where(is_truncation, self.truncation_values[time_index], step_next_value)
            bootstrap_mask = torch.where(is_truncation, torch.ones_like(trace_mask), trace_mask)

            delta = self.rewards[time_index] + gamma * bootstrap_mask * next_value - self.values[time_index]
            gae = (delta + gamma * gae_lambda * trace_mask * gae) * self.masks[time_index]
            self.advantages[time_index] = gae

        self.returns[:filled_steps] = self.advantages[:filled_steps] + self.values[:filled_steps]

    def iter_ppo_minibatches(
        self,
        minibatch_steps: int,
        target_device: torch.device | None = None,
        advantage_clip: float | None = 10.0,
        normalize_advantages: bool = False,
        return_indices: bool = False,
    ):
        """Trộn theo bước `(time, env)` để `StateCritic` chạy 1 lần mỗi global state, rồi chia minibatch."""
        filled_steps = self.step
        if filled_steps == 0:
            return
        target = target_device or self.device
        non_blocking = target != self.device

        alive_float = self.masks[:filled_steps]
        valid_mask = alive_float > 0.5
        if not bool(valid_mask.any()):
            return

        advantages = self.advantages[:filled_steps]
        if normalize_advantages:
            valid_advantages = advantages[valid_mask]
            selected_advantages = torch.zeros_like(advantages)
            selected_advantages[valid_mask] = (valid_advantages - valid_advantages.mean()) / (
                valid_advantages.std(unbiased=False) + 1e-8
            )
            if advantage_clip is not None and float(advantage_clip) > 0.0:
                selected_advantages = selected_advantages.clamp(-float(advantage_clip), float(advantage_clip))
        else:
            selected_advantages = advantages

        # Trộn chỉ số (T * E) để giữ trọn N=81 agent của cùng 1 env-step trong 1 batch (StateCritic chạy 1 lần/env-step)
        total_steps = filled_steps * self.num_envs
        obs_flat = self.obs[:filled_steps].reshape(total_steps, self.num_agents, *self.obs_shape)          # (T*E, N, 7, 13, 13)
        state_fine_flat = self.state[:filled_steps].reshape(total_steps, *self._state_shape)               # (T*E, 9, 15, 15)
        state_coarse_flat = (
            self.state_coarse[:filled_steps].reshape(total_steps, *self.state_coarse_shape)                # (T*E, 9, 9, 9)
            if self.state_coarse is not None and self.state_coarse_shape is not None
            else None
        )
        actions_flat = self.actions[:filled_steps].reshape(total_steps, self.num_agents)                   # (T*E, N)
        log_probs_flat = self.log_probs[:filled_steps].reshape(total_steps, self.num_agents)               # (T*E, N)
        advantages_flat = selected_advantages.reshape(total_steps, self.num_agents)                        # (T*E, N)
        returns_flat = self.returns[:filled_steps].reshape(total_steps, self.num_agents)                   # (T*E, N)
        alive_flat = alive_float.reshape(total_steps, self.num_agents)                                     # (T*E, N)
        action_masks_flat = (
            self.action_masks[:filled_steps].reshape(total_steps, self.num_agents, self.num_actions)       # (T*E, N, 21)
            if self.action_masks is not None
            else None
        )

        permutation = torch.randperm(total_steps, device=self.device)
        step_batch_size = max(1, int(minibatch_steps))
        for start in range(0, total_steps, step_batch_size):
            selected = permutation[start : start + step_batch_size]
            batch_tuple = (
                obs_flat[selected].to(target, non_blocking=non_blocking),                                  # (B, N, 7, 13, 13)
                state_fine_flat[selected].to(target, non_blocking=non_blocking),                           # (B, 9, 15, 15)
                (
                    state_coarse_flat[selected].to(target, non_blocking=non_blocking)                      # (B, 9, 9, 9)
                    if state_coarse_flat is not None
                    else None
                ),
                actions_flat[selected].to(target, non_blocking=non_blocking),                              # (B, N)
                (
                    action_masks_flat[selected].to(target, non_blocking=non_blocking)                      # (B, N, 21)
                    if action_masks_flat is not None
                    else None
                ),
                log_probs_flat[selected].to(target, non_blocking=non_blocking),                            # (B, N)
                advantages_flat[selected].to(target, non_blocking=non_blocking),                           # (B, N)
                returns_flat[selected].to(target, non_blocking=non_blocking),                              # (B, N)
                alive_flat[selected].to(target, non_blocking=non_blocking),                                # (B, N)
            )
            if return_indices:
                yield (selected.to(target, non_blocking=non_blocking), *batch_tuple)
            else:
                yield batch_tuple

    def _resolve_last(self, last_obs, last_state, last_alive) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if last_obs is not None and last_state is not None and last_alive is not None:
            return (
                torch.as_tensor(last_obs, dtype=torch.float32),
                torch.as_tensor(last_state, dtype=torch.float32),
                torch.as_tensor(last_alive, dtype=torch.float32),
            )
        if self._has_last:
            return self.last_obs, self.last_state, self.last_masks
        raise ValueError("Cần truyền (last_obs, last_state, last_alive) hoặc next_* khi gọi add() cho RolloutBuffer.")

    @staticmethod
    def _gather_next(
        flat_tensor: torch.Tensor,
        last_tensor: torch.Tensor,
        selected: torch.Tensor,
        num_envs: int,
        total_steps: int,
        target: torch.device,
        non_blocking: bool,
    ) -> torch.Tensor:
        """Lấy phần tử bước kế tiếp `(t + 1, env)` hoặc `last_tensor` ở bước cuối rollout."""
        next_indices = selected + num_envs
        from_buffer = next_indices < total_steps
        output = flat_tensor[next_indices.clamp(max=total_steps - 1)].to(target, non_blocking=non_blocking)
        if not bool(from_buffer.all()):
            last_rows = ~from_buffer
            env_indices = (selected[last_rows] % num_envs).to(last_tensor.device)
            output[last_rows.to(target)] = last_tensor[env_indices].to(target, non_blocking=non_blocking)
        return output

    @torch.no_grad()
    def export_transitions(self, last_obs=None, last_state=None, last_alive=None):
        """Xuất toàn bộ rollout hiện tại thành các tensor transition phẳng `(T*E, ...)` cho `MixedBuffer`."""
        filled_steps = self.step
        if filled_steps == 0:
            return None
        resolved_obs, resolved_state, resolved_alive = self._resolve_last(last_obs, last_state, last_alive)
        resolved_obs = self._to_buffer(resolved_obs, torch.float32)
        resolved_state = self._to_buffer(resolved_state, torch.float32)
        resolved_alive = self._to_buffer(resolved_alive, torch.float32)

        total_steps = filled_steps * self.num_envs
        obs_flat = self.obs[:filled_steps].reshape(total_steps, self.num_agents, *self.obs_shape)
        state_flat = self.state[:filled_steps].reshape(total_steps, *self._state_shape)
        actions_flat = self.actions[:filled_steps].reshape(total_steps, self.num_agents)
        rewards_flat = self.rewards[:filled_steps].reshape(total_steps, self.num_agents)
        masks_flat = self.masks[:filled_steps].reshape(total_steps, self.num_agents)
        dones_flat = self.dones[:filled_steps].reshape(total_steps, self.num_agents)

        next_obs_flat = torch.cat([self.obs[1:filled_steps], resolved_obs.unsqueeze(0)], dim=0).reshape(
            total_steps, self.num_agents, *self.obs_shape
        )
        next_state_flat = torch.cat([self.state[1:filled_steps], resolved_state.unsqueeze(0)], dim=0).reshape(
            total_steps, *self._state_shape
        )
        next_masks_flat = torch.cat([self.masks[1:filled_steps], resolved_alive.unsqueeze(0)], dim=0).reshape(
            total_steps, self.num_agents
        )
        return (
            obs_flat,
            state_flat,
            actions_flat,
            rewards_flat,
            masks_flat,
            dones_flat,
            next_obs_flat,
            next_state_flat,
            next_masks_flat,
        )

    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Sinh các minibatch transition chuẩn hóa dùng chung với `MixedBuffer` / `ReplayBuffer`."""
        filled_steps = self.step
        if filled_steps == 0:
            return
        target = target_device or self.device
        non_blocking = target != self.device
        total_steps = filled_steps * self.num_envs

        resolved_obs, resolved_state, resolved_alive = self._resolve_last(last_obs, last_state, last_alive)

        obs_flat = self.obs[:filled_steps].reshape(total_steps, self.num_agents, *self.obs_shape)
        state_flat = self.state[:filled_steps].reshape(total_steps, *self._state_shape)
        actions_flat = self.actions[:filled_steps].reshape(total_steps, self.num_agents)
        rewards_flat = self.rewards[:filled_steps].reshape(total_steps, self.num_agents)
        masks_flat = self.masks[:filled_steps].reshape(total_steps, self.num_agents)
        dones_flat = self.dones[:filled_steps].reshape(total_steps, self.num_agents)

        permutation = torch.randperm(total_steps, device=self.device)
        for start in range(0, total_steps, minibatch_size):
            selected = permutation[start : start + minibatch_size]
            yield (
                obs_flat[selected].to(target, non_blocking=non_blocking),
                state_flat[selected].to(target, non_blocking=non_blocking),
                actions_flat[selected].to(target, non_blocking=non_blocking),
                rewards_flat[selected].to(target, non_blocking=non_blocking),
                masks_flat[selected].to(target, non_blocking=non_blocking),
                dones_flat[selected].to(target, non_blocking=non_blocking),
                self._gather_next(obs_flat, resolved_obs, selected, self.num_envs, total_steps, target, non_blocking),
                self._gather_next(state_flat, resolved_state, selected, self.num_envs, total_steps, target, non_blocking),
                self._gather_next(masks_flat, resolved_alive, selected, self.num_envs, total_steps, target, non_blocking),
            )
