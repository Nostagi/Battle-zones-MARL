"""Bộ đệm rollout đa môi trường, tính GAE và chia minibatch (`RolloutBuffer`)."""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer
from src.common.utils import DEVICE


class RolloutBuffer(BaseBuffer):
    """Bộ đệm on-policy hỗ trợ E môi trường song song và giao diện thống nhất."""

    def __init__(
        self,
        rollout_len: int,
        num_envs: int,
        num_agents: int,
        obs_shape: tuple[int, ...] = (13, 13, 7),
        state_shape: tuple[int, ...] = (9, 9, 7),
        device: str | torch.device | None = None,
        store_action_masks: bool = False,
        num_actions: int = 21,
    ):
        super().__init__(
            num_envs=num_envs,
            num_agents=num_agents,
            obs_shape=obs_shape,
            state_shape=state_shape,
            device=device,
        )
        self.T = int(rollout_len)
        self.step = 0
        self._has_last = False
        self.store_action_masks = bool(store_action_masks)
        self.num_actions = int(num_actions)

        self.obs = torch.zeros((self.T, self.E, self.N) + self.obs_shape, dtype=torch.float32, device=self.device)
        self.state = torch.zeros((self.T, self.E) + self._state_shape, dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.T, self.E, self.N), dtype=torch.long, device=self.device)
        self.log_probs = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.truncations = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.masks = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.advantages = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.action_masks: torch.Tensor | None = (
            torch.ones((self.T, self.E, self.N, self.num_actions), dtype=torch.bool, device=self.device)
            if self.store_action_masks
            else None
        )

        # Bộ nhớ cấp độ team cho chế độ `team_shared` (mỗi (t, env) 1 target duy nhất)
        self.team_rewards = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_values = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_dones = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_truncations = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_masks = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_advantages = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_returns = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)

        # Lưu trạng thái kế tiếp của bước cuối cùng trong rollout (phục vụ transition sampling & MixedBuffer)
        self.last_obs = torch.zeros((self.E, self.N) + self.obs_shape, dtype=torch.float32, device=self.device)
        self.last_state = torch.zeros((self.E,) + self._state_shape, dtype=torch.float32, device=self.device)
        self.last_masks = torch.zeros((self.E, self.N), dtype=torch.float32, device=self.device)

    def __len__(self) -> int:
        return self.step * self.E

    def reset(self) -> None:
        self.step = 0
        self._has_last = False

    def clear(self) -> None:
        self.reset()

    @torch.no_grad()
    def set_last(self, last_obs, last_state, last_masks) -> None:
        """Cập nhật ảnh chụp cuối rollout `(last_obs, last_state, last_masks)`."""
        self.last_obs.copy_(self._to_buf(last_obs, torch.float32))
        self.last_state.copy_(self._to_buf(last_state, torch.float32))
        self.last_masks.copy_(self._to_buf(last_masks, torch.float32))
        self._has_last = True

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
        action_masks=None,
        truncations=None,
    ) -> None:
        if self.step >= self.T:
            raise IndexError(f"RolloutBuffer đã đầy (step={self.step}, T={self.T})")
        t = self.step
        self.obs[t].copy_(self._to_buf(obs, torch.float32))
        self.state[t].copy_(self._to_buf(state, torch.float32))
        self.actions[t].copy_(self._to_buf(actions, torch.long))
        if log_probs is not None:
            self.log_probs[t].copy_(self._to_buf(log_probs, torch.float32))
        else:
            self.log_probs[t].zero_()
        self.rewards[t].copy_(self._to_buf(rewards, torch.float32))
        if values is not None:
            self.values[t].copy_(self._to_buf(values, torch.float32))
        else:
            self.values[t].zero_()
        self.dones[t].copy_(self._to_buf(dones, torch.float32))
        if truncations is not None:
            self.truncations[t].copy_(self._to_buf(truncations, torch.float32))
        else:
            self.truncations[t].zero_()
        self.masks[t].copy_(self._to_buf(masks, torch.float32))
        if self.action_masks is not None:
            if action_masks is not None:
                self.action_masks[t].copy_(self._to_buf(action_masks, torch.bool))
            else:
                self.action_masks[t].fill_(True)
        if next_obs is not None and next_state is not None and next_masks is not None:
            self.set_last(next_obs, next_state, next_masks)
        self.step += 1

    @torch.no_grad()
    def compute_gae(
        self,
        last_values,
        gamma: float,
        gae_lambda: float,
        trunc_values=None,
    ) -> None:
        """Tính GAE per-agent tách bạch `bootstrap_mask` (`b`) và `trace_mask` (`c`).

        - True terminal hoặc agent chết (`done=1, trunc=0`): `b = 0, c = 0`.
        - Time-limit truncation (`done=1, trunc=1`):
          + Luôn đặt `c = 0` để cắt hoàn toàn trace GAE qua ranh giới reset.
          + Nếu truyền `trunc_values`, đặt `b = 1` dùng `trunc_values[t]` để bootstrap.
          + Nếu không truyền `trunc_values` (khi caller đã cộng sẵn `gamma * v_trunc` vào `rewards[t]`), `b = 0` với `values[t+1]`.
        """
        t_filled = self.step
        if t_filled == 0:
            return
        last_v = self._to_buf(last_values, torch.float32)
        trunc_v_buf = self._to_buf(trunc_values, torch.float32) if trunc_values is not None else None
        gae = torch.zeros((self.E, self.N), dtype=torch.float32, device=self.device)
        for t in reversed(range(t_filled)):
            step_next_v = last_v if t == t_filled - 1 else self.values[t + 1] * self.masks[t + 1]
            trace_mask = 1.0 - self.dones[t]
            if trunc_v_buf is not None:
                is_trunc = (self.dones[t] > 0.5) & (self.truncations[t] > 0.5)
                next_v = torch.where(is_trunc, trunc_v_buf[t], step_next_v)
                bootstrap_mask = torch.where(is_trunc, torch.ones_like(trace_mask), trace_mask)
            else:
                next_v = step_next_v
                bootstrap_mask = trace_mask
            delta = self.rewards[t] + gamma * bootstrap_mask * next_v - self.values[t]
            gae = (delta + gamma * gae_lambda * trace_mask * gae) * self.masks[t]
            self.advantages[t] = gae
        self.returns[:t_filled] = self.advantages[:t_filled] + self.values[:t_filled]

    @torch.no_grad()
    def compute_team_gae(
        self,
        last_team_values,
        gamma: float,
        gae_lambda: float,
        trunc_team_values=None,
    ) -> None:
        """Tính GAE cấp team `(T, E)` cho chế độ `team_shared`, tách bạch agent death và team terminal."""
        t_filled = self.step
        if t_filled == 0:
            return
        alive_counts = self.masks[:t_filled].sum(dim=-1)  # (t_filled, E)
        self.team_masks[:t_filled] = (alive_counts > 0.5).float()
        self.team_rewards[:t_filled] = (self.rewards[:t_filled] * self.masks[:t_filled]).sum(dim=-1) / alive_counts.clamp(
            min=1.0
        )
        # Chỉ dùng slot còn sống đầu tiên để trích scalar team value (tất cả slot cùng env mang 1 team value)
        first_alive_idx = self.masks[:t_filled].argmax(dim=-1, keepdim=True)  # (t_filled, E, 1)
        self.team_values[:t_filled] = self.values[:t_filled].gather(-1, first_alive_idx).squeeze(-1)
        # Agent death đơn lẻ không kết thúc team GAE; team chỉ kết thúc khi mọi agent trong env đều done
        self.team_dones[:t_filled] = (self.dones[:t_filled].min(dim=-1).values > 0.5).float()
        self.team_truncations[:t_filled] = (self.truncations[:t_filled].max(dim=-1).values > 0.5).float()

        last_v = self._to_buf(last_team_values, torch.float32)
        if last_v.ndim == 2:
            last_v = last_v[:, 0]
        trunc_v_buf = self._to_buf(trunc_team_values, torch.float32) if trunc_team_values is not None else None
        gae = torch.zeros((self.E,), dtype=torch.float32, device=self.device)
        for t in reversed(range(t_filled)):
            step_next_v = last_v if t == t_filled - 1 else self.team_values[t + 1] * self.team_masks[t + 1]
            trace_mask = 1.0 - self.team_dones[t]
            if trunc_v_buf is not None:
                is_trunc = (self.team_dones[t] > 0.5) & (self.team_truncations[t] > 0.5)
                next_v = torch.where(is_trunc, trunc_v_buf[t], step_next_v)
                bootstrap_mask = torch.where(is_trunc, torch.ones_like(trace_mask), trace_mask)
            else:
                next_v = step_next_v
                bootstrap_mask = trace_mask
            delta = self.team_rewards[t] + gamma * bootstrap_mask * next_v - self.team_values[t]
            gae = (delta + gamma * gae_lambda * trace_mask * gae) * self.team_masks[t]
            self.team_advantages[t] = gae

        self.team_returns[:t_filled] = self.team_advantages[:t_filled] + self.team_values[:t_filled]
        # Broadcast team advantage sang các agent transition hợp lệ cho Actor PPO loss
        self.advantages[:t_filled] = self.team_advantages[:t_filled].unsqueeze(-1) * self.masks[:t_filled]
        self.returns[:t_filled] = self.team_returns[:t_filled].unsqueeze(-1) * self.masks[:t_filled]

    def iter_minibatches(
        self,
        minibatch_size: int,
        target_device: torch.device | None = None,
        dedup_states: bool = False,
        return_action_masks: bool = False,
        team_value_mode: bool = False,
    ):
        """Sinh minibatch cho PPO/MAPPO (kèm advantage đã chuẩn hóa, return và tùy chọn action_masks/team_returns).

        Khi `dedup_states=True`, chỉ truyền các Global State duy nhất trong minibatch kèm
        chỉ số ánh xạ `inv_idx` để StateEncoder chỉ tính 1 lần mỗi `(t, env)` (giữ nguyên 100% gradient).
        """
        t_filled = self.step
        if t_filled == 0:
            return
        if team_value_mode and not dedup_states:
            raise ValueError("team_value_mode=True yêu cầu dedup_states=True để đếm mỗi unique team state đúng 1 lần.")
        if return_action_masks and self.action_masks is None:
            raise RuntimeError("RolloutBuffer chưa bật store_action_masks=True nên không thể trả về action_masks.")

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
        flat_act_masks = (
            self.action_masks[:t_filled].reshape(-1, self.num_actions) if return_action_masks else None
        )
        flat_team_ret = self.team_returns[:t_filled].reshape(-1) if team_value_mode else None

        valid_adv = flat_adv[valid_idx]
        norm_adv = (valid_adv - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)

        perm = torch.randperm(n_valid, device=self.device)
        for start in range(0, n_valid, minibatch_size):
            sel = perm[start:start + minibatch_size]
            flat_sel = valid_idx[sel]
            state_sel = torch.div(flat_sel, self.N, rounding_mode="floor")
            if dedup_states:
                uniq_state_sel, inv_idx = torch.unique(state_sel, return_inverse=True)
                items = [
                    flat_obs[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_state[uniq_state_sel].to(dev, non_blocking=non_blocking),
                    inv_idx.to(dev, non_blocking=non_blocking),
                    flat_act[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_lp[flat_sel].to(dev, non_blocking=non_blocking),
                    norm_adv[sel].to(dev, non_blocking=non_blocking),
                    (
                        flat_team_ret[uniq_state_sel].to(dev, non_blocking=non_blocking)
                        if team_value_mode and flat_team_ret is not None
                        else flat_ret[flat_sel].to(dev, non_blocking=non_blocking)
                    ),
                ]
                if return_action_masks and flat_act_masks is not None:
                    items.append(flat_act_masks[flat_sel].to(dev, non_blocking=non_blocking))
                yield tuple(items)
            else:
                items = [
                    flat_obs[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_state[state_sel].to(dev, non_blocking=non_blocking),
                    flat_act[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_lp[flat_sel].to(dev, non_blocking=non_blocking),
                    norm_adv[sel].to(dev, non_blocking=non_blocking),
                    flat_ret[flat_sel].to(dev, non_blocking=non_blocking),
                ]
                if return_action_masks and flat_act_masks is not None:
                    items.append(flat_act_masks[flat_sel].to(dev, non_blocking=non_blocking))
                yield tuple(items)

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
        sel: torch.Tensor,
        num_envs: int,
        total_steps: int,
        dev: torch.device,
        non_blocking: bool,
    ) -> torch.Tensor:
        """Lấy phần tử bước kế tiếp (t+1, e) hoặc `last_tensor` nếu đang ở bước cuối rollout."""
        next_idx = sel + num_envs
        from_buf = next_idx < total_steps
        out = flat_tensor[next_idx.clamp(max=total_steps - 1)].to(dev, non_blocking=non_blocking)
        if not bool(from_buf.all()):
            last_rows = ~from_buf
            env_idx = (sel[last_rows] % num_envs).to(last_tensor.device)
            out[last_rows.to(dev)] = last_tensor[env_idx].to(dev, non_blocking=non_blocking)
        return out

    @torch.no_grad()
    def export_transitions(self, last_obs=None, last_state=None, last_alive=None):
        """Xuất toàn bộ rollout hiện tại thành các tensor transition phẳng `(T*E, ...)`."""
        t_filled = self.step
        if t_filled == 0:
            return None
        l_obs, l_state, l_alive = self._resolve_last(last_obs, last_state, last_alive)
        l_obs = self._to_buf(l_obs, torch.float32)
        l_state = self._to_buf(l_state, torch.float32)
        l_alive = self._to_buf(l_alive, torch.float32)

        total_steps = t_filled * self.E
        obs_flat = self.obs[:t_filled].reshape(total_steps, self.N, *self.obs_shape)
        state_flat = self.state[:t_filled].reshape(total_steps, *self._state_shape)
        act_flat = self.actions[:t_filled].reshape(total_steps, self.N)
        rew_flat = self.rewards[:t_filled].reshape(total_steps, self.N)
        mask_flat = self.masks[:t_filled].reshape(total_steps, self.N)
        done_flat = self.dones[:t_filled].reshape(total_steps, self.N)

        next_obs_flat = torch.cat([self.obs[1:t_filled], l_obs.unsqueeze(0)], dim=0).reshape(
            total_steps, self.N, *self.obs_shape
        )
        next_state_flat = torch.cat([self.state[1:t_filled], l_state.unsqueeze(0)], dim=0).reshape(
            total_steps, *self._state_shape
        )
        next_mask_flat = torch.cat([self.masks[1:t_filled], l_alive.unsqueeze(0)], dim=0).reshape(
            total_steps, self.N
        )
        return (
            obs_flat,
            state_flat,
            act_flat,
            rew_flat,
            mask_flat,
            done_flat,
            next_obs_flat,
            next_state_flat,
            next_mask_flat,
        )

    def iter_transition_minibatches(
        self,
        minibatch_size: int,
        last_obs=None,
        last_state=None,
        last_alive=None,
        target_device: torch.device | None = None,
    ):
        """Sinh các minibatch transition chuẩn hóa dùng chung với QMIXTrainer."""
        t_filled = self.step
        if t_filled == 0:
            return
        dev = target_device or self.device
        non_blocking = dev != self.device
        total_steps = t_filled * self.E

        l_obs, l_state, l_alive = self._resolve_last(last_obs, last_state, last_alive)

        obs_flat = self.obs[:t_filled].reshape(total_steps, self.N, *self.obs_shape)
        state_flat = self.state[:t_filled].reshape(total_steps, *self._state_shape)
        act_flat = self.actions[:t_filled].reshape(total_steps, self.N)
        rew_flat = self.rewards[:t_filled].reshape(total_steps, self.N)
        mask_flat = self.masks[:t_filled].reshape(total_steps, self.N)
        done_flat = self.dones[:t_filled].reshape(total_steps, self.N)

        perm = torch.randperm(total_steps, device=self.device)
        for start in range(0, total_steps, minibatch_size):
            sel = perm[start : start + minibatch_size]
            yield (
                obs_flat[sel].to(dev, non_blocking=non_blocking),
                state_flat[sel].to(dev, non_blocking=non_blocking),
                act_flat[sel].to(dev, non_blocking=non_blocking),
                rew_flat[sel].to(dev, non_blocking=non_blocking),
                mask_flat[sel].to(dev, non_blocking=non_blocking),
                done_flat[sel].to(dev, non_blocking=non_blocking),
                self._gather_next(obs_flat, l_obs, sel, self.E, total_steps, dev, non_blocking),
                self._gather_next(state_flat, l_state, sel, self.E, total_steps, dev, non_blocking),
                self._gather_next(mask_flat, l_alive, sel, self.E, total_steps, dev, non_blocking),
            )


class DualRolloutBuffer:
    """Bộ đệm on-policy channel-first cho Dual-Value MAPPO (`[T, E, N, 7, 13, 13]` & `[T, E, 7, 45, 45]`).

    Lưu tách bạch `self_rewards`/`self_values` `[T, E, N]` và `team_rewards`/`team_values` `[T, E]`,
    tính hai GAE độc lập rồi kết hợp theo `alpha * A_self + (1 - alpha) * A_team` trước khi cắt mini-batch.
    """

    def __init__(
        self,
        rollout_len: int,
        num_envs: int,
        num_agents: int = 81,
        obs_chw_shape: tuple[int, int, int] = (7, 13, 13),
        state_chw_shape: tuple[int, int, int] = (7, 45, 45),
        num_actions: int = 21,
        device: str | torch.device | None = None,
    ):
        self.T = int(rollout_len)
        self.E = int(num_envs)
        self.N = int(num_agents)
        self.obs_shape = tuple(obs_chw_shape)
        self.state_shape = tuple(state_chw_shape)
        self.num_actions = int(num_actions)
        self.device = torch.device(device) if device is not None else DEVICE
        self.step = 0

        self.obs = torch.zeros((self.T, self.E, self.N) + self.obs_shape, dtype=torch.float32, device=self.device)
        self.state = torch.zeros((self.T, self.E) + self.state_shape, dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.T, self.E, self.N), dtype=torch.long, device=self.device)
        self.action_masks = torch.ones((self.T, self.E, self.N, self.num_actions), dtype=torch.bool, device=self.device)
        self.log_probs = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)

        self.self_rewards = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.team_rewards = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.self_values = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.team_values = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)

        self.self_dones = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.self_truncations = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.team_dones = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_truncations = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.trunc_self_values = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.trunc_team_values = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)

        self.alive_masks = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)

        self.self_advantages = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.self_returns = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)
        self.team_advantages = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.team_returns = torch.zeros((self.T, self.E), dtype=torch.float32, device=self.device)
        self.advantages = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=self.device)

    def _to_buf(self, arr, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            if arr.device == self.device and arr.dtype == dtype:
                return arr
            return arr.to(device=self.device, dtype=dtype, non_blocking=(self.device.type == "cuda"))
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def __len__(self) -> int:
        return self.step * self.E

    def reset(self) -> None:
        self.step = 0

    @torch.no_grad()
    def add(
        self,
        obs_chw,
        state_chw,
        actions,
        action_masks,
        log_probs,
        self_rewards,
        team_rewards,
        self_values,
        team_values,
        self_dones,
        self_truncations,
        team_dones,
        team_truncations,
        alive_masks,
        trunc_self_values=None,
        trunc_team_values=None,
    ) -> None:
        if self.step >= self.T:
            raise IndexError(f"DualRolloutBuffer đã đầy (step={self.step}, T={self.T})")
        t = self.step
        self.obs[t].copy_(self._to_buf(obs_chw, torch.float32))
        self.state[t].copy_(self._to_buf(state_chw, torch.float32))
        self.actions[t].copy_(self._to_buf(actions, torch.long))
        self.action_masks[t].copy_(self._to_buf(action_masks, torch.bool))
        self.log_probs[t].copy_(self._to_buf(log_probs, torch.float32))
        self.self_rewards[t].copy_(self._to_buf(self_rewards, torch.float32))
        self.team_rewards[t].copy_(self._to_buf(team_rewards, torch.float32))
        self.self_values[t].copy_(self._to_buf(self_values, torch.float32))
        self.team_values[t].copy_(self._to_buf(team_values, torch.float32))
        self.self_dones[t].copy_(self._to_buf(self_dones, torch.float32))
        self.self_truncations[t].copy_(self._to_buf(self_truncations, torch.float32))
        self.team_dones[t].copy_(self._to_buf(team_dones, torch.float32))
        self.team_truncations[t].copy_(self._to_buf(team_truncations, torch.float32))
        self.alive_masks[t].copy_(self._to_buf(alive_masks, torch.float32))
        if trunc_self_values is not None:
            self.trunc_self_values[t].copy_(self._to_buf(trunc_self_values, torch.float32))
        else:
            self.trunc_self_values[t].zero_()
        if trunc_team_values is not None:
            self.trunc_team_values[t].copy_(self._to_buf(trunc_team_values, torch.float32))
        else:
            self.trunc_team_values[t].zero_()
        self.step += 1

    @torch.no_grad()
    def compute_dual_gae(
        self,
        last_self_values,
        last_team_values,
        gamma: float,
        gae_lambda: float,
        alpha: float,
    ) -> None:
        """Tính riêng GAE cho `self` và `team`, sau đó gộp thành `alpha * A_self + (1 - alpha) * A_team`."""
        t_filled = self.step
        if t_filled == 0:
            return
        last_v_self = self._to_buf(last_self_values, torch.float32)
        last_v_team = self._to_buf(last_team_values, torch.float32)

        gae_self = torch.zeros((self.E, self.N), dtype=torch.float32, device=self.device)
        gae_team = torch.zeros((self.E,), dtype=torch.float32, device=self.device)

        for t in reversed(range(t_filled)):
            # 1. Self GAE (per-agent)
            next_v_self_step = last_v_self if t == t_filled - 1 else self.self_values[t + 1] * self.alive_masks[t + 1]
            is_trunc_s = (self.self_dones[t] > 0.5) & (self.self_truncations[t] > 0.5)
            trace_s = 1.0 - self.self_dones[t]
            boot_s = torch.where(is_trunc_s, torch.ones_like(trace_s), trace_s)
            next_v_s = torch.where(is_trunc_s, self.trunc_self_values[t], next_v_self_step)
            delta_s = self.self_rewards[t] + gamma * boot_s * next_v_s - self.self_values[t]
            gae_self = (delta_s + gamma * gae_lambda * trace_s * gae_self) * self.alive_masks[t]
            self.self_advantages[t] = gae_self

            # 2. Team GAE (per-env)
            next_v_team_step = last_v_team if t == t_filled - 1 else self.team_values[t + 1]
            is_trunc_t = (self.team_dones[t] > 0.5) & (self.team_truncations[t] > 0.5)
            trace_t = 1.0 - self.team_dones[t]
            boot_t = torch.where(is_trunc_t, torch.ones_like(trace_t), trace_t)
            next_v_t = torch.where(is_trunc_t, self.trunc_team_values[t], next_v_team_step)
            delta_t = self.team_rewards[t] + gamma * boot_t * next_v_t - self.team_values[t]
            gae_team = delta_t + gamma * gae_lambda * trace_t * gae_team
            self.team_advantages[t] = gae_team

        self.self_returns[:t_filled] = self.self_advantages[:t_filled] + self.self_values[:t_filled]
        self.team_returns[:t_filled] = self.team_advantages[:t_filled] + self.team_values[:t_filled]
        self.advantages[:t_filled] = (
            float(alpha) * self.self_advantages[:t_filled]
            + (1.0 - float(alpha)) * self.team_advantages[:t_filled].unsqueeze(-1)
        ) * self.alive_masks[:t_filled]

    def iter_minibatches(
        self,
        minibatch_steps: int,
        target_device: torch.device | None = None,
        adv_clip: float | None = 10.0,
    ):
        """Trộn theo bước `(t, env)` sau khi hoàn tất GAE để giữ nguyên đồng bộ State-Obs-Action-Return."""
        t_filled = self.step
        if t_filled == 0:
            return
        dev = target_device or self.device
        non_blocking = dev != self.device

        alive_f = self.alive_masks[:t_filled]
        valid = alive_f > 0.5
        if not bool(valid.any()):
            return

        adv = self.advantages[:t_filled]
        valid_adv = adv[valid]
        norm_adv = torch.zeros_like(adv)
        norm_adv[valid] = (valid_adv - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)
        if adv_clip is not None and float(adv_clip) > 0.0:
            norm_adv = norm_adv.clamp(-float(adv_clip), float(adv_clip))

        total_steps = t_filled * self.E
        obs_flat = self.obs[:t_filled].reshape(total_steps, self.N, *self.obs_shape)
        state_flat = self.state[:t_filled].reshape(total_steps, *self.state_shape)
        act_flat = self.actions[:t_filled].reshape(total_steps, self.N)
        act_mask_flat = self.action_masks[:t_filled].reshape(total_steps, self.N, self.num_actions)
        lp_flat = self.log_probs[:t_filled].reshape(total_steps, self.N)
        adv_flat = norm_adv.reshape(total_steps, self.N)
        ret_self_flat = self.self_returns[:t_filled].reshape(total_steps, self.N)
        ret_team_flat = self.team_returns[:t_filled].reshape(total_steps)
        alive_flat = alive_f.reshape(total_steps, self.N)

        perm = torch.randperm(total_steps, device=self.device)
        step_bs = max(1, int(minibatch_steps))
        for start in range(0, total_steps, step_bs):
            sel = perm[start : start + step_bs]
            yield (
                obs_flat[sel].to(dev, non_blocking=non_blocking),
                state_flat[sel].to(dev, non_blocking=non_blocking),
                act_flat[sel].to(dev, non_blocking=non_blocking),
                act_mask_flat[sel].to(dev, non_blocking=non_blocking),
                lp_flat[sel].to(dev, non_blocking=non_blocking),
                adv_flat[sel].to(dev, non_blocking=non_blocking),
                ret_self_flat[sel].to(dev, non_blocking=non_blocking),
                ret_team_flat[sel].to(dev, non_blocking=non_blocking),
                alive_flat[sel].to(dev, non_blocking=non_blocking),
            )
