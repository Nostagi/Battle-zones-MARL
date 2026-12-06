"""Bộ đệm rollout đa môi trường, tính GAE và chia minibatch (`RolloutBuffer`)."""

from __future__ import annotations

import torch

from src.common.buffers.base import BaseBuffer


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
        self.masks[t].copy_(self._to_buf(masks, torch.float32))
        if next_obs is not None and next_state is not None and next_masks is not None:
            self.set_last(next_obs, next_state, next_masks)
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

    def iter_minibatches(
        self,
        minibatch_size: int,
        target_device: torch.device | None = None,
        dedup_states: bool = False,
    ):
        """Sinh minibatch cho PPO/MAPPO (kèm advantage đã chuẩn hóa và return).

        Khi `dedup_states=True`, chỉ truyền các Global State duy nhất trong minibatch kèm
        chỉ số ánh xạ `inv_idx` để GlobalEncoder chỉ tính 1 lần mỗi `(t, env)` (giữ nguyên 100% gradient).
        """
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
            if dedup_states:
                uniq_state_sel, inv_idx = torch.unique(state_sel, return_inverse=True)
                yield (
                    flat_obs[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_state[uniq_state_sel].to(dev, non_blocking=non_blocking),
                    inv_idx.to(dev, non_blocking=non_blocking),
                    flat_act[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_lp[flat_sel].to(dev, non_blocking=non_blocking),
                    norm_adv[sel].to(dev, non_blocking=non_blocking),
                    flat_ret[flat_sel].to(dev, non_blocking=non_blocking),
                )
            else:
                yield (
                    flat_obs[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_state[state_sel].to(dev, non_blocking=non_blocking),
                    flat_act[flat_sel].to(dev, non_blocking=non_blocking),
                    flat_lp[flat_sel].to(dev, non_blocking=non_blocking),
                    norm_adv[sel].to(dev, non_blocking=non_blocking),
                    flat_ret[flat_sel].to(dev, non_blocking=non_blocking),
                )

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
