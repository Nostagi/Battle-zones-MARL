"""`QMIXTrainer`: suy luận epsilon-greedy hợp lệ + cập nhật Double QMIX trên RolloutBuffer."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.qmix.config import QMIXConfig
from src.algorithms.qmix.net import QMIXBundle, VFLIP_ACTION, VFLIP_SLOT_PERM
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.utils import DEVICE


class QMIXTrainer:
    """Quản lý hành động epsilon-greedy, mạng target và cập nhật Double QMIX + Aux Individual TD."""

    def __init__(self, model: QMIXBundle, cfg: QMIXConfig, device: torch.device = DEVICE):
        self.model = model.to(device)
        self.target = copy.deepcopy(model).to(device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.cfg = cfg
        self.device = device
        self.cur_eps = float(cfg.eps_start)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        self._vflip_act_t = torch.tensor(VFLIP_ACTION, dtype=torch.long, device=device)
        self._vflip_slot_t = torch.tensor(VFLIP_SLOT_PERM, dtype=torch.long, device=device)

    def set_schedule(self, progress: float) -> None:
        p = float(min(1.0, max(0.0, progress)))
        decay_p = min(1.0, p / max(1e-6, self.cfg.eps_decay_frac))
        self.cur_eps = self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * decay_p
        if self.cfg.lr_end is not None:
            lr_now = self.cfg.lr + (self.cfg.lr_end - self.cfg.lr) * p
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Chọn hành động epsilon-greedy trong tập hành động hợp lệ cho toàn bộ (E, N) tác tử."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        obs_flat = obs_t.reshape(num_envs * num_agents, *obs_batch.shape[2:])

        q_values = self.model.agent_q(obs_flat)
        greedy_actions = q_values.argmax(dim=-1)

        if self.cur_eps > 0.0:
            valid_mask = self.model.agent_q.valid_action_mask(obs_flat)
            rand_legal = torch.multinomial(valid_mask, num_samples=1).squeeze(-1)
            explore_mask = torch.rand(num_envs * num_agents, device=self.device) < self.cur_eps
            actions = torch.where(explore_mask, rand_legal, greedy_actions)
        else:
            actions = greedy_actions
        return actions.view(num_envs, num_agents)

    @torch.no_grad()
    def bootstrap_values(
        self,
        obs_batch: np.ndarray | torch.Tensor,
        alive_batch: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Ước lượng Double-Q bootstrap Q_target(s', argmax Q_online(s')) * alive_mask khi bị truncate."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_flat = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(
            num_envs * num_agents, *obs_batch.shape[2:]
        )
        best_actions = self.model.agent_q(obs_flat).argmax(dim=-1, keepdim=True)
        target_q = self.target.agent_q(obs_flat).gather(-1, best_actions).squeeze(-1)
        alive_mask = torch.as_tensor(alive_batch, dtype=torch.float32, device=self.device)
        return target_q.view(num_envs, num_agents) * alive_mask

    @torch.no_grad()
    def soft_update(self) -> None:
        tau = self.cfg.tau
        for tp, op in zip(self.target.parameters(), self.model.parameters()):
            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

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
        """Lấy phần tử bước kế tiếp (t+1, e) từ buffer hoặc từ `last_tensor` nếu đang ở cuối rollout."""
        next_idx = sel + num_envs
        from_buf = next_idx < total_steps
        out = flat_tensor[next_idx.clamp(max=total_steps - 1)].to(dev, non_blocking=non_blocking)
        if not bool(from_buf.all()):
            last_rows = ~from_buf
            env_idx = (sel[last_rows] % num_envs).to(last_tensor.device)
            out[last_rows.to(dev)] = last_tensor[env_idx].to(dev, non_blocking=non_blocking)
        return out

    def update(
        self,
        buffer: RolloutBuffer,
        last_obs: torch.Tensor,
        last_state: torch.Tensor,
        last_alive: torch.Tensor,
        deadline: float | None = None,
    ) -> dict:
        t_filled = buffer.step
        if t_filled == 0:
            return {"loss": 0.0, "qmix_loss": 0.0, "ind_loss": 0.0}

        self.model.train()
        num_envs = buffer.E
        num_agents = buffer.N
        total_steps = t_filled * num_envs
        dev = self.device
        non_blocking = dev != buffer.device

        obs_flat = buffer.obs[:t_filled].reshape(total_steps, num_agents, *buffer.obs_shape)
        state_flat = buffer.state[:t_filled].reshape(total_steps, *buffer.state_shape)
        act_flat = buffer.actions[:t_filled].reshape(total_steps, num_agents)
        rew_flat = buffer.rewards[:t_filled].reshape(total_steps, num_agents)
        mask_flat = buffer.masks[:t_filled].reshape(total_steps, num_agents)
        done_flat = buffer.dones[:t_filled].reshape(total_steps, num_agents)

        last_obs_t = torch.as_tensor(last_obs, dtype=torch.float32)
        last_state_t = torch.as_tensor(last_state, dtype=torch.float32)
        last_alive_t = torch.as_tensor(last_alive, dtype=torch.float32)

        total_loss = total_qmix = total_ind = 0.0
        updates = 0

        for _ in range(self.cfg.epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            perm = torch.randperm(total_steps, device=buffer.device)
            for start in range(0, total_steps, self.cfg.minibatch_size):
                if deadline is not None and time.monotonic() + 1.0 >= deadline:
                    break
                sel = perm[start : start + self.cfg.minibatch_size]

                ob = obs_flat[sel].to(dev, non_blocking=non_blocking)
                s15_b = state_flat[sel].to(dev, non_blocking=non_blocking)
                ac_b = act_flat[sel].to(dev, non_blocking=non_blocking)
                r_ind_b = rew_flat[sel].to(dev, non_blocking=non_blocking)
                m_b = mask_flat[sel].to(dev, non_blocking=non_blocking)
                d_ind_b = done_flat[sel].to(dev, non_blocking=non_blocking)

                nob = self._gather_next(obs_flat, last_obs_t, sel, num_envs, total_steps, dev, non_blocking)
                ns15_b = self._gather_next(state_flat, last_state_t, sel, num_envs, total_steps, dev, non_blocking)
                nm_b = self._gather_next(mask_flat, last_alive_t, sel, num_envs, total_steps, dev, non_blocking)

                d_ep_b = (d_ind_b > 0.5).all(dim=-1).float()
                r_team_b = r_ind_b.sum(dim=-1) / m_b.sum(dim=-1).clamp(min=1.0)

                if self.cfg.use_vflip_aug and torch.rand((), device=dev).item() < 0.5:
                    ob = ob.flip(2)[:, self._vflip_slot_t]
                    nob = nob.flip(2)[:, self._vflip_slot_t]
                    s15_b = s15_b.flip(1)
                    ns15_b = ns15_b.flip(1)
                    ac_b = self._vflip_act_t[ac_b[:, self._vflip_slot_t]]
                    r_ind_b = r_ind_b[:, self._vflip_slot_t]
                    m_b = m_b[:, self._vflip_slot_t]
                    nm_b = nm_b[:, self._vflip_slot_t]
                    d_ind_b = d_ind_b[:, self._vflip_slot_t]

                bs = ob.shape[0]
                q_all = self.model.agent_q(ob.reshape(bs * num_agents, 13, 13, 7)).view(bs, num_agents, -1)
                chosen_q = q_all.gather(-1, ac_b.unsqueeze(-1)).squeeze(-1)
                q_tot = self.model.mixer(chosen_q, m_b, s15_b)

                with torch.no_grad():
                    next_online_q = self.model.agent_q(nob.reshape(bs * num_agents, 13, 13, 7)).view(bs, num_agents, -1)
                    next_best_a = next_online_q.argmax(dim=-1, keepdim=True)
                    next_target_q_all = self.target.agent_q(nob.reshape(bs * num_agents, 13, 13, 7)).view(bs, num_agents, -1)
                    next_target_q = next_target_q_all.gather(-1, next_best_a).squeeze(-1) * nm_b

                    target_q_tot = self.target.mixer(next_target_q, nm_b, ns15_b)
                    y_tot = r_team_b + self.cfg.gamma * (1.0 - d_ep_b) * target_q_tot
                    y_ind = r_ind_b + self.cfg.gamma * (1.0 - d_ind_b) * next_target_q

                loss_qmix = F.smooth_l1_loss(q_tot, y_tot)
                td_ind = F.smooth_l1_loss(chosen_q, y_ind, reduction="none") * m_b
                loss_ind = td_ind.sum() / m_b.sum().clamp(min=1.0)
                loss = loss_qmix + self.cfg.ind_td_coef * loss_ind

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                self.soft_update()

                total_loss += float(loss.item())
                total_qmix += float(loss_qmix.item())
                total_ind += float(loss_ind.item())
                updates += 1

        denom = max(1, updates)
        return {
            "loss": total_loss / denom,
            "qmix_loss": total_qmix / denom,
            "ind_loss": total_ind / denom,
        }
