"""`QMIXTrainer`: suy luận epsilon-greedy hợp lệ + cập nhật Double QMIX trên giao diện `BaseBuffer`."""

from __future__ import annotations

import copy
import time

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.qmix.config import QMIXConfig
from src.algorithms.qmix.net import QMIXBundle, VFLIP_ACTION, VFLIP_SLOT_PERM
from src.common.buffers.base import BaseBuffer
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
        """Chọn hành động epsilon-greedy trên toàn 21 hành động cho (E, N) tác tử."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        obs_flat = obs_t.reshape(num_envs * num_agents, *obs_batch.shape[2:])

        q_values = self.model.agent_q(obs_flat)
        greedy_actions = q_values.argmax(dim=-1)

        if self.cur_eps > 0.0:
            rand_actions = torch.randint(0, bz.N_ACTIONS, (num_envs * num_agents,), device=self.device)
            explore_mask = torch.rand(num_envs * num_agents, device=self.device) < self.cur_eps
            actions = torch.where(explore_mask, rand_actions, greedy_actions)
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

    def update(
        self,
        buffer: BaseBuffer,
        last_obs: torch.Tensor | None = None,
        last_state: torch.Tensor | None = None,
        last_alive: torch.Tensor | None = None,
        deadline: float | None = None,
    ) -> dict:
        if len(buffer) == 0:
            return {"loss": 0.0, "qmix_loss": 0.0, "ind_loss": 0.0}

        self.model.train()
        num_agents = buffer.N
        dev = self.device

        total_loss = total_qmix = total_ind = 0.0
        updates = 0

        for _ in range(self.cfg.epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            for ob, s15_b, ac_b, r_ind_b, m_b, d_ind_b, nob, ns15_b, nm_b in buffer.iter_transition_minibatches(
                self.cfg.minibatch_size,
                last_obs=last_obs,
                last_state=last_state,
                last_alive=last_alive,
                target_device=dev,
            ):
                if deadline is not None and time.monotonic() + 1.0 >= deadline:
                    break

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
