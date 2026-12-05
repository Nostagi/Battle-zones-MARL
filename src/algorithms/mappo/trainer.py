"""`MAPPOTrainer`: suy luận rollout + cập nhật PPO-Clip, hiện thực interface `ActorCriticTrainer`."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.mappo.config import MAPPOConfig
from src.algorithms.mappo.net import MAPPO
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.utils import DEVICE


class MAPPOTrainer:
    """Quản lý suy luận rollout và thực hiện cập nhật PPO-Clip cho MAPPO."""

    def __init__(self, model: MAPPO, cfg: MAPPOConfig, device: torch.device = DEVICE):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.cur_ent_coef = cfg.ent_coef
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)

    def set_schedule(self, progress: float) -> None:
        p = float(min(1.0, max(0.0, progress)))
        if self.cfg.lr_end is not None:
            lr_now = self.cfg.lr + (self.cfg.lr_end - self.cfg.lr) * p
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now
        if self.cfg.ent_end is not None:
            self.cur_ent_coef = self.cfg.ent_coef + (self.cfg.ent_end - self.cfg.ent_coef) * p

    @torch.no_grad()
    def act_and_value(self, obs_batch: np.ndarray, state_batch: np.ndarray):
        """Trả về action, log-probability từ Actor và Value từ Critic (nhận state đã pooled)."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(
            num_envs * num_agents, *obs_batch.shape[2:]
        )
        state_tensor = (
            torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
            .unsqueeze(1)
            .expand(num_envs, num_agents, *state_batch.shape[1:])
            .reshape(num_envs * num_agents, *state_batch.shape[1:])
        )
        logits, values = self.model(obs_tensor, state_tensor)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return (
            actions.view(num_envs, num_agents),
            log_probs.view(num_envs, num_agents),
            values.view(num_envs, num_agents),
        )

    @torch.no_grad()
    def evaluate_values(self, obs_batch: np.ndarray, state_batch: np.ndarray) -> torch.Tensor:
        """Trả về Value từ Critic (nhận state đã pooled)."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(
            num_envs * num_agents, *obs_batch.shape[2:]
        )
        state_tensor = (
            torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
            .unsqueeze(1)
            .expand(num_envs, num_agents, *state_batch.shape[1:])
            .reshape(num_envs * num_agents, *state_batch.shape[1:])
        )
        return self.model.critic(obs_tensor, state_tensor).view(num_envs, num_agents)

    @torch.no_grad()
    def bootstrap_values(
        self,
        obs_batch: np.ndarray,
        alive_batch: np.ndarray,
        state_batch: np.ndarray,
    ) -> torch.Tensor:
        """Ước lượng V(s') * alive_mask dùng chung cho cả truncation (Pha 1) và cuối rollout (Pha 2)."""
        values = self.evaluate_values(obs_batch, state_batch)
        alive_mask = torch.as_tensor(alive_batch, dtype=torch.float32, device=self.device)
        return values * alive_mask

    def update(self, buffer: RolloutBuffer, deadline: float | None = None) -> dict:
        self.model.train()
        total_loss = total_pg = total_vf = total_ent = 0.0
        updates = 0

        for _ in range(self.cfg.epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            for mb_obs, mb_state, mb_act, mb_old_lp, mb_adv, mb_ret in buffer.iter_minibatches(
                self.cfg.minibatch_size, target_device=self.device
            ):
                logits, values = self.model(mb_obs, mb_state)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(mb_act) - mb_old_lp).exp()

                pg_loss = -torch.minimum(
                    ratio * mb_adv,
                    ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv,
                ).mean()
                vf_loss = F.smooth_l1_loss(values, mb_ret)
                entropy = dist.entropy().mean()
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cur_ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                total_loss += float(loss.item())
                total_pg += float(pg_loss.item())
                total_vf += float(vf_loss.item())
                total_ent += float(entropy.item())
                updates += 1

        denom = max(1, updates)
        return {
            "loss": total_loss / denom,
            "actor_loss": total_pg / denom,
            "critic_loss": total_vf / denom,
            "entropy": total_ent / denom,
        }
