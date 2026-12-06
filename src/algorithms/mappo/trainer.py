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
        """Trả về action, log-probability từ Actor và Value từ Critic (tính GlobalEncoder đúng 1 lần/env)."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(
            num_envs * num_agents, *obs_batch.shape[2:]
        )
        state_tensor = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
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
        """Trả về Value từ Critic (nhận state đã nén dạng `(E, H_s, W_s, 9)`)."""
        self.model.eval()
        num_envs, num_agents = obs_batch.shape[:2]
        obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(
            num_envs * num_agents, *obs_batch.shape[2:]
        )
        state_tensor = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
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
        total_kl = total_clip_frac = total_grad_norm = 0.0
        updates = 0

        # Thống kê phân bố rollout hợp lệ trước khi chạy PPO epochs (explained variance, advantage, action mix)
        t_filled = buffer.step
        explained_var = adv_mean = adv_std = 0.0
        move_pct = stay_pct = attack_pct = 0.0
        if t_filled > 0:
            with torch.no_grad():
                valid_mask = buffer.masks[:t_filled] > 0.5
                if bool(valid_mask.any()):
                    ret_v = buffer.returns[:t_filled][valid_mask]
                    val_v = buffer.values[:t_filled][valid_mask]
                    adv_v = buffer.advantages[:t_filled][valid_mask]
                    act_v = buffer.actions[:t_filled][valid_mask]

                    var_ret = ret_v.var(unbiased=False)
                    explained_var = float((1.0 - (ret_v - val_v).var(unbiased=False) / (var_ret + 1e-8)).item())
                    adv_mean = float(adv_v.mean().item())
                    adv_std = float(adv_v.std(unbiased=False).item())

                    is_stay = act_v == 6
                    is_attack = act_v >= 13
                    is_move = (~is_stay) & (~is_attack)
                    stay_pct = float(is_stay.float().mean().item() * 100.0)
                    attack_pct = float(is_attack.float().mean().item() * 100.0)
                    move_pct = float(is_move.float().mean().item() * 100.0)

        for _ in range(self.cfg.epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            for mb_obs, mb_state, mb_state_idx, mb_act, mb_old_lp, mb_adv, mb_ret in buffer.iter_minibatches(
                self.cfg.minibatch_size, target_device=self.device, dedup_states=True
            ):
                logits, values = self.model(mb_obs, mb_state, state_indices=mb_state_idx)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)
                log_ratio = new_lp - mb_old_lp
                ratio = log_ratio.exp()

                pg_loss = -torch.minimum(
                    ratio * mb_adv,
                    ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv,
                ).mean()
                vf_loss = F.smooth_l1_loss(values, mb_ret)
                entropy = dist.entropy().mean()
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cur_ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm).item())
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean()

                total_loss += float(loss.item())
                total_pg += float(pg_loss.item())
                total_vf += float(vf_loss.item())
                total_ent += float(entropy.item())
                total_kl += float(approx_kl.item())
                total_clip_frac += float(clip_frac.item())
                total_grad_norm += grad_norm
                updates += 1

        denom = max(1, updates)
        return {
            "loss": total_loss / denom,
            "actor_loss": total_pg / denom,
            "critic_loss": total_vf / denom,
            "entropy": total_ent / denom,
            "approx_kl": total_kl / denom,
            "clip_fraction": total_clip_frac / denom,
            "grad_norm": total_grad_norm / denom,
            "explained_variance": explained_var,
            "adv_mean": adv_mean,
            "adv_std": adv_std,
            "move_pct": move_pct,
            "stay_pct": stay_pct,
            "attack_pct": attack_pct,
        }
