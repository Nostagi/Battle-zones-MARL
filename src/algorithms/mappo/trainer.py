"""`RunningValueNorm` + `MAPPOTrainer`: suy luận rollout và cập nhật PPO-Clip cho Dual-Value MAPPO."""

from __future__ import annotations

import time

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.mappo.config import MAPPOConfig
from src.algorithms.mappo.net import MAPPOModel, move_hwc_to_chw
from src.common.buffers.rollout_buffer import DualRolloutBuffer
from src.common.utils import DEVICE


def _build_vflip_action_map(device: torch.device) -> torch.Tensor:
    """Bảng ánh xạ chỉ số hành động khi lật dọc đối xứng (`y -> H - 1 - y`, `dy -> -dy`)."""
    move_offsets = list(bz.env.MOVE_OFFSETS)
    attack_offsets = list(bz.env.ATTACK_OFFSETS)
    all_offsets = move_offsets + attack_offsets
    mapping = [
        (move_offsets if i < len(move_offsets) else attack_offsets).index((dx, -dy))
        + (0 if i < len(move_offsets) else len(move_offsets))
        for i, (dx, dy) in enumerate(all_offsets)
    ]
    return torch.tensor(mapping, dtype=torch.long, device=device)


class RunningValueNorm:
    """Chuẩn hóa mục tiêu Value bằng thống kê chạy Welford (running mean/var)."""

    def __init__(self, epsilon: float = 1e-5, device: torch.device = DEVICE):
        self.device = torch.device(device)
        self.epsilon = float(epsilon)
        self.mean = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.var = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        self.count = torch.tensor(self.epsilon, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.detach().float()
        batch_mean = flat.mean()
        batch_var = flat.var(unbiased=False)
        batch_count = float(flat.numel())
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * (batch_count / total)
        m2 = self.var * self.count + batch_var * batch_count + delta.square() * (self.count * batch_count / total)
        self.var = m2 / total
        self.count = total

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.sqrt() + self.epsilon)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.var.sqrt() + self.epsilon) + self.mean

    def state_dict(self) -> dict:
        return {"mean": self.mean.detach().cpu(), "var": self.var.detach().cpu(), "count": self.count.detach().cpu()}

    def load_state_dict(self, state: dict) -> None:
        self.mean = torch.as_tensor(state["mean"], dtype=torch.float32, device=self.device)
        self.var = torch.as_tensor(state["var"], dtype=torch.float32, device=self.device)
        self.count = torch.as_tensor(state["count"], dtype=torch.float32, device=self.device)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    if returns.numel() == 0:
        return 0.0
    var_ret = returns.var(unbiased=False)
    return float((1.0 - (returns - values).var(unbiased=False) / (var_ret + 1e-8)).item())


def _group_grad_norm(params: list[nn.Parameter]) -> float:
    """Tính L2 norm gradient của một nhóm tham số để chẩn đoán cân bằng `shared / actor / critic`."""
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = sum(float(g.square().sum().item()) for g in grads)
    return float(total_sq ** 0.5)


class MAPPOTrainer:
    """Quản lý suy luận rollout và tối ưu PPO-Clip với Dual-Value Critic, RunningValueNorm, LR/Ent schedule & VFlip."""

    def __init__(self, model: MAPPOModel, cfg: MAPPOConfig, device: torch.device = DEVICE):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            self.model.optimize_for_training()

        self.current_lr = float(cfg.lr_start)
        self.current_shared_lr = float(cfg.shared_lr)
        self.current_ent = float(cfg.ent_start)
        self.vnorm_self: RunningValueNorm | None = (
            RunningValueNorm(device=self.device) if cfg.use_value_norm else None
        )
        self.vnorm_team: RunningValueNorm | None = (
            RunningValueNorm(device=self.device) if cfg.use_value_norm else None
        )
        self._vflip_action = _build_vflip_action_map(self.device)

        pg_dict = self.model.parameter_groups()
        self._param_groups_map = pg_dict
        all_trainable = [p for p in self.model.parameters() if p.requires_grad]
        grouped = pg_dict["shared"] + pg_dict["actor"] + pg_dict["critic"]
        if len(grouped) != len(all_trainable) or len({p.data_ptr() for p in grouped}) != len(all_trainable):
            raise AssertionError("Phát hiện tham số trùng lặp hoặc bỏ sót khi chia nhóm optimizer.")

        param_groups: list[dict] = []
        self._base_lrs: list[float] = []
        for group_name, base_lr in (
            ("shared", float(cfg.shared_lr)),
            ("actor", float(cfg.lr_start)),
            ("critic", float(cfg.lr_start)),
        ):
            if pg_dict[group_name]:
                param_groups.append({"params": pg_dict[group_name], "lr": base_lr, "group_name": group_name})
                self._base_lrs.append(base_lr)

        self.optimizer = torch.optim.Adam(param_groups, eps=1e-5)

    def _apply_schedule(self, progress: float) -> None:
        """Giảm LR theo hệ số tương đối (giữ tỉ lệ shared/actor/critic) và giảm tuyến tính entropy."""
        t = min(1.0, max(0.0, float(progress)) / max(1e-8, float(self.cfg.schedule_frac)))
        scale = (float(self.cfg.lr_end) / max(1e-12, float(self.cfg.lr_start))) ** t
        self.current_lr = float(self.cfg.lr_start) * scale
        self.current_shared_lr = float(self.cfg.shared_lr) * scale
        self.current_ent = float(self.cfg.ent_start) + (float(self.cfg.ent_end) - float(self.cfg.ent_start)) * t
        for base_lr, pg in zip(self._base_lrs, self.optimizer.param_groups):
            pg["lr"] = base_lr * scale

    @torch.no_grad()
    def act_and_value(
        self,
        obs_hwc_batch: np.ndarray | torch.Tensor,
        state_hwc_batch: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chuyển sang channel-first, suy luận Actor + Dual Critic (đã giải chuẩn hóa Value) cho RolloutBuffer."""
        self.model.eval()
        obs_hwc = torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device)
        state_hwc = torch.as_tensor(state_hwc_batch, dtype=torch.float32, device=self.device)
        obs_chw = move_hwc_to_chw(obs_hwc)
        state_chw = move_hwc_to_chw(state_hwc)

        actions, log_probs, v_team_n, v_self_n, action_masks = self.model.act_and_value(obs_chw, state_chw)
        v_team = self.vnorm_team.denormalize(v_team_n) if self.vnorm_team is not None else v_team_n
        v_self = self.vnorm_self.denormalize(v_self_n) if self.vnorm_self is not None else v_self_n
        return obs_chw, state_chw, actions, log_probs, v_self, v_team, action_masks

    @torch.no_grad()
    def bootstrap_values(
        self,
        obs_hwc_batch: np.ndarray | torch.Tensor,
        alive_batch: np.ndarray | torch.Tensor,
        state_hwc_batch: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ước lượng `(V_self * alive_mask, V_team)` ở thang reward thật phục vụ truncation và cuối rollout."""
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))
        state_chw = move_hwc_to_chw(torch.as_tensor(state_hwc_batch, dtype=torch.float32, device=self.device))
        alive_mask = torch.as_tensor(alive_batch, dtype=torch.float32, device=self.device)
        v_team_n, v_self_n = self.model.get_values(obs_chw, state_chw)
        v_team = self.vnorm_team.denormalize(v_team_n) if self.vnorm_team is not None else v_team_n
        v_self = self.vnorm_self.denormalize(v_self_n) if self.vnorm_self is not None else v_self_n
        return v_self * alive_mask, v_team

    def update(
        self,
        buffer: DualRolloutBuffer,
        progress: float = 0.0,
        deadline: float | None = None,
    ) -> dict:
        self._apply_schedule(progress)
        self.model.train()

        total_loss = 0.0
        total_pg = 0.0
        total_vf = 0.0
        total_self_vf = 0.0
        total_team_vf = 0.0
        total_ent = 0.0
        total_kl = 0.0
        total_clip_frac = 0.0
        total_grad_norm = 0.0
        total_shared_gn = 0.0
        total_actor_gn = 0.0
        total_critic_gn = 0.0
        updates = 0
        epochs_run = 0

        t_filled = buffer.step
        self_ev = team_ev = 0.0
        move_pct = stay_pct = attack_pct = 0.0
        if t_filled > 0:
            with torch.no_grad():
                valid_mask = buffer.alive_masks[:t_filled] > 0.5
                team_ret_all = buffer.team_returns[:t_filled].reshape(-1)
                team_ev = _explained_variance(team_ret_all, buffer.team_values[:t_filled].reshape(-1))
                if self.vnorm_team is not None:
                    self.vnorm_team.update(team_ret_all.to(self.device))
                if bool(valid_mask.any()):
                    self_ret_valid = buffer.self_returns[:t_filled][valid_mask]
                    self_ev = _explained_variance(self_ret_valid, buffer.self_values[:t_filled][valid_mask])
                    if self.vnorm_self is not None:
                        self.vnorm_self.update(self_ret_valid.to(self.device))
                    act_v = buffer.actions[:t_filled][valid_mask]
                    stay_idx = int(self.model.action_masker.stay_index)
                    n_move = len(bz.env.MOVE_OFFSETS)
                    is_stay = act_v == stay_idx
                    is_attack = act_v >= n_move
                    is_move = (~is_stay) & (~is_attack)
                    stay_pct = float(is_stay.float().mean().item() * 100.0)
                    attack_pct = float(is_attack.float().mean().item() * 100.0)
                    move_pct = float(is_move.float().mean().item() * 100.0)

        for _epoch in range(self.cfg.epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            epoch_kl = 0.0
            n_mb = 0
            epochs_run += 1
            for mb in buffer.iter_minibatches(
                self.cfg.minibatch_steps,
                target_device=self.device,
                adv_clip=self.cfg.adv_clip,
            ):
                mb_obs, mb_state, mb_act, mb_act_mask, mb_old_lp, mb_adv, mb_ret_self, mb_ret_team, mb_alive = mb

                if self.cfg.use_vflip_aug and torch.rand(1).item() < 0.5:
                    mb_obs = mb_obs.flip(-2)
                    mb_state = mb_state.flip(-2)
                    mb_act = self._vflip_action[mb_act]
                    mb_act_mask = mb_act_mask[..., self._vflip_action]

                new_lp, entropy, v_team, v_self = self.model.evaluate_actions(
                    mb_obs,
                    mb_state,
                    mb_act,
                    action_mask=mb_act_mask,
                )

                log_ratio = (new_lp - mb_old_lp) * mb_alive
                ratio = log_ratio.exp()

                surr1 = ratio * mb_adv
                surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                pg_loss = -_masked_mean(torch.minimum(surr1, surr2), mb_alive)

                norm_ret_self = self.vnorm_self.normalize(mb_ret_self) if self.vnorm_self is not None else mb_ret_self
                norm_ret_team = self.vnorm_team.normalize(mb_ret_team) if self.vnorm_team is not None else mb_ret_team
                self_vf_loss = _masked_mean(
                    F.smooth_l1_loss(v_self, norm_ret_self, reduction="none"),
                    mb_alive,
                )
                team_vf_loss = F.smooth_l1_loss(v_team, norm_ret_team)
                ent_loss = _masked_mean(entropy, mb_alive)

                loss = (
                    pg_loss
                    + self.cfg.self_vf_coef * self_vf_loss
                    + self.cfg.team_vf_coef * team_vf_loss
                    - self.current_ent * ent_loss
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                shared_gn = _group_grad_norm(self._param_groups_map["shared"])
                actor_gn = _group_grad_norm(self._param_groups_map["actor"])
                critic_gn = _group_grad_norm(self._param_groups_map["critic"])
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = _masked_mean((ratio - 1.0) - log_ratio, mb_alive)
                    clip_frac = _masked_mean(((ratio - 1.0).abs() > self.cfg.clip_eps).float(), mb_alive)

                kl_val = float(approx_kl.item())
                total_loss += float(loss.item())
                total_pg += float(pg_loss.item())
                total_self_vf += float(self_vf_loss.item())
                total_team_vf += float(team_vf_loss.item())
                total_vf += float((self.cfg.self_vf_coef * self_vf_loss + self.cfg.team_vf_coef * team_vf_loss).item())
                total_ent += float(ent_loss.item())
                total_kl += kl_val
                total_clip_frac += float(clip_frac.item())
                total_grad_norm += float(grad_norm.item())
                total_shared_gn += shared_gn
                total_actor_gn += actor_gn
                total_critic_gn += critic_gn
                epoch_kl += kl_val
                n_mb += 1
                updates += 1

            # B1: KL-adaptive early stop cho PPO epoch
            if self.cfg.target_kl is not None and n_mb > 0 and (epoch_kl / n_mb) > 1.5 * float(self.cfg.target_kl):
                break

        denom = max(1, updates)
        return {
            "loss": total_loss / denom,
            "actor_loss": total_pg / denom,
            "critic_loss": total_vf / denom,
            "self_critic_loss": total_self_vf / denom,
            "team_critic_loss": total_team_vf / denom,
            "entropy": total_ent / denom,
            "approx_kl": total_kl / denom,
            "clip_fraction": total_clip_frac / denom,
            "grad_norm": total_grad_norm / denom,
            "grad_norm_shared": total_shared_gn / denom,
            "grad_norm_actor": total_actor_gn / denom,
            "grad_norm_critic": total_critic_gn / denom,
            "epochs_run": epochs_run,
            "self_explained_var": self_ev,
            "team_explained_var": team_ev,
            "move_pct": move_pct,
            "stay_pct": stay_pct,
            "attack_pct": attack_pct,
            "lr": float(self.current_lr),
            "shared_lr": float(self.current_shared_lr),
            "ent_coef": float(self.current_ent),
        }
