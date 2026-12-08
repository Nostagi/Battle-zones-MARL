"""Bộ huấn luyện `PQN_QMIX — ICLR 2025` (`PQNQMIXTrainer` — Gallici et al., ICLR 2025 Spotlight, `ADR-008`)."""

from __future__ import annotations

import copy
import math

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.pqn_qmix.config import PQNQMIXConfig
from src.algorithms.pqn_qmix.net import PQNQMIXModel, VFLIP_ACTION_NP
from src.algorithms.pqn_qmix.rollout import PQNRolloutBuffer
from src.common.utils import DEVICE


class PQNQMIXTrainer:
    """Cập nhật Value-Based `PQN_QMIX` không dùng Replay Buffer:
    1. Đánh giá tham lam `Q*(s_t)` trên toàn bộ rollout bằng mạng `online` đã chuẩn hóa `LayerNorm` (chế độ `eval()`, `no_grad()`).
    2. Truy hồi ngược mục tiêu đa bước `Peng's Q(lambda)` (`lambda = 0.70`) truyền tức thì công trạng hạ gục qua 64 bước.
    3. Tối ưu `4 epochs x 4 minibatches` kèm lật dọc trục Y đối xứng và tích lũy `ema_q` (`beta = 0.995`).
    """

    def __init__(self, model: PQNQMIXModel, cfg: PQNQMIXConfig, device: torch.device = DEVICE):
        self.cfg = cfg
        self.device = device
        self.use_amp = bool(cfg.use_amp and device.type == "cuda")
        self.obs_dtype = torch.float16 if self.use_amp else torch.float32

        self.online = model.to(device)
        self.ema_q = copy.deepcopy(self.online.agent_q).to(device).eval()
        for p in self.ema_q.parameters():
            p.requires_grad_(False)
        self.ema_updates = 0

        agent_params, mixer_decay, mixer_nodecay = [], [], []
        for name, param in self.online.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("agent_q."):
                agent_params.append(param)
            elif param.ndim >= 2:
                mixer_decay.append(param)
            else:
                mixer_nodecay.append(param)
        param_groups = [
            {"params": agent_params, "weight_decay": 0.0},
            {"params": mixer_decay, "weight_decay": cfg.mixer_weight_decay},
            {"params": mixer_nodecay, "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr_start, eps=1e-5)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.vflip_act_t = torch.as_tensor(VFLIP_ACTION_NP, dtype=torch.long, device=device)

        self.cur_frac = 0.0
        self.cur_eps = cfg.eps_start
        self.cur_ind_w = cfg.ind_td_start
        self.updates = 0

    def set_schedule(self, frac: float) -> None:
        f = float(min(1.0, max(0.0, frac)))
        self.cur_frac = f
        eps_f = min(1.0, f / max(1e-6, self.cfg.eps_decay_frac))
        self.cur_eps = self.cfg.eps_start + eps_f * (self.cfg.eps_end - self.cfg.eps_start)
        self.cur_ind_w = self.cfg.ind_td_start + f * (self.cfg.ind_td_end - self.cfg.ind_td_start)
        cur_lr = self.cfg.lr_end + 0.5 * (self.cfg.lr_start - self.cfg.lr_end) * (1.0 + math.cos(math.pi * f))
        for pg in self.optimizer.param_groups:
            pg["lr"] = cur_lr

    @torch.inference_mode()
    def select_actions(self, x_list: list[np.ndarray], eps_override: float | None = None) -> list[np.ndarray]:
        """Chọn hành động epsilon-greedy đa mức khám phá trên các môi trường song song (chỉ chọn hành động hợp lệ)."""
        num_envs = len(x_list)
        n_agents = x_list[0].shape[0]
        self.online.eval()

        xo_t = torch.as_tensor(np.concatenate(x_list, axis=0), device=self.device, dtype=self.obs_dtype)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            q_flat, _, valid_flat = self.online.agent_q.forward_full(xo_t)

        q_view = q_flat.view(num_envs, n_agents, bz.N_ACTIONS)
        greedy_act = q_view.argmax(dim=-1)
        base_eps = self.cur_eps if eps_override is None else float(eps_override)
        if base_eps <= 0.0:
            arr = greedy_act.cpu().numpy()
            return [arr[e].astype(np.int64) for e in range(num_envs)]

        valid_view = valid_flat.view(num_envs, n_agents, bz.N_ACTIONS)
        rand_scores = torch.rand_like(q_view) + valid_view * 2.0
        legal_rand_act = rand_scores.argmax(dim=-1)

        if eps_override is None and num_envs >= 4:
            scales = torch.tensor([0.5, 0.85, 1.15, 1.45][:num_envs], dtype=torch.float32, device=self.device).view(num_envs, 1)
            eps_mat = (base_eps * scales).clamp(min=0.01, max=0.75)
        else:
            eps_mat = base_eps

        explore = torch.rand((num_envs, n_agents), device=self.device) < eps_mat
        chosen = torch.where(explore, legal_rand_act, greedy_act).cpu().numpy()
        return [chosen[e].astype(np.int64) for e in range(num_envs)]

    @torch.inference_mode()
    def eval_greedy_values(
        self,
        obs_batch: np.ndarray | torch.Tensor,
        mask_batch: np.ndarray | torch.Tensor,
        state_batch: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tính `(q_star_ind, q_star_tot)` tham lam cho bước cuối rollout hoặc bước chạm trần 500 chu kỳ."""
        self.online.eval()
        o_t = torch.as_tensor(obs_batch, dtype=self.obs_dtype, device=self.device)
        m_t = torch.as_tensor(mask_batch, dtype=torch.float32, device=self.device)
        s_t = torch.as_tensor(state_batch, dtype=self.obs_dtype, device=self.device)
        bsz, n_agents = m_t.shape
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            q_all, z_ctx, _ = self.online.agent_q.forward_full(o_t.reshape(bsz * n_agents, 13, 13, 7))
            q_max = q_all.view(bsz, n_agents, bz.N_ACTIONS).float().max(dim=-1).values * m_t
            q_tot = self.online.mixer(q_max, m_t, s_t, z_ctx.view(bsz, n_agents, -1)).float()
        return q_max, q_tot

    def update_rollout(
        self,
        rollout: PQNRolloutBuffer,
        last_obs: np.ndarray,
        last_mask: np.ndarray,
        last_state: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """Tính nhãn `Q(lambda)` trên toàn rollout rồi tối ưu `pqn_epochs x num_minibatches` bước SGD."""
        t_len, n_envs, n_agents = rollout.T, rollout.E, rollout.N
        b_total = t_len * n_envs

        # 1. Tính Q*(s_t) tham lam cố định trước khi bước vào vòng lặp epoch
        self.online.eval()
        with torch.no_grad():
            last_q_ind, last_q_tot = self.eval_greedy_values(last_obs, last_mask, last_state)
            q_star_ind = torch.zeros((b_total, n_agents), dtype=torch.float32, device=self.device)
            q_star_tot = torch.zeros((b_total,), dtype=torch.float32, device=self.device)
            flat_o = rollout.obs.view(b_total, n_agents, 13, 13, 7)
            flat_m = rollout.mask.view(b_total, n_agents)
            flat_s = rollout.state.view(b_total, 45, 45, 7)

            chunk = 64
            for st_i in range(0, b_total, chunk):
                ed_i = min(b_total, st_i + chunk)
                csz = ed_i - st_i
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    qa, zc, _ = self.online.agent_q.forward_full(flat_o[st_i:ed_i].reshape(csz * n_agents, 13, 13, 7))
                    qm = qa.view(csz, n_agents, bz.N_ACTIONS).float().max(dim=-1).values * flat_m[st_i:ed_i]
                    qt = self.online.mixer(qm, flat_m[st_i:ed_i], flat_s[st_i:ed_i], zc.view(csz, n_agents, -1)).float()
                q_star_ind[st_i:ed_i] = qm
                q_star_tot[st_i:ed_i] = qt

            rollout.compute_qlambda_targets(
                q_star_ind.view(t_len, n_envs, n_agents),
                q_star_tot.view(t_len, n_envs),
                last_q_ind,
                last_q_tot,
                gamma=self.cfg.gamma,
                lam=self.cfg.q_lambda,
            )

        # 2. Tối ưu hóa đa kỷ nguyên trên minibatch lớn (chuẩn PQN ICLR 2025)
        self.online.train()
        all_o, all_s, all_a, all_m, all_gind, all_gtot = rollout.flattened_views()
        mb_size = max(8, b_total // max(1, self.cfg.num_minibatches))

        tot_loss = tot_qmix = tot_ind = 0.0
        n_steps = 0

        for _ in range(self.cfg.pqn_epochs):
            perm = torch.as_tensor(rng.permutation(b_total), dtype=torch.long, device=self.device)
            for start_i in range(0, b_total, mb_size):
                mb_idx = perm[start_i : start_i + mb_size]
                bsz = int(mb_idx.shape[0])
                if bsz == 0:
                    continue

                b_o = all_o[mb_idx]
                b_s = all_s[mb_idx]
                b_a = all_a[mb_idx]
                b_m = all_m[mb_idx]
                b_gind = all_gind[mb_idx]
                b_gtot = all_gtot[mb_idx]

                if self.cfg.use_vflip_aug and rng.random() < 0.5:
                    b_o = b_o.flip(2)
                    b_s = b_s.flip(1)
                    b_a = self.vflip_act_t[b_a]

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    q_all, z_ctx, _ = self.online.agent_q.forward_full(b_o.reshape(bsz * n_agents, 13, 13, 7))
                    q_all = q_all.view(bsz, n_agents, bz.N_ACTIONS)
                    z_ctx = z_ctx.view(bsz, n_agents, -1)
                    chosen_q = q_all.gather(-1, b_a.unsqueeze(-1)).squeeze(-1)
                    q_tot = self.online.mixer(chosen_q, b_m, b_s, z_ctx)

                q_tot_f = q_tot.float()
                y_tot_f = b_gtot.detach()
                w_ow = torch.where(q_tot_f.detach() < y_tot_f, 1.0, self.cfg.ow_alpha)
                loss_qmix = (w_ow * F.smooth_l1_loss(q_tot_f, y_tot_f, reduction="none", beta=1.0)).mean()

                td_ind = F.smooth_l1_loss(chosen_q.float(), b_gind.detach(), reduction="none", beta=1.0) * b_m
                loss_ind = td_ind.sum() / torch.clamp(b_m.sum(), min=1.0)
                loss = loss_qmix + self.cur_ind_w * loss_ind

                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.max_grad_norm)
                old_scale = self.scaler.get_scale() if self.use_amp else 1.0
                self.scaler.step(self.optimizer)
                self.scaler.update()

                step_ok = (not self.use_amp) or (self.scaler.get_scale() >= old_scale)
                if step_ok:
                    self.updates += 1
                    if self.cur_frac >= self.cfg.ema_start_frac:
                        if self.ema_updates == 0:
                            self.ema_q.load_state_dict(self.online.agent_q.state_dict())
                        else:
                            b_ema = self.cfg.ema_beta
                            with torch.no_grad():
                                for ep, op in zip(self.ema_q.parameters(), self.online.agent_q.parameters()):
                                    ep.data.mul_(b_ema).add_(op.data, alpha=1.0 - b_ema)
                        self.ema_updates += 1

                tot_loss += float(loss.item())
                tot_qmix += float(loss_qmix.item())
                tot_ind += float(loss_ind.item())
                n_steps += 1

        denom = float(max(1, n_steps))
        return {
            "loss": tot_loss / denom,
            "pqn_loss": tot_qmix / denom,
            "ind_loss": tot_ind / denom,
        }
