"""Bộ huấn luyện `Central-Critic Duplex Dueling QPLEX` (`QPLEXTrainer` — Wang et al., ICLR 2021) kèm `TwinLiteCentralCritic` và Polyak EMA (`ADR-007`)."""

from __future__ import annotations

import copy
import math

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.qplex.config import QPLEXConfig
from src.algorithms.qplex.net import QPLEXModel, VFLIP_ACTION_NP
from src.common.buffers.replay_buffer import NStepGPUReplayBuffer
from src.common.utils import DEVICE


class QPLEXTrainer:
    """Cập nhật `Central-Critic QPLEX v4` đối chứng 1-1 với `QMIXTrainer` (`qmix.v7`):
    - `TwinLiteCentralCritic` lấy `torch.minimum(n_qc1, n_qc2)` ước lượng không phóng đại mục tiêu `y_tot`.
    - `ActionAttentiveQPLEXMixer` đạt Complete-IGM thông qua phân rã lợi thế chú ý hành động nên tối ưu Huber TD đối xứng `w = 1.0`.
    - Duy trì `ema_q` (`beta = 0.999`) để tham gia giải đấu vòng tròn chọn Nhà vô địch cuối kỳ.
    """

    def __init__(self, model: QPLEXModel, cfg: QPLEXConfig, device: torch.device = DEVICE):
        self.cfg = cfg
        self.device = device
        self.use_amp = bool(cfg.use_amp and device.type == "cuda")
        self.obs_dtype = torch.float16 if self.use_amp else torch.float32

        self.online = model.to(device)
        self.target = copy.deepcopy(self.online).to(device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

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
        """Chọn hành động epsilon-greedy vector hóa hoàn toàn trên GPU (chỉ khám phá trên các hành động hợp lệ)."""
        num_envs = len(x_list)
        n_agents = x_list[0].shape[0]
        self.online.eval()
        eps = self.cur_eps if eps_override is None else float(eps_override)

        xo_t = torch.as_tensor(np.concatenate(x_list, axis=0), device=self.device, dtype=self.obs_dtype)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            q_flat, _, _, valid_flat = self.online.agent_q.forward_full(xo_t)

        q_view = q_flat.view(num_envs, n_agents, bz.N_ACTIONS)
        greedy_act = q_view.argmax(dim=-1)
        if eps <= 0.0:
            arr = greedy_act.cpu().numpy()
            return [arr[e].astype(np.int64) for e in range(num_envs)]

        valid_view = valid_flat.view(num_envs, n_agents, bz.N_ACTIONS)
        rand_scores = torch.rand_like(q_view) + valid_view * 2.0
        legal_rand_act = rand_scores.argmax(dim=-1)

        explore = torch.rand((num_envs, n_agents), device=self.device) < eps
        chosen = torch.where(explore, legal_rand_act, greedy_act).cpu().numpy()
        return [chosen[e].astype(np.int64) for e in range(num_envs)]

    def update_step(self, buf: NStepGPUReplayBuffer, rng: np.random.Generator) -> dict[str, float]:
        """Thực hiện 1 bước cập nhật `Central-Critic QPLEX` + `TwinLiteCentralCritic` + `Aux Individual TD`."""
        self.online.train()
        (
            b_o,
            b_s,
            b_a,
            b_rind,
            b_rtot,
            b_no,
            b_ns,
            b_m,
            b_nm,
            b_dind,
            b_dtot,
            b_gp,
        ) = buf.sample(self.cfg.batch_size, obs_dtype=self.obs_dtype)

        bsz, n_agents = b_o.shape[0], b_o.shape[1]
        if self.cfg.use_vflip_aug and rng.random() < 0.5:
            b_o = b_o.flip(2)
            b_no = b_no.flip(2)
            b_s = b_s.flip(1)
            b_ns = b_ns.flip(1)
            b_a = self.vflip_act_t[b_a]

        b_o_flat = b_o.reshape(bsz * n_agents, 13, 13, 7)
        b_no_flat = b_no.reshape(bsz * n_agents, 13, 13, 7)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            q_all, z_ctx, af_now, _ = self.online.agent_q.forward_full(b_o_flat)
            q_all = q_all.view(bsz, n_agents, bz.N_ACTIONS)
            z_ctx = z_ctx.view(bsz, n_agents, -1)
            af_now = af_now.view(bsz, n_agents, bz.N_ACTIONS, -1)
            chosen_q = q_all.gather(-1, b_a.unsqueeze(-1)).squeeze(-1)

            q_tot = self.online.mixer(chosen_q, q_all, b_a, b_m, b_s, z_ctx)
            qc1, qc2 = self.online.critic(z_ctx, af_now, b_a, b_m, b_s)

            with torch.no_grad():
                nq_online, _, _, _ = self.online.agent_q.forward_full(b_no_flat)
                next_best_a = nq_online.view(bsz, n_agents, bz.N_ACTIONS).argmax(dim=-1)

                nq_target_all, tz_ctx, taf_next, _ = self.target.agent_q.forward_full(b_no_flat)
                nq_target_all = nq_target_all.view(bsz, n_agents, bz.N_ACTIONS)
                tz_ctx = tz_ctx.view(bsz, n_agents, -1)
                taf_next = taf_next.view(bsz, n_agents, bz.N_ACTIONS, -1)
                nq_target_chosen = nq_target_all.gather(-1, next_best_a.unsqueeze(-1)).squeeze(-1)

                n_qc1, n_qc2 = self.target.critic(tz_ctx, taf_next, next_best_a, b_nm, b_ns)
                next_central_q = torch.minimum(n_qc1.float(), n_qc2.float())
                y_tot = b_rtot + b_gp * (1.0 - b_dtot) * next_central_q

        q_tot_f = q_tot.float()
        y_tot_f = y_tot.float().detach()

        loss_qplex = F.smooth_l1_loss(q_tot_f, y_tot_f, beta=1.0)
        loss_critic = 0.5 * (
            F.smooth_l1_loss(qc1.float(), y_tot_f, beta=1.0)
            + F.smooth_l1_loss(qc2.float(), y_tot_f, beta=1.0)
        )

        y_ind = b_rind + b_gp.unsqueeze(1) * (1.0 - b_dind) * (nq_target_chosen.float() * b_nm)
        td_ind = F.smooth_l1_loss(chosen_q.float(), y_ind, reduction="none", beta=1.0) * b_m
        loss_ind = td_ind.sum() / torch.clamp(b_m.sum(), min=1.0)

        loss = loss_qplex + self.cfg.central_td_coef * loss_critic + self.cur_ind_w * loss_ind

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
            tau = self.cfg.tau
            with torch.no_grad():
                for tp, op in zip(self.target.parameters(), self.online.parameters()):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

                if self.cur_frac >= self.cfg.ema_start_frac:
                    if self.ema_updates == 0:
                        self.ema_q.load_state_dict(self.online.agent_q.state_dict())
                    else:
                        b_ema = self.cfg.ema_beta
                        for ep, op in zip(self.ema_q.parameters(), self.online.agent_q.parameters()):
                            ep.data.mul_(b_ema).add_(op.data, alpha=1.0 - b_ema)
                    self.ema_updates += 1

        return {
            "loss": float(loss.item()),
            "qplex_loss": float(loss_qplex.item()),
            "critic_loss": float(loss_critic.item()),
            "ind_loss": float(loss_ind.item()),
        }
