"""Bộ đệm Rollout Chuỗi Ngắn Không Replay Buffer (`PQNRolloutBuffer`) và Truy hồi ngược `Peng's Q(lambda)`
chuẩn bài báo `PQN_QMIX — ICLR 2025` (Gallici et al., ICLR 2025 Spotlight — `ADR-008`).
"""

from __future__ import annotations

import numpy as np
import torch

from src.common.utils import DEVICE


class PQNRolloutBuffer:
    """Lưu trữ đúng 1 rollout đồng bộ `T x E` (~56MB VRAM cho `T=64, E=4, N=81`),
    tính mục tiêu đa bước `Peng's Q(lambda)` và xóa sạch ngay sau 4 epochs cập nhật để không bao giờ bị nhiễu dữ liệu cũ.
    """

    def __init__(
        self,
        rollout_len: int = 64,
        num_envs: int = 4,
        n_agents: int = 81,
        obs_dtype: torch.dtype = torch.float16,
        device: torch.device = DEVICE,
    ):
        self.T = int(rollout_len)
        self.E = int(num_envs)
        self.N = int(n_agents)
        self.obs_dtype = obs_dtype
        self.dev = device
        self.step_ptr = 0

        self.obs = torch.zeros((self.T, self.E, self.N, 13, 13, 7), dtype=obs_dtype, device=device)
        self.state = torch.zeros((self.T, self.E, 45, 45, 7), dtype=obs_dtype, device=device)
        self.act = torch.zeros((self.T, self.E, self.N), dtype=torch.long, device=device)
        self.mask = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=device)
        self.r_ind = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=device)
        self.r_tot = torch.zeros((self.T, self.E), dtype=torch.float32, device=device)
        self.term_ind = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=device)
        self.ep_over = torch.zeros((self.T, self.E), dtype=torch.float32, device=device)
        self.hit_limit = torch.zeros((self.T, self.E), dtype=torch.float32, device=device)
        self.trunc_q_ind = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=device)
        self.trunc_q_tot = torch.zeros((self.T, self.E), dtype=torch.float32, device=device)

        self.g_ind = torch.zeros((self.T, self.E, self.N), dtype=torch.float32, device=device)
        self.g_tot = torch.zeros((self.T, self.E), dtype=torch.float32, device=device)

    def reset(self) -> None:
        self.step_ptr = 0
        self.trunc_q_ind.zero_()
        self.trunc_q_tot.zero_()

    def insert_step(
        self,
        t: int,
        obs_np: np.ndarray,
        st_np: np.ndarray,
        act_np: np.ndarray,
        mask_np: np.ndarray,
        r_ind_np: np.ndarray,
        r_tot_np: np.ndarray,
        term_ind_np: np.ndarray,
        ep_over_np: np.ndarray,
        hit_limit_np: np.ndarray,
        trunc_q_ind_t: torch.Tensor | None = None,
        trunc_q_tot_t: torch.Tensor | None = None,
    ) -> None:
        self.obs[t] = torch.as_tensor(obs_np, dtype=self.obs_dtype, device=self.dev)
        self.state[t] = torch.as_tensor(st_np, dtype=self.obs_dtype, device=self.dev)
        self.act[t] = torch.as_tensor(act_np, dtype=torch.long, device=self.dev)
        self.mask[t] = torch.as_tensor(mask_np, dtype=torch.float32, device=self.dev)
        self.r_ind[t] = torch.as_tensor(r_ind_np, dtype=torch.float32, device=self.dev)
        self.r_tot[t] = torch.as_tensor(r_tot_np, dtype=torch.float32, device=self.dev)
        self.term_ind[t] = torch.as_tensor(term_ind_np, dtype=torch.float32, device=self.dev)
        self.ep_over[t] = torch.as_tensor(ep_over_np, dtype=torch.float32, device=self.dev)
        self.hit_limit[t] = torch.as_tensor(hit_limit_np, dtype=torch.float32, device=self.dev)
        if trunc_q_ind_t is not None:
            self.trunc_q_ind[t] = trunc_q_ind_t
        if trunc_q_tot_t is not None:
            self.trunc_q_tot[t] = trunc_q_tot_t
        self.step_ptr = t + 1

    def compute_qlambda_targets(
        self,
        q_star_ind: torch.Tensor,
        q_star_tot: torch.Tensor,
        last_q_ind: torch.Tensor,
        last_q_tot: torch.Tensor,
        gamma: float,
        lam: float,
    ) -> None:
        """Tính truy hồi ngược `Peng's Q(lambda)` trên toàn bộ chuỗi `T` bước (0 rò rỉ qua điểm reset ván đấu)."""
        g_tot_next = last_q_tot.float()
        q_tot_next = last_q_tot.float()
        g_ind_next = last_q_ind.float()
        q_ind_next = last_q_ind.float()

        for t in range(self.T - 1, -1, -1):
            over_t = self.ep_over[t]
            hit_t = self.hit_limit[t]
            not_over = 1.0 - over_t

            boot_tot = not_over * ((1.0 - lam) * q_tot_next + lam * g_tot_next) + over_t * hit_t * self.trunc_q_tot[t]
            cur_g_tot = self.r_tot[t] + gamma * boot_tot
            self.g_tot[t] = cur_g_tot

            over_e = over_t.unsqueeze(-1)
            hit_e = hit_t.unsqueeze(-1)
            not_over_e = 1.0 - over_e
            alive_cont = 1.0 - self.term_ind[t]
            boot_ind = (
                not_over_e * alive_cont * ((1.0 - lam) * q_ind_next + lam * g_ind_next)
                + over_e * hit_e * self.trunc_q_ind[t]
            )
            cur_g_ind = (self.r_ind[t] + gamma * boot_ind) * self.mask[t]
            self.g_ind[t] = cur_g_ind

            g_tot_next = cur_g_tot
            q_tot_next = q_star_tot[t]
            g_ind_next = cur_g_ind
            q_ind_next = q_star_ind[t]

    def flattened_views(self):
        b = self.T * self.E
        return (
            self.obs.view(b, self.N, 13, 13, 7),
            self.state.view(b, 45, 45, 7),
            self.act.view(b, self.N),
            self.mask.view(b, self.N),
            self.g_ind.view(b, self.N),
            self.g_tot.view(b),
        )
