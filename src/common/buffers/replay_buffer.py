"""Bộ đệm phát lại trên VRAM (`NStepGPUReplayBuffer`) và Bộ tích lũy bước (`NStepAccumulator` — `ADR-007`)."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from src.common.utils import DEVICE


class NStepGPUReplayBuffer:
    """Lưu trữ trực tiếp các chuyển trạng thái trên VRAM GPU (dung lượng 8,000 bước ~3.4GB VRAM cho Dual-Team Replay),
    loại bỏ hoàn toàn nghẽn cổ chai copy qua PCIe CPU -> GPU ở mỗi bước cập nhật.
    """

    def __init__(self, capacity: int = 8000, n_agents: int = 81):
        vram = torch.cuda.get_device_properties(0).total_memory if DEVICE.type == "cuda" else 0
        use_gpu = (DEVICE.type == "cuda") and (vram >= 6 * 1024**3)
        self.dev = DEVICE if use_gpu else torch.device("cpu")
        if not use_gpu:
            capacity = min(capacity, 3000)
        elif vram < 10 * 1024**3:
            capacity = min(capacity, 5000)

        self.cap = int(capacity)
        self.n_agents = int(n_agents)
        self.ptr = 0
        self.size = 0

        self.obs = torch.zeros((self.cap, n_agents, 13, 13, 7), dtype=torch.float16, device=self.dev)
        self.next_obs = torch.zeros((self.cap, n_agents, 13, 13, 7), dtype=torch.float16, device=self.dev)
        self.state = torch.zeros((self.cap, 45, 45, 7), dtype=torch.float16, device=self.dev)
        self.next_state = torch.zeros((self.cap, 45, 45, 7), dtype=torch.float16, device=self.dev)
        self.act = torch.zeros((self.cap, n_agents), dtype=torch.uint8, device=self.dev)
        self.rew_ind = torch.zeros((self.cap, n_agents), dtype=torch.float32, device=self.dev)
        self.rew_tot = torch.zeros((self.cap,), dtype=torch.float32, device=self.dev)
        self.mask = torch.zeros((self.cap, n_agents), dtype=torch.float32, device=self.dev)
        self.next_mask = torch.zeros((self.cap, n_agents), dtype=torch.float32, device=self.dev)
        self.done_ind = torch.zeros((self.cap, n_agents), dtype=torch.float32, device=self.dev)
        self.done_tot = torch.zeros((self.cap,), dtype=torch.float32, device=self.dev)
        self.gamma_pow = torch.zeros((self.cap,), dtype=torch.float32, device=self.dev)

    def add(
        self,
        obs: np.ndarray,
        st: np.ndarray,
        act: np.ndarray,
        r_ind: np.ndarray,
        r_tot: float,
        n_obs: np.ndarray,
        n_st: np.ndarray,
        mask: np.ndarray,
        n_mask: np.ndarray,
        d_ind: np.ndarray,
        d_tot: float,
        g_pow: float,
    ) -> None:
        i = self.ptr
        self.obs[i] = torch.as_tensor(obs, dtype=torch.float16, device=self.dev)
        self.next_obs[i] = torch.as_tensor(n_obs, dtype=torch.float16, device=self.dev)
        self.state[i] = torch.as_tensor(st, dtype=torch.float16, device=self.dev)
        self.next_state[i] = torch.as_tensor(n_st, dtype=torch.float16, device=self.dev)
        self.act[i] = torch.as_tensor(act, dtype=torch.uint8, device=self.dev)
        self.rew_ind[i] = torch.as_tensor(r_ind, dtype=torch.float32, device=self.dev)
        self.rew_tot[i] = float(r_tot)
        self.mask[i] = torch.as_tensor(mask, dtype=torch.float32, device=self.dev)
        self.next_mask[i] = torch.as_tensor(n_mask, dtype=torch.float32, device=self.dev)
        self.done_ind[i] = torch.as_tensor(d_ind, dtype=torch.float32, device=self.dev)
        self.done_tot[i] = float(d_tot)
        self.gamma_pow[i] = float(g_pow)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, obs_dtype: torch.dtype = torch.float16):
        idx = torch.randint(0, self.size, (batch_size,), device=self.dev)
        return (
            self.obs[idx].to(DEVICE, dtype=obs_dtype),
            self.state[idx].to(DEVICE, dtype=obs_dtype),
            self.act[idx].to(DEVICE, dtype=torch.long),
            self.rew_ind[idx].to(DEVICE),
            self.rew_tot[idx].to(DEVICE),
            self.next_obs[idx].to(DEVICE, dtype=obs_dtype),
            self.next_state[idx].to(DEVICE, dtype=obs_dtype),
            self.mask[idx].to(DEVICE),
            self.next_mask[idx].to(DEVICE),
            self.done_ind[idx].to(DEVICE),
            self.done_tot[idx].to(DEVICE),
            self.gamma_pow[idx].to(DEVICE),
        )


class NStepAccumulator:
    """Bộ đẩy chuyển trạng thái (`n_step = 1` chuẩn Off-Policy Q-Learning không chệch;
    bảo toàn Truncation Bootstrapping khi chạm mốc giới hạn 500 bước).
    """

    def __init__(self, n_step: int, gamma: float):
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.q = deque(maxlen=self.n_step)

    def clear(self) -> None:
        self.q.clear()

    def push_and_flush(self, transition: dict, replay_buf: NStepGPUReplayBuffer, episode_finished: bool) -> None:
        self.q.append(transition)
        while self.q and (episode_finished or len(self.q) >= self.n_step):
            length = len(self.q)
            first, last = self.q[0], self.q[-1]
            r_ind_acc = np.zeros_like(first["r_ind"])
            r_tot_acc = 0.0
            alive_chain = np.ones_like(first["r_ind"])
            done_ind = np.zeros_like(first["r_ind"])

            for k, step_item in enumerate(self.q):
                gk = self.gamma**k
                r_ind_acc += gk * step_item["r_ind"] * alive_chain
                r_tot_acc += gk * step_item["r_tot"]
                alive_chain *= 1.0 - step_item["term"]
                done_ind = np.maximum(done_ind, step_item["term"])

            true_term = bool(last.get("true_terminal", last.get("ep_over", False)))
            done_tot = 1.0 if true_term else 0.0
            if true_term:
                done_ind = np.ones_like(done_ind)

            replay_buf.add(
                first["x"],
                first["st"],
                first["act"],
                r_ind_acc,
                r_tot_acc,
                last["nx"],
                last["nst"],
                first["m"],
                last["nm"],
                done_ind,
                done_tot,
                self.gamma**length,
            )
            self.q.popleft()
