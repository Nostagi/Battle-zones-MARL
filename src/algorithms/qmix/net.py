"""Kiến trúc mạng QMIX (`AgentQ` gốc từ value-based-baseline, `QToLogits`, `MaskedQMIXMixer`, `QMIXBundle`) và `save_policy`."""

from __future__ import annotations

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.utils import DEVICE

ALG_NAME = "qmix"
ALG_FAMILY = "value-based"

# Phép lật dọc đối xứng (Vertical Flip: y -> 12 - y, dy -> -dy) và hoán vị slot cho augmentation
MOVE_OFFSETS = list(bz.env.MOVE_OFFSETS)
ATTACK_OFFSETS = list(bz.env.ATTACK_OFFSETS)
ALL_OFFSETS = MOVE_OFFSETS + ATTACK_OFFSETS

VFLIP_ACTION = np.array(
    [
        (MOVE_OFFSETS if i < 13 else ATTACK_OFFSETS).index((dx, -dy)) + (0 if i < 13 else 13)
        for i, (dx, dy) in enumerate(ALL_OFFSETS)
    ],
    dtype=np.int64,
)
VFLIP_SLOT_PERM = np.arange(81, dtype=np.int64).reshape(9, 9)[:, ::-1].reshape(-1)


class AgentQ(nn.Module):
    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, 32, 3),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 9 * 9, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bz.N_ACTIONS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.permute(0, 3, 1, 2).contiguous())


class QToLogits(nn.Module):
    """Convert greedy Q action to logits for official Categorical policy wrapper.
    Use near-deterministic logits instead of treating unscaled Q-values as probabilities.
    """

    def __init__(self, q_network: nn.Module, greedy_logit: float = 25.0):
        super().__init__()
        self.q = q_network
        self.greedy_logit = float(greedy_logit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q_values = self.q(obs)
        greedy_action = q_values.argmax(dim=-1)
        return F.one_hot(greedy_action, num_classes=q_values.shape[-1]).float() * self.greedy_logit


class MaskedQMIXMixer(nn.Module):
    """Mạng trộn QMIX đơn điệu cho N=81 tác tử có mặt nạ sinh tồn."""

    def __init__(self, n_agents: int = 81, mix_dim: int = 16, state_dim: int = 64, state_channels: int = 9):
        super().__init__()
        self.n_agents = n_agents
        self.mix_dim = mix_dim
        self.state_cnn = nn.Sequential(
            nn.Conv2d(state_channels, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.state_fc = nn.Sequential(
            nn.Linear(32 * 4 * 4 + 6, state_dim),
            nn.SiLU(),
        )
        self.hyper_w1 = nn.Linear(state_dim, n_agents * mix_dim)
        self.hyper_b1 = nn.Linear(state_dim, mix_dim)
        self.hyper_w2 = nn.Linear(state_dim, mix_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, mix_dim),
            nn.SiLU(),
            nn.Linear(mix_dim, 1),
        )

    def _compute_gvec(self, s15: torch.Tensor) -> torch.Tensor:
        """Khôi phục vector thống kê 6 chiều từ state đã mean-pool 3x3 (45x45 -> 15x15)."""
        scale = 9.0 / float(self.n_agents)
        red_alive = s15[..., 1].sum(dim=(1, 2)) * scale
        blue_alive = s15[..., 3].sum(dim=(1, 2)) * scale
        red_hp = s15[..., 2].sum(dim=(1, 2)) * scale
        blue_hp = s15[..., 4].sum(dim=(1, 2)) * scale
        return torch.stack(
            [red_alive, blue_alive, red_hp, blue_hp, red_alive - blue_alive, red_hp - blue_hp],
            dim=-1,
        )

    def forward(
        self,
        agent_qs: torch.Tensor,
        alive_mask: torch.Tensor,
        s15: torch.Tensor,
        gvec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = agent_qs.shape[0]
        if gvec is None:
            gvec = self._compute_gvec(s15)

        s_feat = self.state_cnn(s15.permute(0, 3, 1, 2).contiguous())
        s_emb = self.state_fc(torch.cat([s_feat, gvec], dim=-1))

        alive_cnt = alive_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        q_masked = (agent_qs * alive_mask) / alive_cnt

        w1 = F.softplus(self.hyper_w1(s_emb)).view(b, self.n_agents, self.mix_dim)
        b1 = self.hyper_b1(s_emb).view(b, 1, self.mix_dim)
        hidden = F.elu(torch.bmm(q_masked.unsqueeze(1), w1) + b1)

        w2 = F.softplus(self.hyper_w2(s_emb)).view(b, self.mix_dim, 1)
        b2 = self.hyper_b2(s_emb).view(b, 1, 1)
        q_tot = (torch.bmm(hidden, w2) + b2).squeeze(-1).squeeze(-1)
        return q_tot


class QMIXBundle(nn.Module):
    """Đóng gói mạng AgentQ cục bộ và mạng trộn QMIX Mixer."""

    def __init__(self, n_agents: int = 81):
        super().__init__()
        self.agent_q = AgentQ()
        self.mixer = MaskedQMIXMixer(n_agents=n_agents)


def save_policy(model: QMIXBundle, path: str) -> str:
    model.agent_q.cpu().eval()
    wrapper = QToLogits(model.agent_q, greedy_logit=25.0).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    model.to(DEVICE)
    return path
