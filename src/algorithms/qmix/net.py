"""Kiến trúc mạng QMIX (`DuelingSpatialAgentQ`, `QToLogits`, `MaskedQMIXMixer`, `QMIXBundle`) và `save_policy`."""

from __future__ import annotations

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.utils import DEVICE

ALG_NAME = "qmix"
ALG_FAMILY = "value-based"

# Phép lật dọc đối xứng (Vertical Flip: y -> 12 - y, dy -> -dy) và tọa độ 21 hành động trên lưới 13x13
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
# Hoán vị vị trí 81 tác tử khi lật dọc bản đồ toàn cục (mỗi cột x gồm 9 hàng y)
VFLIP_SLOT_PERM = np.arange(81, dtype=np.int64).reshape(9, 9)[:, ::-1].reshape(-1)

ACT_FLAT_IDX = [int((6 + dy) * 13 + (6 + dx)) for dx, dy in ALL_OFFSETS]
MOV_FLAT_IDX = [int((6 + dy) * 13 + (6 + dx)) for dx, dy in MOVE_OFFSETS]
ATK_FLAT_IDX = [int((6 + dy) * 13 + (6 + dx)) for dx, dy in ATTACK_OFFSETS]


class DuelingSpatialAgentQ(nn.Module):
    """Mạng Dueling Q cục bộ căn chỉnh tọa độ 21 hành động kèm mặt nạ lọc đòn đánh ô trống (-1e8)."""

    def __init__(self, channels: int = 48, act_dim: int = 64):
        super().__init__()
        self.register_buffer("act_flat_idx", torch.tensor(ACT_FLAT_IDX, dtype=torch.long))
        self.register_buffer("mov_flat_idx", torch.tensor(MOV_FLAT_IDX, dtype=torch.long))
        self.register_buffer("atk_flat_idx", torch.tensor(ATK_FLAT_IDX, dtype=torch.long))
        stay_mask = torch.zeros(1, 13, dtype=torch.float32)
        stay_mask[0, 6] = 1.0
        self.register_buffer("stay_one_hot", stay_mask)

        self.conv_in = nn.Conv2d(9, channels, kernel_size=3, padding=1)
        self.pos_bias = nn.Parameter(torch.zeros(1, channels, 13, 13))
        self.res1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

        self.act_emb = nn.Parameter(torch.randn(1, bz.N_ACTIONS, 16) * 0.02)
        self.target_proj = nn.Linear(channels + 16, act_dim)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(channels * 2 + 7, act_dim),
            nn.SiLU(),
            nn.Linear(act_dim, act_dim),
        )
        # Nhánh Dueling: tách hàm giá trị trạng thái V(o) và lợi thế hành động A(o, a)
        self.val_head = nn.Linear(act_dim, 1)
        self.adv_head = nn.Linear(act_dim, 1)

    def valid_action_mask(self, obs: torch.Tensor) -> torch.Tensor:
        """Trả về mặt nạ nhị phân {0, 1} shape (B, 21) cho các hành động hợp lệ."""
        obs_flat = obs.flatten(1, 2)
        wall_at_mov = obs_flat.index_select(1, self.mov_flat_idx)[:, :, 0]
        mov_valid = torch.maximum((wall_at_mov < 0.5).float(), self.stay_one_hot)
        enemy_at_atk = obs_flat.index_select(1, self.atk_flat_idx)[:, :, 3]
        atk_valid = (enemy_at_atk > 0.5).float()
        return torch.cat([mov_valid, atk_valid], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.permute(0, 3, 1, 2).contiguous()
        x_in = torch.cat([x, x[:, 1:2] - x[:, 3:4], x[:, 2:3] - x[:, 4:5]], dim=1)

        h = F.silu(self.conv_in(x_in) + self.pos_bias)
        h = F.silu(h + self.res1(h))
        h = F.silu(h + self.res2(h))

        h_flat = h.flatten(2)
        target_feat = h_flat.index_select(2, self.act_flat_idx).transpose(1, 2)

        center_feat = h[:, :, 6, 6]
        global_pool = h.mean(dim=(2, 3))
        self_stats = obs[:, 6, 6, :]
        ctx = self.ctx_mlp(torch.cat([center_feat, global_pool, self_stats], dim=-1))

        act_emb_b = self.act_emb + torch.zeros_like(target_feat[:, :, :1])
        target_h = self.target_proj(torch.cat([target_feat, act_emb_b], dim=-1))
        joint = F.silu(target_h + ctx.unsqueeze(1))

        adv = self.adv_head(joint).squeeze(-1)
        val = self.val_head(ctx)
        q_raw = val + (adv - adv.mean(dim=-1, keepdim=True))

        valid_mask = self.valid_action_mask(obs)
        return q_raw + (1.0 - valid_mask) * (-1.0e8)


class QToLogits(nn.Module):
    """Chuyển đổi lựa chọn argmax Q sang phân phối logits gần tất định cho TorchPolicy (deterministic=False)."""

    def __init__(self, q_network: nn.Module, greedy_logit: float = 25.0):
        super().__init__()
        self.q = q_network
        self.greedy_logit = float(greedy_logit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q_values = self.q(obs)
        greedy_action = q_values.argmax(dim=-1)
        return F.one_hot(greedy_action, num_classes=q_values.shape[-1]).float() * self.greedy_logit


class MaskedQMIXMixer(nn.Module):
    """Mạng trộn QMIX đơn điệu (Rashid et al., ICML 2018) cho N=81 tác tử có mặt nạ sinh tồn.
    Đảm bảo điều kiện đơn điệu IGM: d(Q_tot)/d(Q_i) >= 0 thông qua trọng số Hypernetwork không âm (F.softplus).
    """

    def __init__(self, n_agents: int = 81, mix_dim: int = 16, state_dim: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.mix_dim = mix_dim
        self.state_cnn = nn.Sequential(
            nn.Conv2d(7, 24, kernel_size=3, stride=2, padding=1),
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

        # Chuẩn hóa theo số quân còn sống để thang đo Q_tot không sụt giảm khi quân hy sinh dần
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
    """Đóng gói mạng AgentQ cục bộ và mạng trộn QMIX Mixer để lưu state_dict thống nhất."""

    def __init__(self, n_agents: int = 81):
        super().__init__()
        self.agent_q = DuelingSpatialAgentQ()
        self.mixer = MaskedQMIXMixer(n_agents=n_agents)


def save_policy(model: QMIXBundle, path: str) -> str:
    model.agent_q.cpu().eval()
    wrapper = QToLogits(model.agent_q, greedy_logit=25.0).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    model.to(DEVICE)
    return path
