"""Kiến trúc mạng `Central-Critic Duplex Dueling QPLEX` (`LocalActionFeatures`, `HybridSpatialActionQNet`,
`ActionAttentiveQPLEXMixer`, `TwinLiteCentralCritic`, `QPLEXModel`) kèm chuẩn hóa `LayerNorm` cho `qplex.v4` (`ADR-007`).
"""

from __future__ import annotations

import copy
import math

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.utils import DEVICE

ALG_NAME = "qplex"
ALG_FAMILY = "value-based"

_QPLEX_MOVE_OFFSETS = list(bz.env.MOVE_OFFSETS)
_QPLEX_ATTACK_OFFSETS = list(bz.env.ATTACK_OFFSETS)
_QPLEX_ALL_OFFSETS = _QPLEX_MOVE_OFFSETS + _QPLEX_ATTACK_OFFSETS
_STAY_ACTION = _QPLEX_MOVE_OFFSETS.index((0, 0))

_ACT_FLAT_IDX = [int((6 + dy) * 13 + (6 + dx)) for dx, dy in _QPLEX_ALL_OFFSETS]
_ATK_FLAT_IDX = [int((6 + dy) * 13 + (6 + dx)) for dx, dy in _QPLEX_ATTACK_OFFSETS]

# Phép lật dọc đối xứng trục Y chính xác trên bản đồ (y -> 12 - y, dy -> -dy)
VFLIP_ACTION_NP = np.array(
    [
        (_QPLEX_MOVE_OFFSETS if i < 13 else _QPLEX_ATTACK_OFFSETS).index((dx, -dy)) + (0 if i < 13 else 13)
        for i, (dx, dy) in enumerate(_QPLEX_ALL_OFFSETS)
    ],
    dtype=np.int64,
)


def _ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    return layer


class LocalObsSummary(nn.Module):
    """Trích xuất 10 thống kê vật lý toàn cục trên khung nhìn cục bộ `13x13x7` (100% đầu vào cho mạng học)."""

    def __init__(self):
        super().__init__()
        offs = torch.arange(13, dtype=torch.float32) - 6.0
        dist = torch.maximum(offs.abs().view(1, 1, 13), offs.abs().view(1, 13, 1)) / 6.0
        self.register_buffer("dist_grid", dist)
        self.register_buffer("ones_grid", torch.ones(1, 13, 13, dtype=torch.float32))
        excl = torch.ones(1, 13, 13, dtype=torch.float32)
        excl[0, 6, 6] = 0.0
        self.register_buffer("exclude_self", excl)
        self.register_buffer("atk_flat_idx", torch.tensor(_ATK_FLAT_IDX, dtype=torch.long))

    def forward(self, obs_f: torch.Tensor) -> torch.Tensor:
        ally = (obs_f[..., 1] > 0.5).float() * self.exclude_self
        enemy = (obs_f[..., 3] > 0.5).float()
        allies = ally.sum(dim=(1, 2))
        enemies = enemy.sum(dim=(1, 2))
        own_hp = obs_f[:, 6, 6, 2].clamp(0.0, 1.0)
        ally_hp = (obs_f[..., 2].clamp(0.0, 1.0) * ally).sum(dim=(1, 2)) / allies.clamp(min=1.0)
        enemy_hp = (obs_f[..., 4].clamp(0.0, 1.0) * enemy).sum(dim=(1, 2)) / enemies.clamp(min=1.0)
        balance = (allies + 1.0 - enemies) / (allies + 1.0 + enemies)

        red = obs_f[..., 5] > 0.5
        green = obs_f[..., 6] > 0.5
        wall = obs_f[..., 0] > 0.5
        safe_green = green & (~red) & (~wall)
        vis_green = safe_green.flatten(1).any(dim=1).float()
        green_dist = torch.where(safe_green, self.dist_grid, self.ones_grid).flatten(1).amin(dim=1)
        recovery = 0.5 * (1.0 + green[:, 6, 6].float()) * (~red[:, 6, 6]).float()
        threats = (obs_f.flatten(1, 2).index_select(1, self.atk_flat_idx)[:, :, 3] > 0.5).float().mean(dim=1)

        feats = torch.stack(
            [own_hp, allies / 81.0, enemies / 81.0, ally_hp, enemy_hp, balance, recovery, vis_green, green_dist, threats],
            dim=1,
        )
        alive_self = (obs_f[:, 6, 6, 1] > 0.5).float().unsqueeze(1)
        return feats * alive_self


class LocalActionFeatures(nn.Module):
    """Biểu diễn 23 đặc trưng hình học vật lý tại từng tọa độ đích của 21 hành động `(B, 21, 23)`:
    - Chỉ trích xuất quan sát vật lý (mật độ đồng đội/địch quanh ô đích, khoảng cách Chebyshev tới địch & vùng xanh,
      tương quan HP cục bộ) làm đầu vào cho lớp `nn.Linear`, tuyệt đối KHÔNG cộng điểm ưu tiên viết tay.
    - Tương thích 100% `torch.jit.trace` với kích thước lô động bất kỳ `N`.
    """

    def __init__(self):
        super().__init__()
        moves = torch.tensor(_QPLEX_MOVE_OFFSETS, dtype=torch.long)
        attacks = torch.tensor(_QPLEX_ATTACK_OFFSETS, dtype=torch.long)
        offsets = torch.cat([moves, attacks], dim=0)
        is_atk = (torch.arange(len(_QPLEX_ALL_OFFSETS)) >= len(_QPLEX_MOVE_OFFSETS)).float().unsqueeze(1)
        self.register_buffer("geometry", torch.cat([offsets.float() / 2.0, is_atk], dim=1).unsqueeze(0))

        targets = offsets + 6
        self.register_buffer("target_flat_idx", targets[:, 1] * 13 + targets[:, 0])

        neighbors = targets.unsqueeze(1) + attacks.unsqueeze(0)
        self.register_buffer("neighbor_flat_idx", (neighbors[..., 1] * 13 + neighbors[..., 0]).reshape(-1))
        self.register_buffer("other_ally_mask", ((neighbors[..., 0] != 6) | (neighbors[..., 1] != 6)).float().unsqueeze(0))
        flank = ((offsets @ attacks.T) >= 0) & (torch.arange(len(_QPLEX_ALL_OFFSETS)).unsqueeze(1) >= len(_QPLEX_MOVE_OFFSETS))
        self.register_buffer("flank_mask", flank.float().unsqueeze(0))

        row, col = torch.meshgrid(torch.arange(13), torch.arange(13), indexing="ij")
        grid_xy = torch.stack([col - 6, row - 6], dim=-1).reshape(169, 2)
        vis_169 = ((grid_xy[:, 0] ** 2 + grid_xy[:, 1] ** 2) <= 36).unsqueeze(0)
        self.register_buffer("vis_169", vis_169)
        self.register_buffer("nonself_169", ((grid_xy[:, 0] != 0) | (grid_xy[:, 1] != 0)).float().unsqueeze(0))

        dist_13_169 = (moves.unsqueeze(1) - grid_xy.unsqueeze(0)).abs().amax(dim=-1).float() / 8.0
        self.register_buffer("landing_dist", dist_13_169.unsqueeze(0))
        self.register_buffer("ones_13_169", torch.ones(1, 13, 169, dtype=torch.float32))

        vis_f = vis_169.float()
        self.register_buffer("power_kernel", (((1.0 - 2.0 * dist_13_169).clamp(min=0.0) * vis_f).T).contiguous())
        self.register_buffer("contact_kernel", ((((dist_13_169 <= 0.1251).float()) * vis_f).T).contiguous())
        landing_map = torch.cat(
            [torch.arange(len(_QPLEX_MOVE_OFFSETS), dtype=torch.long), torch.full((len(_QPLEX_ATTACK_OFFSETS),), _STAY_ACTION, dtype=torch.long)],
            dim=0,
        )
        self.register_buffer("landing_map", landing_map)

    def forward(self, obs_f: torch.Tensor) -> torch.Tensor:
        grid = obs_f.flatten(1, 2)
        cells = grid.index_select(1, self.target_flat_idx)
        nb = grid.index_select(1, self.neighbor_flat_idx).view(-1, bz.N_ACTIONS, 8, 7)

        nb_allies = (nb[..., 1] > 0.5).float() * self.other_ally_mask
        ally_cnt = nb_allies.sum(dim=2)
        ally_hp = (nb[..., 2].clamp(0.0, 1.0) * nb_allies).sum(dim=2) / ally_cnt.clamp(min=1.0)
        enemies_near = (nb[..., 3] > 0.5).float().sum(dim=2)
        flank_sup = (nb_allies * self.flank_mask).sum(dim=2)

        enemy_169 = (grid[..., 3] > 0.5) & self.vis_169
        safe_green_169 = (grid[..., 6] > 0.5) & (grid[..., 5] <= 0.5) & (grid[..., 0] <= 0.5) & self.vis_169
        e_dist_13 = torch.where(enemy_169.unsqueeze(1), self.landing_dist, self.ones_13_169).amin(dim=2)
        g_dist_13 = torch.where(safe_green_169.unsqueeze(1), self.landing_dist, self.ones_13_169).amin(dim=2)
        own_hp_21 = obs_f[:, 6, 6, 2:3].clamp(0.0, 1.0).expand(-1, bz.N_ACTIONS)

        summary = torch.stack(
            [
                ally_cnt / 8.0,
                ally_hp,
                enemies_near / 8.0,
                flank_sup / 8.0,
                e_dist_13.index_select(1, self.landing_map),
                g_dist_13.index_select(1, self.landing_map),
                own_hp_21,
            ],
            dim=2,
        )

        friend_hp_169 = grid[..., 2].clamp(0.0, 1.0) * (grid[..., 1] > 0.5).float() * self.nonself_169
        enemy_hp_169 = grid[..., 4].clamp(0.0, 1.0) * enemy_169.float()
        friends_13 = torch.matmul(friend_hp_169, self.power_kernel) + own_hp_21[:, :1]
        foes_13 = torch.matmul(enemy_hp_169, self.power_kernel)
        weakness_13 = (foes_13 - friends_13).clamp(min=0.0) / (0.1 + foes_13 + friends_13)
        contact_13 = torch.matmul(enemy_169.float(), self.contact_kernel)
        exposure_13 = contact_13 / (1.0 + contact_13)

        w_stay = weakness_13[:, _STAY_ACTION : _STAY_ACTION + 1]
        ex_stay = exposure_13[:, _STAY_ACTION : _STAY_ACTION + 1]
        ed_stay = e_dist_13[:, _STAY_ACTION : _STAY_ACTION + 1]
        tactical_13 = torch.stack(
            [
                weakness_13,
                w_stay - weakness_13,
                exposure_13,
                ex_stay - exposure_13,
                e_dist_13 - ed_stay,
                friends_13 / (1.0 + friends_13),
            ],
            dim=2,
        )
        tactical_21 = tactical_13.index_select(1, self.landing_map)
        geo_21 = cells[:, :, :3] * 0.0 + self.geometry
        return torch.cat([cells, summary, geo_21, tactical_21], dim=2)


class HybridSpatialActionQNet(nn.Module):
    """Mạng Dueling Q cục bộ lai không gian (dùng chung 100% giữa `qmix.v7` và `qplex.v4`):
    - Giữ nguyên độ phân giải `13x13` qua 1 khối ResNet (`32` kênh) để rút trích đặc trưng học sâu tại đúng 21 tọa độ hành động `tgt_cnn`.
    - Chuẩn hóa `nn.LayerNorm` ở mọi nhánh MLP giúp duy trì độ dẻo suốt ~25,000 bước cập nhật Off-policy.
    """

    def __init__(self, channels: int = 32, ctx_dim: int = 128, act_feat_dim: int = 23):
        super().__init__()
        self.channels = channels
        self.ctx_dim = ctx_dim
        self.act_feat_dim = act_feat_dim

        self.register_buffer("act_flat_idx", torch.tensor(_ACT_FLAT_IDX, dtype=torch.long))
        stay_mask = torch.zeros(1, 13, dtype=torch.float32)
        stay_mask[0, _STAY_ACTION] = 1.0
        self.register_buffer("stay_one_hot", stay_mask)

        self.obs_summary = LocalObsSummary()
        self.action_features = LocalActionFeatures()

        self.conv_in = _ortho_init(nn.Conv2d(9, channels, kernel_size=3, padding=1))
        self.pos_bias = nn.Parameter(torch.zeros(1, channels, 13, 13))
        self.res1 = nn.Sequential(
            _ortho_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1)),
            nn.SiLU(),
            _ortho_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1)),
        )

        self.conv_down = _ortho_init(nn.Conv2d(channels, channels, kernel_size=3, stride=2))
        self.spatial_fc = nn.Sequential(
            nn.Flatten(),
            _ortho_init(nn.Linear(channels * 6 * 6, ctx_dim)),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )
        self.ctx_proj = nn.Sequential(
            _ortho_init(nn.Linear(ctx_dim + channels + 10, ctx_dim)),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )

        self.val_head = nn.Sequential(
            _ortho_init(nn.Linear(ctx_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.5),
        )
        self.adv_mlp = nn.Sequential(
            _ortho_init(nn.Linear(ctx_dim + channels + act_feat_dim, 96)),
            nn.LayerNorm(96),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.1),
        )

    def forward_full(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_f = obs.float()
        x = obs.permute(0, 3, 1, 2).contiguous()
        x_in = torch.cat([x, x[:, 1:2] - x[:, 3:4], x[:, 2:3] - x[:, 4:5]], dim=1)

        h = F.silu(self.conv_in(x_in) + self.pos_bias.to(dtype=x_in.dtype))
        h = F.silu(h + self.res1(h))

        tgt_cnn = h.flatten(2).index_select(2, self.act_flat_idx).transpose(1, 2)
        center_h = h[:, :, 6, 6]
        sp = self.spatial_fc(F.silu(self.conv_down(h)))
        obs_sum = self.obs_summary(obs_f).to(dtype=sp.dtype)
        z_ctx = self.ctx_proj(torch.cat([sp, center_h.to(dtype=sp.dtype), obs_sum], dim=-1))

        act_feats = self.action_features(obs_f)
        wall_at_mov = act_feats[:, :13, 0] > 0.5
        mov_valid = torch.maximum((~wall_at_mov).float(), self.stay_one_hot)
        atk_valid = (act_feats[:, 13:, 3] > 0.5).float()
        valid_mask = torch.cat([mov_valid, atk_valid], dim=-1)

        ctx_rep = z_ctx.unsqueeze(1).expand(-1, bz.N_ACTIONS, -1)
        adv_in = torch.cat(
            [ctx_rep, tgt_cnn.to(dtype=ctx_rep.dtype), act_feats.to(dtype=ctx_rep.dtype)],
            dim=-1,
        )
        adv = self.adv_mlp(adv_in).squeeze(-1).float()
        val = self.val_head(z_ctx).float()

        valid_cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adv_mean = (adv * valid_mask).sum(dim=-1, keepdim=True) / valid_cnt
        adv_centered = (adv - adv_mean) * valid_mask

        q_values = val + adv_centered + (1.0 - valid_mask) * (-1.0e8)
        return q_values, z_ctx, act_feats, valid_mask

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_full(obs)[0]


class QToLogits(nn.Module):
    """Chuyển đổi lựa chọn tham lam argmax Q sang phân phối logits sắc nét cho TorchPolicy (`deterministic=False`)."""

    def __init__(self, q_network: nn.Module, greedy_logit: float = 25.0):
        super().__init__()
        self.q = q_network
        self.greedy_logit = float(greedy_logit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q_values = self.q(obs)
        greedy_action = q_values.argmax(dim=-1)
        return F.one_hot(greedy_action, num_classes=q_values.shape[-1]).float() * self.greedy_logit


class MultiScaleStateEncoder(nn.Module):
    """Bộ mã hóa trạng thái toàn cục `(45, 45, 7)` kèm `LayerNorm` bảo toàn ranh giới vùng hồi máu."""

    def __init__(self, out_dim: int = 96):
        super().__init__()
        self.conv = nn.Sequential(
            _ortho_init(nn.Conv2d(7, 24, kernel_size=3, stride=3)),
            nn.SiLU(),
            _ortho_init(nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(
            _ortho_init(nn.Linear(32 * 8 * 8 + 32 * 2 + 6, out_dim)),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        s_f = state.float()
        red_alive = s_f[..., 1].sum(dim=(1, 2)) / 81.0
        blue_alive = s_f[..., 3].sum(dim=(1, 2)) / 81.0
        red_hp = s_f[..., 2].sum(dim=(1, 2)) / 81.0
        blue_hp = s_f[..., 4].sum(dim=(1, 2)) / 81.0
        gvec = torch.stack(
            [red_alive, blue_alive, red_hp, blue_hp, red_alive - blue_alive, red_hp - blue_hp],
            dim=-1,
        )

        f = self.conv(state.permute(0, 3, 1, 2).contiguous())
        f_flat = f.flatten(1)
        f_avg = f.mean(dim=(2, 3))
        f_max = f.amax(dim=(2, 3))
        return self.fc(torch.cat([f_flat, f_avg, f_max, gvec.to(dtype=f.dtype)], dim=-1))


class ActionAttentiveQPLEXMixer(nn.Module):
    """Mạng trộn Duplex Dueling QPLEX chuẩn hóa động `/ alive_cnt` kèm `LayerNorm` (`qplex.v4` — Wang et al., ICLR 2021):
    - Phân rã cục bộ: `V_i = max_a Q_i(o_i, a)`, `A_i(o_i, a_i) = Q_i(o_i, a_i) - V_i <= 0` (`= 0` tại greedy action).
    - Chú ý đa đầu phụ thuộc hành động `lam_i(s, z_i, a_i) > 0` đạt **Complete-IGM** và nhận thức chuẩn xác địa hình vùng Xanh/Đỏ.
    """

    def __init__(self, ctx_dim: int = 128, state_dim: int = 96, n_heads: int = 4, head_dim: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        att_dim = n_heads * head_dim

        self.state_enc = MultiScaleStateEncoder(out_dim=state_dim)
        self.state_v = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.state_v[-1].weight)
        nn.init.zeros_(self.state_v[-1].bias)

        self.val_hyper = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + ctx_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.20),
        )

        self.q_state = _ortho_init(nn.Linear(state_dim, att_dim), gain=0.4)
        self.k_agent = _ortho_init(nn.Linear(ctx_dim, att_dim), gain=0.4)
        self.adv_action_hyper = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + ctx_dim, 96)),
            nn.LayerNorm(96),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, n_heads * bz.N_ACTIONS), gain=0.25),
        )

    def forward(
        self,
        chosen_q: torch.Tensor,
        all_qs: torch.Tensor,
        actions: torch.Tensor,
        alive_mask: torch.Tensor,
        state: torch.Tensor,
        agent_ctx: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_agents = chosen_q.shape
        s_emb = self.state_enc(state)
        z_det = agent_ctx.detach().to(dtype=s_emb.dtype)
        s_exp = s_emb.unsqueeze(1).expand(-1, n_agents, -1)
        pair_in = torch.cat([s_exp, z_det], dim=-1)

        alive_cnt = alive_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        v_i = all_qs.float().max(dim=-1).values
        a_i = torch.clamp(chosen_q.float() - v_i, min=-15.0, max=0.0)

        w_v = (F.softplus(self.val_hyper(pair_in).squeeze(-1).float() + 0.5413) + 0.05) / alive_cnt
        v_state = self.state_v(s_emb).squeeze(-1).float()
        v_tot = v_state + (v_i * w_v * alive_mask.float()).sum(dim=-1)

        q_h = self.q_state(s_emb).float().view(bsz, 1, self.n_heads, self.head_dim)
        k_h = self.k_agent(z_det).float().view(bsz, n_agents, self.n_heads, self.head_dim)
        att_logits = (q_h * k_h).sum(dim=-1) / math.sqrt(float(self.head_dim))
        att_weights = 2.0 * torch.sigmoid(att_logits)

        act_hyper_all = self.adv_action_hyper(pair_in).float().view(bsz, n_agents, self.n_heads, bz.N_ACTIONS)
        act_idx = actions.long().view(bsz, n_agents, 1, 1).expand(-1, -1, self.n_heads, 1)
        act_gate = 2.0 * torch.sigmoid(act_hyper_all.gather(-1, act_idx).squeeze(-1))

        lam_i = ((att_weights * act_gate).mean(dim=-1) + 0.05) / alive_cnt
        a_tot = (lam_i * a_i * alive_mask.float()).sum(dim=-1)
        return v_tot + a_tot


class TwinLiteCentralCritic(nn.Module):
    """Cặp Mạng Critic Trung tâm Không Ràng buộc (`Clipped Twin DeepSets Central Critic` — dùng chung 100% giữa `qmix.v7` và `qplex.v4`)."""

    def __init__(self, ctx_dim: int = 128, act_feat_dim: int = 23, state_dim: int = 96, pool_dim: int = 48):
        super().__init__()
        self.state_enc = MultiScaleStateEncoder(out_dim=state_dim)
        self.agent_proj1 = nn.Sequential(
            _ortho_init(nn.Linear(ctx_dim + act_feat_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, pool_dim)),
            nn.LayerNorm(pool_dim),
            nn.SiLU(),
        )
        self.head1 = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + pool_dim * 2, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho_init(nn.Linear(128, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.05),
        )
        self.agent_proj2 = nn.Sequential(
            _ortho_init(nn.Linear(ctx_dim + act_feat_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, pool_dim)),
            nn.LayerNorm(pool_dim),
            nn.SiLU(),
        )
        self.head2 = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + pool_dim * 2, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho_init(nn.Linear(128, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.05),
        )

    @staticmethod
    def _pool_branch(
        proj: nn.Module,
        head: nn.Module,
        agent_in: torch.Tensor,
        m: torch.Tensor,
        alive_cnt: torch.Tensor,
        any_alive: torch.Tensor,
        s_emb: torch.Tensor,
    ) -> torch.Tensor:
        u = proj(agent_in)
        pool_mean = (u * m).sum(dim=1) / alive_cnt
        pool_max = torch.where(m > 0.5, u, torch.full_like(u, -1.0e4)).amax(dim=1) * any_alive
        return head(torch.cat([s_emb, pool_mean, pool_max], dim=-1)).squeeze(-1)

    def forward(
        self,
        agent_ctx: torch.Tensor,
        act_feats: torch.Tensor,
        actions: torch.Tensor,
        alive_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_agents = actions.shape
        sp = agent_ctx.detach().float()
        af = act_feats.detach().float()
        gather_idx = actions.long().view(bsz, n_agents, 1, 1).expand(-1, -1, 1, af.shape[-1])
        chosen_af = af.gather(2, gather_idx).squeeze(2)
        agent_in = torch.cat([sp, chosen_af], dim=-1)

        m = alive_mask.float().unsqueeze(-1)
        alive_cnt = m.sum(dim=1).clamp(min=1.0)
        any_alive = (m.sum(dim=1) > 0.5).float()
        s_emb = self.state_enc(state).float()

        q1 = self._pool_branch(self.agent_proj1, self.head1, agent_in, m, alive_cnt, any_alive, s_emb)
        q2 = self._pool_branch(self.agent_proj2, self.head2, agent_in, m, alive_cnt, any_alive, s_emb)
        return q1, q2


class QPLEXModel(nn.Module):
    """Đóng gói CTDE: `agent_q` phi tập trung + `ActionAttentiveQPLEXMixer` + `critic` đôi trung tâm không ràng buộc."""

    def __init__(self):
        super().__init__()
        self.agent_q = HybridSpatialActionQNet()
        self.mixer = ActionAttentiveQPLEXMixer()
        self.critic = TwinLiteCentralCritic()


def save_policy(model: QPLEXModel | nn.Module, path: str) -> str:
    q_src = model.agent_q if hasattr(model, "agent_q") else model
    q_copy = copy.deepcopy(q_src).cpu().eval()
    wrapper = QToLogits(q_copy, greedy_logit=25.0).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7, dtype=torch.float32))
    torch.jit.save(traced, path)
    return path
