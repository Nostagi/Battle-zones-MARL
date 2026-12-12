"""Kho đối thủ Prioritized Fictitious Self-Play (`PFSPPool`) và tập Heuristic Policies (`ScriptedTacticalPolicy`)."""

from __future__ import annotations

import copy

import battle_zones as bz
import numpy as np
import torch.nn as nn
from battle_zones.env import ATTACK_OFFSETS as _BZ_ATTACK_OFFSETS
from battle_zones.env import MOVE_OFFSETS as _BZ_MOVE_OFFSETS

from src.common.utils import DEVICE, Policy, RandomPolicy, TorchPolicy

# ============================================================
# Hằng số & bảng tra cứu hình học quan sát cục bộ 13x13 (pure NumPy)
# ============================================================
_ATT_R = np.array([6 + dy for dx, dy in _BZ_ATTACK_OFFSETS], dtype=np.int64)
_ATT_C = np.array([6 + dx for dx, dy in _BZ_ATTACK_OFFSETS], dtype=np.int64)
_MOV_R = np.array([6 + dy for dx, dy in _BZ_MOVE_OFFSETS], dtype=np.int64)
_MOV_C = np.array([6 + dx for dx, dy in _BZ_MOVE_OFFSETS], dtype=np.int64)
_MOV_DX = np.array([dx for dx, dy in _BZ_MOVE_OFFSETS], dtype=np.float32)
_MOV_DY = np.array([dy for dx, dy in _BZ_MOVE_OFFSETS], dtype=np.float32)

_GRID_DY = (np.arange(13, dtype=np.float32) - 6.0)[:, None]
_GRID_DX = (np.arange(13, dtype=np.float32) - 6.0)[None, :]
_DIST2_CENTER = _GRID_DY ** 2 + _GRID_DX ** 2
_DIST2_FLAT = _DIST2_CENTER.reshape(169)

# Bảng tra cứu O(1) khoảng cách^2 từ mỗi ô (0..168) tới 13 đích di chuyển
_CELL_Y = np.repeat(np.arange(13, dtype=np.float32), 13)
_CELL_X = np.tile(np.arange(13, dtype=np.float32), 13)
_D2_MOV_TO_CELL = (_CELL_Y[:, None] - _MOV_R[None, :]) ** 2 + (_CELL_X[:, None] - _MOV_C[None, :]) ** 2

_ATT_SUP_R = np.array([[r + sy for sy in (-1, 0, 1) for sx in (-1, 0, 1)] for r in _ATT_R], dtype=np.int64)
_ATT_SUP_C = np.array([[c + sx for sy in (-1, 0, 1) for sx in (-1, 0, 1)] for c in _ATT_C], dtype=np.int64)
_MOV_SUP_R = np.array([[min(12, max(0, r + sy)) for sy in (-1, 0, 1) for sx in (-1, 0, 1)] for r in _MOV_R], dtype=np.int64)
_MOV_SUP_C = np.array([[min(12, max(0, c + sx)) for sy in (-1, 0, 1) for sx in (-1, 0, 1)] for c in _MOV_C], dtype=np.int64)


# ============================================================
# Các hàm tiện ích dùng chung cho ScriptedTacticalPolicy
# ============================================================
def _extract_local_mov(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trích xuất 1 lần cho 13 ô di chuyển: `(valid_mov, mov_red, mov_green)`."""
    mov_cells = obs[:, _MOV_R, _MOV_C]
    valid_mov = (mov_cells[..., 0] + mov_cells[..., 1] + mov_cells[..., 3]) < 0.5
    valid_mov[:, 6] = True
    return valid_mov, mov_cells[..., 5], mov_cells[..., 6]


def _best_attack(obs: np.ndarray, sup_weight: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chọn mục tiêu tấn công ưu tiên trong 8 ô kề: `(has_adj, adj_hp, best_att)`."""
    att_cells = obs[:, _ATT_R, _ATT_C]
    adj_enemy = att_cells[..., 3] > 0.5
    has_adj = adj_enemy.any(axis=1)
    if not has_adj.any():
        n = len(obs)
        return has_adj, np.full((n, 8), 99.0, dtype=np.float32), np.full(n, 13, dtype=np.int64)
    adj_hp = np.where(adj_enemy, att_cells[..., 4], 99.0)
    if sup_weight > 0.0:
        ally_sup = obs[:, _ATT_SUP_R, _ATT_SUP_C, 1].sum(axis=2)
        priority = np.where(adj_enemy, adj_hp - sup_weight * ally_sup, 1e9)
    else:
        priority = adj_hp
    return has_adj, adj_hp, 13 + priority.argmin(axis=1)


def _nearest_enemy_d2(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tìm địch ưu tiên (gần + yếu máu) và tra bảng `d2_tgt (N, 13)` theo O(1)."""
    vis_enemy = obs[..., 3] > 0.5
    has_vis = vis_enemy.any(axis=(1, 2))
    if not has_vis.any():
        return has_vis, np.zeros((len(obs), 13), dtype=np.float32)
    e_score = np.where(vis_enemy, _DIST2_CENTER[None, :, :] + 5.0 * obs[..., 4], 1e6)
    tgt_flat = e_score.reshape(len(obs), 169).argmin(axis=1)
    return has_vis, _D2_MOV_TO_CELL[tgt_flat]


def _nearest_green_d2(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tìm ô green-zone gần nhất: `(has_green, d2_now (N,), d2_mov (N, 13))`."""
    vis_green = obs[..., 6] > 0.5
    has_green = vis_green.any(axis=(1, 2))
    if not has_green.any():
        n = len(obs)
        return has_green, np.zeros(n, dtype=np.float32), np.zeros((n, 13), dtype=np.float32)
    g_score = np.where(vis_green, _DIST2_CENTER[None, :, :], 1e6)
    g_flat = g_score.reshape(len(obs), 169).argmin(axis=1)
    return has_green, _DIST2_FLAT[g_flat], _D2_MOV_TO_CELL[g_flat]


def _ally_centroid(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tọa độ trọng tâm đồng minh tương đối `(ally_cy, ally_cx)` kích thước `(N, 1)`."""
    ally_f = obs[..., 1]
    ally_cnt = np.maximum(1.0, ally_f.sum(axis=(1, 2)))
    ally_cy = ((ally_f * _GRID_DY[None, :, :]).sum(axis=(1, 2)) / ally_cnt)[:, None]
    ally_cx = ((ally_f * _GRID_DX[None, :, :]).sum(axis=(1, 2)) / ally_cnt)[:, None]
    return ally_cy, ally_cx


def _select_move(mov_score: np.ndarray, valid_mov: np.ndarray) -> np.ndarray:
    """Che các ô không hợp lệ và trả về hành động di chuyển tốt nhất."""
    return np.where(valid_mov, mov_score, -1e9).argmax(axis=1)


def _apply_eps_noise(
    actions: np.ndarray,
    valid_mov: np.ndarray,
    eps_noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Thêm nhiễu khám phá di chuyển hợp lệ (0..12), tuyệt đối không gây đánh trượt."""
    if eps_noise > 0.0:
        rand_mask = (rng.random(len(actions)) < eps_noise) & (actions < 13)
        if rand_mask.any():
            actions = actions.copy()
            idx = np.flatnonzero(rand_mask)
            scores = rng.random((len(idx), 13))
            actions[idx] = np.where(valid_mov[idx], scores, -1.0).argmax(axis=1)
    return actions.astype(np.int64)


def _apply_miss_rate(
    actions: np.ndarray,
    obs: np.ndarray,
    miss_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Chuyển một tỉ lệ `miss_rate` các đòn tấn công (`13..20`) sang ô trống xung quanh."""
    if miss_rate <= 0.0:
        return actions
    atk_idx = np.flatnonzero(actions >= 13)
    if len(atk_idx) == 0:
        return actions
    miss_sel = atk_idx[rng.random(len(atk_idx)) < miss_rate]
    if len(miss_sel) == 0:
        return actions

    actions = actions.copy()
    empty_adj = obs[miss_sel][:, _ATT_R, _ATT_C, 3] <= 0.5
    has_empty = empty_adj.any(axis=1)
    scores = rng.random((len(miss_sel), 8))
    actions[miss_sel] = 13 + np.where(has_empty[:, None] & ~empty_adj, -1.0, scores).argmax(axis=1)
    return actions


class ScriptedTacticalPolicy(Policy):
    """Đối thủ heuristic thuần quan sát cục bộ `(N, 13, 13, 7)` tách riêng từng chế độ chiến thuật."""

    MODES = ("rush", "kite", "flank", "phalanx", "warden", "bastion", "wasp")

    def __init__(self, mode: str = "rush", eps_noise: float = 0.04, seed: int = 0, miss_rate: float = 0.0):
        assert mode in self.MODES, f"Mode không hợp lệ: {mode!r}"
        self.mode = mode
        self.eps_noise = 0.0 if mode == "wasp" else float(eps_noise)
        self.miss_rate = float(min(1.0, max(0.0, miss_rate)))
        self.rng = np.random.default_rng(seed)
        self._act_fn = getattr(self, f"_act_{mode}")

    def _act_rush(self, obs: np.ndarray) -> np.ndarray:
        """Tấn công trực diện nhanh, ưu tiên hạ địch yếu máu và tiến thẳng."""
        has_adj, _, best_att = _best_attack(obs)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        wounded = (obs[:, 6, 6, 2] <= 0.50)[:, None].astype(np.float32)
        zone_pref = 0.6 * mov_green - (0.8 + 1.5 * wounded) * mov_red

        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        ally_cy, ally_cx = _ally_centroid(obs)
        march = 2.0 * _MOV_DX[None, :] + 0.25 * (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :])
        best_mov = _select_move(np.where(has_vis[:, None], -d2_tgt, march) + zone_pref, valid_mov)
        return _apply_eps_noise(np.where(has_adj, best_att, best_mov), valid_mov, self.eps_noise, self.rng)

    def _act_flank(self, obs: np.ndarray) -> np.ndarray:
        """Đánh bọc sườn tránh cụm trung tâm đồng minh, sau đó áp sát tấn công."""
        def _flank_march() -> np.ndarray:
            ally_f = obs[..., 1]
            ally_cnt = np.maximum(1.0, ally_f.sum(axis=(1, 2)))
            ally_cy = ((ally_f * _GRID_DY[None, :, :]).sum(axis=(1, 2)) / ally_cnt)[:, None]
            flank_dir = np.where(ally_cy >= 0.0, -1.0, 1.0)
            return 1.8 * _MOV_DX[None, :] + 1.0 * flank_dir * _MOV_DY[None, :]

        has_adj, _, best_att = _best_attack(obs)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        wounded = (obs[:, 6, 6, 2] <= 0.50)[:, None].astype(np.float32)
        zone_pref = 0.6 * mov_green - (0.8 + 1.5 * wounded) * mov_red

        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        best_mov = _select_move(np.where(has_vis[:, None], -d2_tgt, _flank_march()) + zone_pref, valid_mov)
        return _apply_eps_noise(np.where(has_adj, best_att, best_mov), valid_mov, self.eps_noise, self.rng)

    def _act_kite(self, obs: np.ndarray) -> np.ndarray:
        """Đánh nhử và rút về vùng xanh hồi máu khi bị thương."""
        def _need_kite(has_adj: np.ndarray, adj_hp: np.ndarray, my_hp: np.ndarray, has_green: np.ndarray) -> np.ndarray:
            return has_adj & (my_hp <= 0.30) & (adj_hp.min(axis=1) > 0.25) & (obs[:, 6, 6, 6] < 0.5) & has_green

        has_adj, adj_hp, best_att = _best_attack(obs)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        my_hp = obs[:, 6, 6, 2]
        wounded = (my_hp <= 0.50)[:, None].astype(np.float32)
        zone_pref = (1.5 + 3.0 * wounded) * mov_green - (1.2 + 2.5 * wounded) * mov_red

        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        pursuit = -d2_tgt
        has_green, _, d2_green_mov = _nearest_green_d2(obs)
        use_retreat = (my_hp <= 0.50) & has_green
        if use_retreat.any():
            pursuit = np.where(use_retreat[:, None], -d2_green_mov, pursuit)

        ally_cy, ally_cx = _ally_centroid(obs)
        march = 2.0 * _MOV_DX[None, :] + 0.25 * (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :])
        best_mov = _select_move(np.where(has_vis[:, None], pursuit, march) + zone_pref, valid_mov)

        actions = np.where(has_adj, best_att, best_mov)
        actions = np.where(_need_kite(has_adj, adj_hp, my_hp, has_green), best_mov, actions)
        return _apply_eps_noise(actions, valid_mov, self.eps_noise, self.rng)

    def _act_phalanx(self, obs: np.ndarray) -> np.ndarray:
        """Giữ đội hình chặt (cohesion), tập trung hỏa lực và lùi ngắn khi sắp gục."""
        def _step_back(has_adj: np.ndarray, adj_hp: np.ndarray, my_hp: np.ndarray) -> np.ndarray:
            near_mov_ally = obs[:, _MOV_R, _MOV_C, 1].sum(axis=1)
            return has_adj & (my_hp <= 0.22) & (adj_hp.min(axis=1) > 0.35) & (near_mov_ally >= 2.0)

        has_adj, adj_hp, best_att = _best_attack(obs, sup_weight=0.08)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        my_hp = obs[:, 6, 6, 2]
        wounded = (my_hp <= 0.50)[:, None].astype(np.float32)
        zone_pref = (0.8 + 1.5 * wounded) * mov_green - (1.0 + 2.0 * wounded) * mov_red

        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        ally_cy, ally_cx = _ally_centroid(obs)
        march = 1.8 * _MOV_DX[None, :] + 0.45 * (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :])
        if has_vis.any():
            mov_ally_coh = obs[:, _MOV_SUP_R, _MOV_SUP_C, 1].sum(axis=2)
            mov_base = np.where(has_vis[:, None], -d2_tgt + 0.70 * mov_ally_coh, march)
        else:
            mov_base = march
        best_mov = _select_move(mov_base + zone_pref, valid_mov)

        actions = np.where(has_adj, best_att, best_mov)
        actions = np.where(_step_back(has_adj, adj_hp, my_hp), best_mov, actions)
        return _apply_eps_noise(actions, valid_mov, self.eps_noise, self.rng)

    def _act_warden(self, obs: np.ndarray) -> np.ndarray:
        """Đội hình phòng thủ cơ động: gom quân khi bị cô lập (<3 đồng minh), ưu tiên vùng xanh và lùi khi HP <= 42%."""
        def _regroup_and_step_back(
            pursuit: np.ndarray,
            ally_cy: np.ndarray,
            ally_cx: np.ndarray,
            mov_ally_coh: np.ndarray,
            ally_near: np.ndarray,
        ) -> np.ndarray:
            regroup = (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :]) + 0.90 * mov_ally_coh
            isolated = (ally_near < 3.0)[:, None]
            return np.where(isolated, 0.75 * regroup + 0.25 * pursuit, pursuit)

        has_adj, adj_hp, best_att = _best_attack(obs, sup_weight=0.15)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        my_hp = obs[:, 6, 6, 2]
        wounded = (my_hp <= 0.50)[:, None].astype(np.float32)
        zone_pref = (1.2 + 2.2 * wounded) * mov_green - (1.8 + 3.0 * wounded) * mov_red

        ally_cy, ally_cx = _ally_centroid(obs)
        ally_near = obs[:, 4:9, 4:9, 1].sum(axis=(1, 2))
        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        has_green, _, d2_green_mov = _nearest_green_d2(obs)
        march = 1.4 * _MOV_DX[None, :] + 0.65 * (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :])
        if has_vis.any():
            mov_ally_coh = obs[:, _MOV_SUP_R, _MOV_SUP_C, 1].sum(axis=2)
            pursuit = _regroup_and_step_back(-d2_tgt + 0.90 * mov_ally_coh, ally_cy, ally_cx, mov_ally_coh, ally_near)
            use_retreat = (my_hp <= 0.50) & has_green
            if use_retreat.any():
                pursuit = np.where(use_retreat[:, None], -d2_green_mov, pursuit)
            mov_base = np.where(has_vis[:, None], pursuit, march)
        else:
            mov_base = march
        best_mov = _select_move(mov_base + zone_pref, valid_mov)

        actions = np.where(has_adj, best_att, best_mov)
        step_back = has_adj & (my_hp <= 0.42) & (adj_hp.min(axis=1) > 0.22) & ((ally_near >= 3.0) | has_green)
        actions = np.where(step_back, best_mov, actions)
        return _apply_eps_noise(actions, valid_mov, self.eps_noise, self.rng)

    def _act_bastion(self, obs: np.ndarray) -> np.ndarray:
        """Pháo đài phòng thủ cứng: bám sát đồng minh, gom quân khi thiếu quân so với địch, né vùng đỏ và lùi khi HP <= 48%."""
        def _outnumbered_regroup(
            pursuit: np.ndarray,
            ally_cy: np.ndarray,
            ally_cx: np.ndarray,
            mov_ally_coh: np.ndarray,
            ally_near: np.ndarray,
        ) -> np.ndarray:
            enemy_near = obs[:, 3:10, 3:10, 3].sum(axis=(1, 2))
            regroup = (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :]) + 0.90 * mov_ally_coh
            isolated = (ally_near < np.maximum(3.0, enemy_near + 0.5))[:, None]
            return np.where(isolated, 0.75 * regroup + 0.25 * pursuit, pursuit)

        has_adj, adj_hp, best_att = _best_attack(obs, sup_weight=0.18)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        my_hp = obs[:, 6, 6, 2]
        wounded = (my_hp <= 0.50)[:, None].astype(np.float32)
        zone_pref = (1.5 + 2.5 * wounded) * mov_green - (2.2 + 3.2 * wounded) * mov_red

        ally_cy, ally_cx = _ally_centroid(obs)
        ally_near = obs[:, 4:9, 4:9, 1].sum(axis=(1, 2))
        has_vis, d2_tgt = _nearest_enemy_d2(obs)
        has_green, _, d2_green_mov = _nearest_green_d2(obs)
        march = 1.2 * _MOV_DX[None, :] + 0.75 * (ally_cy * _MOV_DY[None, :] + ally_cx * _MOV_DX[None, :])
        if has_vis.any():
            mov_ally_coh = obs[:, _MOV_SUP_R, _MOV_SUP_C, 1].sum(axis=2)
            pursuit = _outnumbered_regroup(-d2_tgt + 1.05 * mov_ally_coh, ally_cy, ally_cx, mov_ally_coh, ally_near)
            use_retreat = (my_hp <= 0.50) & has_green
            if use_retreat.any():
                pursuit = np.where(use_retreat[:, None], -d2_green_mov, pursuit)
            mov_base = np.where(has_vis[:, None], pursuit, march)
        else:
            mov_base = march
        best_mov = _select_move(mov_base + zone_pref, valid_mov)

        actions = np.where(has_adj, best_att, best_mov)
        step_back = has_adj & (my_hp <= 0.48) & (adj_hp.min(axis=1) > 0.22) & ((ally_near >= 3.0) | has_green)
        actions = np.where(step_back, best_mov, actions)
        return _apply_eps_noise(actions, valid_mov, self.eps_noise, self.rng)

    def _act_wasp(self, obs: np.ndarray) -> np.ndarray:
        """Chiến thuật 'wasp' (con ong): co cụm quanh green-zone lớn/có đồng minh, vây địch trong tầm green-zone,
        tìm về hướng đông đồng minh khi mất green-zone, hit-rate 100%, chỉ rút lui nếu HP < 30% và tiến gần green-zone ngay."""
        def _box_sum_5x5(x: np.ndarray) -> np.ndarray:
            p = np.pad(x, ((0, 0), (2, 2), (2, 2)), mode="constant")
            h = p[:, :, :-4] + p[:, :, 1:-3] + p[:, :, 2:-2] + p[:, :, 3:-1] + p[:, :, 4:]
            return h[:, :-4, :] + h[:, 1:-3, :] + h[:, 2:-2, :] + h[:, 3:-1, :] + h[:, 4:, :]

        n = len(obs)
        has_adj, _, best_att = _best_attack(obs, sup_weight=0.12)
        valid_mov, mov_red, mov_green = _extract_local_mov(obs)
        my_hp = obs[:, 6, 6, 2]
        mov_ally_coh = obs[:, _MOV_SUP_R, _MOV_SUP_C, 1].sum(axis=2)

        vis_green = obs[..., 6] > 0.5
        has_green = vis_green.any(axis=(1, 2))
        other_ally = obs[..., 1] > 0.5
        other_ally[:, 6, 6] = False
        has_other_ally = other_ally.any(axis=(1, 2))

        # Nhánh không thấy green-zone: ưu tiên đi về hướng có đông đồng minh hơn
        ally_vec_y = (other_ally * _GRID_DY[None, :, :]).sum(axis=(1, 2))
        ally_vec_x = (other_ally * _GRID_DX[None, :, :]).sum(axis=(1, 2))
        ally_norm = np.maximum(1e-6, np.hypot(ally_vec_y, ally_vec_x))
        to_allies = (
            2.0 * ((ally_vec_y / ally_norm)[:, None] * _MOV_DY[None, :] + (ally_vec_x / ally_norm)[:, None] * _MOV_DX[None, :])
            + 0.50 * mov_ally_coh
            - 1.5 * mov_red
        )
        solo_march = 1.5 * _MOV_DX[None, :] - 1.5 * mov_red
        mov_score = np.where(has_other_ally[:, None], to_allies, solo_march)

        # Nhánh thấy green-zone: ưu tiên vùng green-zone lớn (thêm thưởng nhẹ nếu có đồng minh) và vây quanh tổ
        if has_green.any():
            g_idx = np.flatnonzero(has_green)
            vg = vis_green[g_idx]
            combined_g = vg.astype(np.float32) * (2.0 + 1.0 * other_ally[g_idx].astype(np.float32))
            hive_density = _box_sum_5x5(combined_g)
            hive_score = np.where(vg, hive_density - 0.15 * _DIST2_CENTER[None, :, :], -1e9)
            hive_flat = hive_score.reshape(len(g_idx), 169).argmax(axis=1)

            d2_hive = _D2_MOV_TO_CELL[hive_flat]
            d2_hive_now = _DIST2_FLAT[hive_flat][:, None]
            keeps_green = (d2_hive <= 13.0) | (d2_hive <= d2_hive_now)

            has_vis_g, d2_tgt_g = _nearest_enemy_d2(obs[g_idx])
            coh_g = mov_ally_coh[g_idx]
            mg_g = mov_green[g_idx]
            mr_g = mov_red[g_idx]

            swarm = -d2_tgt_g - 0.35 * d2_hive + 1.2 * mg_g + 0.15 * coh_g - 1.5 * mr_g
            swarm = np.where(keeps_green, swarm, swarm - 50.0)
            gather = -np.abs(d2_hive - 4.0) + 2.0 * mg_g + 0.10 * coh_g - 1.5 * mr_g
            mov_score[g_idx] = np.where(has_vis_g[:, None], swarm, gather)

        best_mov = _select_move(mov_score, valid_mov)
        actions = np.where(has_adj, best_att, best_mov)

        # Chỉ kiểm tra rút lui hồi máu cho tập con thực sự có HP < 30% và thấy green-zone
        low_hp_green = (my_hp < 0.30) & has_green
        if low_hp_green.any():
            r_idx = np.flatnonzero(low_hp_green)
            _, d2_now_r, d2_mov_r = _nearest_green_d2(obs[r_idx])
            closer_valid = valid_mov[r_idx] & (d2_mov_r < d2_now_r[:, None] - 1e-6)
            can_retreat = closer_valid.any(axis=1)
            if can_retreat.any():
                ret_score = np.where(closer_valid, -d2_mov_r + 0.5 * mov_green[r_idx] - 0.5 * mov_red[r_idx], -1e9)
                best_ret = ret_score.argmax(axis=1)
                actions[r_idx[can_retreat]] = best_ret[can_retreat]

        return actions.astype(np.int64)

    def act(self, obs: np.ndarray) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        actions = self._act_fn(obs)
        return _apply_miss_rate(actions, obs, self.miss_rate, self.rng)


class PFSPPool:
    """Kho đối thủ Tự đấu Có Ưu tiên (Prioritized Fictitious Self-Play - PFSP).
    TUYỆT ĐỐI KHÔNG chứa Staff Base Policy; chỉ gồm tập Heuristic Policies tĩnh và các snapshot lịch sử của Actor.
    """

    def __init__(
        self,
        seed: int,
        max_snapshots: int = 8,
        heuristic_miss_rate: float = 0.0,
        performance_ema_alpha: float = 0.46,
        snapshot_replace_performance_threshold: float = 0.7,
    ):
        self.rng = np.random.default_rng(seed + 900)
        # Tập đối thủ heuristic tĩnh (không bao giờ bị thay thế bởi snapshot)
        self.heuristics: dict[str, Policy] = {
            "random": RandomPolicy(seed=seed + 901),
            "rush": ScriptedTacticalPolicy("rush", eps_noise=0.04, seed=seed + 902, miss_rate=heuristic_miss_rate),
            "kite": ScriptedTacticalPolicy("kite", eps_noise=0.04, seed=seed + 903, miss_rate=heuristic_miss_rate),
            "flank": ScriptedTacticalPolicy("flank", eps_noise=0.06, seed=seed + 904, miss_rate=heuristic_miss_rate),
            "phalanx": ScriptedTacticalPolicy("phalanx", eps_noise=0.02, seed=seed + 905, miss_rate=heuristic_miss_rate),
            "warden": ScriptedTacticalPolicy("warden", eps_noise=0.02, seed=seed + 906, miss_rate=heuristic_miss_rate),
            "bastion": ScriptedTacticalPolicy("bastion", eps_noise=0.02, seed=seed + 907, miss_rate=heuristic_miss_rate),
            "wasp": ScriptedTacticalPolicy("wasp", eps_noise=0.0, seed=seed + 908, miss_rate=heuristic_miss_rate),
        }
        self._heuristic_names: list[str] = list(self.heuristics.keys())
        self._tactical_names: list[str] = [k for k in self._heuristic_names if k != "random"]

        self.max_snapshots = max_snapshots
        self.performance_ema_alpha = float(min(1.0, max(1e-3, performance_ema_alpha)))
        self.snapshot_replace_performance_threshold = float(snapshot_replace_performance_threshold)
        self.snapshots: dict[int, Policy] = {}
        self.performance: dict[int, float] = {}
        self.snapshot_deterministic_prob: dict[int, float] = {}
        self.snapshot_created_iteration: dict[int, int] = {}
        # Chỉ số ẩn phản ánh Win_EMA thực (không bị discount theo hit_rate);
        # heuristic_performance (win_ema công khai) = heuristic_raw_performance * hit_rate.
        self.heuristic_raw_performance: dict[str, float] = {name: 0.5 for name in self._tactical_names}
        self.heuristic_performance: dict[str, float] = {}
        self._next_id = 0

        # Hàng đợi phân bổ số lượng heuristic theo cửa sổ và tỉ lệ đánh trượt hiện tại
        self._heuristic_schedule: list[int] = []
        self._schedule_sig: tuple[int, int, int] | None = None
        self.heuristic_miss_rate: float = float(min(1.0, max(0.0, heuristic_miss_rate)))
        self.heuristic_progress_hit_rate: float = float(min(1.0, max(0.0, 1.0 - self.heuristic_miss_rate)))
        self._sync_heuristic_miss_rates()

    def get_heuristic_hit_rate(self, name: str) -> float:
        """Hit rate từng heuristic bị chặn trên theo tiến độ `progress` (tăng 0.2 -> 1.0 rồi giữ ổn định ở 1.0)."""
        del name
        return float(min(1.0, max(0.0, self.heuristic_progress_hit_rate)))

    def get_heuristic_miss_rate(self, name: str) -> float:
        """Miss rate của heuristic = 1 - hit_rate."""
        return float(1.0 - self.get_heuristic_hit_rate(name))

    def _sync_heuristic_miss_rates(self) -> None:
        """Đồng bộ `miss_rate` và chỉ số `heuristic_performance` (`win_ema = raw_performance * hit_rate`)."""
        for name in self._tactical_names:
            hit_rate = self.get_heuristic_hit_rate(name)
            self.heuristic_performance[name] = float(self.heuristic_raw_performance[name] * hit_rate)
            pol = self.heuristics.get(name)
            if isinstance(pol, ScriptedTacticalPolicy):
                pol.miss_rate = float(1.0 - hit_rate)

    def set_heuristic_miss_rate(self, miss_rate: float) -> None:
        """Cập nhật ngưỡng nền progress cho hit rate của toàn bộ ScriptedTacticalPolicy trong pool."""
        rate = float(min(1.0, max(0.0, miss_rate)))
        self.heuristic_miss_rate = rate
        self.heuristic_progress_hit_rate = 1.0 - rate
        self._sync_heuristic_miss_rates()

    @property
    def count(self) -> int:
        return len(self.snapshots)

    @property
    def broken(self) -> bool:
        if not self.performance:
            return False
        return min(self.performance.values()) >= 0.9

    def can_accept_snapshot(self) -> bool:
        """Chỉ cho phép thay thế khi pool chưa đầy hoặc có ít nhất 1 snapshot vượt ngưỡng 0.7 (det 100%)."""
        if self.count < self.max_snapshots:
            return True
        if not self.performance:
            return False
        return max(self.performance.values()) >= self.snapshot_replace_performance_threshold

    def add_snapshot(
        self,
        actor_module: nn.Module,
        force: bool = False,
        current_iteration: int = 0,
    ) -> bool:
        if not force and not self.can_accept_snapshot():
            return False

        if self.count >= self.max_snapshots and self.snapshots:
            rm_id = max(self.snapshots.keys(), key=lambda k: self.performance.get(k, 0.5))
            self.snapshots.pop(rm_id, None)
            self.performance.pop(rm_id, None)
            self.snapshot_deterministic_prob.pop(rm_id, None)
            self.snapshot_created_iteration.pop(rm_id, None)

        snap_id = self._next_id
        self._next_id += 1
        snap_actor = copy.deepcopy(actor_module).to(DEVICE).eval()
        for p in snap_actor.parameters():
            p.requires_grad_(False)

        self.snapshots[snap_id] = TorchPolicy(snap_actor, device=DEVICE, deterministic=False)
        self.performance[snap_id] = 0.5
        self.snapshot_deterministic_prob[snap_id] = 0.0
        self.snapshot_created_iteration[snap_id] = int(current_iteration)
        return True

    def prune_snapshots(
        self,
        current_iteration: int,
        max_lifetime_iterations: int = 80,
        evict_performance_threshold: float = 0.9,
    ) -> list[tuple[int, str]]:
        """Thay máu định kỳ: loại bỏ snapshot quá tuổi (`age >= 80` iter) hoặc vượt ngưỡng tiêu hủy (`perf >= 0.9`)."""
        removed: list[tuple[int, str]] = []
        for snap_id in list(self.snapshots.keys()):
            perf = float(self.performance.get(snap_id, 0.5))
            age = int(current_iteration) - int(self.snapshot_created_iteration.get(snap_id, current_iteration))
            reason = None
            if perf >= float(evict_performance_threshold):
                reason = f"perf={perf:.3f}>={evict_performance_threshold:.2f}"
            elif age >= int(max_lifetime_iterations):
                reason = f"age={age}>={max_lifetime_iterations}"
            if reason is not None:
                self.snapshots.pop(snap_id, None)
                self.performance.pop(snap_id, None)
                self.snapshot_deterministic_prob.pop(snap_id, None)
                self.snapshot_created_iteration.pop(snap_id, None)
                removed.append((snap_id, reason))
        return removed

    def get_snapshot_deterministic_probability(self, snap_id: int) -> float:
        """Lấy xác suất tất định đơn điệu không giảm (0.5 -> 0.0, ngưỡng thay thế 0.7 -> 1.0) cho snapshot."""
        perf = float(self.performance.get(snap_id, 0.5))
        det_span = max(1e-6, self.snapshot_replace_performance_threshold - 0.5)
        candidate = float(np.clip((perf - 0.5) / det_span, 0.0, 1.0))
        prev = float(self.snapshot_deterministic_prob.get(snap_id, 0.0))
        updated = max(prev, candidate)
        if snap_id in self.snapshots:
            self.snapshot_deterministic_prob[snap_id] = updated
        return updated

    @staticmethod
    def compute_heuristic_miss_rate(
        progress: float,
        warmup_frac: float,
        full_hit_frac: float = 0.60,
        hit_rate_start: float = 0.2,
    ) -> float:
        """Tính tỉ lệ đánh trượt của Heuristic Policy theo thời gian:
        - `progress <= warmup_frac`: `1.0 - hit_rate_start` (mặc định `0.8`, ứng với hit rate khởi đầu `0.2`).
        - `warmup_frac < progress < full_hit_frac`: giảm tuyến tính về `0.0` (tăng hit rate từ `0.2` lên `1.0`).
        - `progress >= full_hit_frac`: giữ cố định `0.0` (100% đánh trúng, không bao giờ trượt).
        """
        p = float(progress)
        w = float(warmup_frac)
        f = float(full_hit_frac)
        max_miss = float(min(1.0, max(0.0, 1.0 - float(hit_rate_start))))
        if p <= w:
            return max_miss
        if p >= f or f <= w:
            return 0.0
        ratio = (p - w) / (f - w)
        return float(max(0.0, min(max_miss, max_miss * (1.0 - ratio))))

    def _sample_prioritized_tactical(self) -> tuple[str, Policy]:
        """Lấy mẫu tactical heuristic theo trọng số nghịch đảo `heuristic_performance` (khó thắng ra sân nhiều hơn)."""
        perfs = np.array([self.heuristic_performance.get(n, 0.5) for n in self._tactical_names], dtype=np.float64)
        weights = 1.0 / (perfs + 1e-2)
        probs = weights / weights.sum()
        idx = int(self.rng.choice(len(self._tactical_names), p=probs))
        name = self._tactical_names[idx]
        return name, self.heuristics[name]

    def sample_tactical_heuristic(self, heuristic_miss: float | None = None) -> tuple[str, Policy]:
        """Lấy mẫu một đối thủ Tactical Heuristic ưu tiên đối thủ ít thắng nhất (TUYỆT ĐỐI không lấy `random`)."""
        if heuristic_miss is not None:
            self.set_heuristic_miss_rate(heuristic_miss)
        return self._sample_prioritized_tactical()

    def sample_episode_opponent(
        self,
        warmup_only: bool = False,
        heuristic_miss: float | None = None,
        heuristic_ratio: float = 0.35,
    ) -> tuple[int | str, Policy]:
        """Lấy mẫu 1 đối thủ theo tỉ lệ tách biệt giữa Tactical Heuristic (`heuristic_ratio`) và Self-Play Snapshot (`1 - heuristic_ratio`):
        - Trong warmup (`warmup_only=True`): chỉ dùng `RandomPolicy`.
        - Khi chưa có snapshot (`self.count == 0`): chọn Tactical Heuristic theo trọng số nghịch đảo PFSP.
        - Khi đã có snapshot: rút Heuristic với xác suất `heuristic_ratio` (mặc định 35%), còn lại rút Snapshot (`65%`);
          bên trong mỗi nhóm vẫn ưu tiên PFSP `1 / (performance + 1e-2)`.
        """
        if warmup_only:
            return "random", self.heuristics["random"]
        if heuristic_miss is not None:
            self.set_heuristic_miss_rate(heuristic_miss)

        if self.count == 0:
            return self._sample_prioritized_tactical()

        clamped_ratio = float(min(1.0, max(0.0, heuristic_ratio)))
        if float(self.rng.random()) < clamped_ratio:
            return self._sample_prioritized_tactical()
        return self.sample_selfplay()

    def sample_heuristic(self, random_prob: float = 0.0, heuristic_miss: float | None = None) -> tuple[str, Policy]:
        """Lấy mẫu một đối thủ từ tập heuristic tĩnh với xác suất riêng `random_prob` cho RandomPolicy."""
        if heuristic_miss is not None:
            self.set_heuristic_miss_rate(heuristic_miss)
        p = float(min(1.0, max(0.0, random_prob)))
        if not self._tactical_names or p >= 1.0 or (p > 0.0 and float(self.rng.random()) < p):
            return "random", self.heuristics["random"]
        return self._sample_prioritized_tactical()

    def sample_selfplay(self) -> tuple[int, Policy]:
        """Lấy mẫu một đối thủ self-play theo trọng số ưu tiên nghịch đảo `performance`."""
        names = list(self.snapshots.keys())
        perfs = np.array([self.performance.get(n, 0.5) for n in names], dtype=np.float64)
        weights = 1.0 / (perfs + 1e-2)
        probs = weights / weights.sum()
        idx = int(self.rng.choice(len(names), p=probs))
        opp_id = names[idx]
        return opp_id, self.snapshots[opp_id]

    def sample_opponent(
        self,
        warmup_only: bool = False,
        random_prob: float = 0.0,
        heuristic_miss: float | None = None,
    ) -> tuple[int | str, Policy]:
        """Lấy mẫu đơn lẻ 1 đối thủ (heuristic khi warmup/chưa có snapshot, ngược lại self-play)."""
        if warmup_only or self.count == 0:
            return self.sample_heuristic(random_prob=random_prob, heuristic_miss=heuristic_miss)
        return self.sample_selfplay()

    def _next_heuristic_quota(self, num_envs: int, heuristic_count: int, heuristic_window: int) -> int:
        """Trả về số lượng heuristic opponent cho iteration hiện tại theo cửa sổ `(count, window)`."""
        count = max(0, int(heuristic_count))
        window = max(1, int(heuristic_window))
        if count == 0:
            return 0
        count = min(count, window * num_envs)

        sig = (num_envs, count, window)
        if not self._heuristic_schedule or self._schedule_sig != sig:
            base, rem = divmod(count, window)
            schedule = [base + (1 if i < rem else 0) for i in range(window)]
            perm = self.rng.permutation(window)
            self._heuristic_schedule = [schedule[int(i)] for i in perm]
            self._schedule_sig = sig
        return int(self._heuristic_schedule.pop(0))

    def sample_opponents(
        self,
        num_envs: int,
        warmup_only: bool = False,
        heuristic_count: int = 1,
        heuristic_window: int = 1,
        random_prob: float = 0.0,
        heuristic_miss: float | None = None,
    ) -> list[tuple[int | str, Policy]]:
        """Lấy danh sách `num_envs` đối thủ cho 1 iteration: phân bổ heuristic theo cửa sổ, phần còn lại là self-play."""
        if heuristic_miss is not None:
            self.set_heuristic_miss_rate(heuristic_miss)
        if warmup_only or self.count == 0:
            return [self.sample_heuristic(random_prob=random_prob) for _ in range(num_envs)]

        n_heur = self._next_heuristic_quota(num_envs, heuristic_count, heuristic_window)
        n_selfplay = num_envs - n_heur
        opps: list[tuple[int | str, Policy]] = [self.sample_heuristic(random_prob=random_prob) for _ in range(n_heur)]
        opps.extend(self.sample_selfplay() for _ in range(n_selfplay))
        perm = self.rng.permutation(num_envs)
        return [opps[int(i)] for i in perm]

    @staticmethod
    def compute_performance(
        start_kills: int,
        start_deaths: int,
        end_kills: int,
        end_deaths: int,
        team_size: int = 81,
    ) -> float | None:
        """Công thức demo tính điểm hiệu năng trong (0, 1) từ (kill, death) lúc lâm trận và lúc ra sân.

        - Cao hơn khi đạt nhiều kill mới (delta_kills lớn) và chịu ít death mới (delta_deaths nhỏ).
        - Tương quan giảm khi start_kills cao hơn (đối thủ vốn đã suy yếu trước lúc tiếp quản)
          hoặc start_deaths thấp hơn (phe mình vốn còn nhiều quân lợi thế lúc tiếp quản).
        - Trả về None nếu không phát sinh giao tranh (delta_kills == 0 và delta_deaths == 0).
        """
        delta_kills = max(0, int(end_kills) - int(start_kills))
        delta_deaths = max(0, int(end_deaths) - int(start_deaths))
        if delta_kills == 0 and delta_deaths == 0:
            return None

        ally_alive_start = max(1, int(team_size) - int(start_deaths))
        enemy_alive_start = max(1, int(team_size) - int(start_kills))
        kill_rate = delta_kills / ally_alive_start
        death_rate = delta_deaths / enemy_alive_start

        eps = 1.0 / max(1, int(team_size))
        return float((kill_rate + eps) / (kill_rate + death_rate + 2.0 * eps))

    @staticmethod
    def compute_win_ema_update(
        kills: int,
        deaths: int,
        base_alpha: float,
        winner: str | None = None,
        kd_boost_scale: float = 0.8,
        max_alpha: float = 0.75,
    ) -> tuple[float, float]:
        """Tính `(outcome_target, effective_alpha)` dựa trên KDR + thắng/thua cuối trận để cập nhật PFSP.

        Với `base_alpha=0.46, kd_boost_scale=0.8, max_alpha=0.75`:
        - Trận giằng co (`K=0.95, D=0.90`): tốn ~3 episode liên tiếp để đẩy `0.5 -> 0.9` (`0.9255`).
        - Trận thắng cách biệt/áp đảo (`K=81, D=0`): đẩy vượt `0.9` chỉ sau 2 episode (`0.9688`).
        """
        clean_kills = max(0, int(kills))
        clean_deaths = max(0, int(deaths))
        kdr_score = float(clean_kills) / float(clean_kills + clean_deaths + 1e-5)

        if winner == "red" or (winner is None and clean_kills > clean_deaths):
            win_target = 1.0
        elif winner == "blue" or (winner is None and clean_kills < clean_deaths):
            win_target = 0.0
        else:
            win_target = kdr_score if (clean_kills + clean_deaths) > 0 else 0.5

        kdr_margin = abs(2.0 * kdr_score - 1.0)
        effective_alpha = float(
            min(max_alpha, max(1e-3, float(base_alpha) * (1.0 + float(kd_boost_scale) * kdr_margin)))
        )
        return win_target, effective_alpha

    def update_outcome(
        self,
        opp_snap: int | str | None,
        start_kills: int = 0,
        start_deaths: int = 0,
        end_kills: int = 0,
        end_deaths: int = 0,
        team_size: int = 81,
        winner: str | None = None,
    ) -> None:
        if opp_snap is None:
            return
        kills = max(0, int(end_kills) - int(start_kills))
        deaths = max(0, int(end_deaths) - int(start_deaths))
        win_target, effective_alpha = self.compute_win_ema_update(
            kills=kills,
            deaths=deaths,
            base_alpha=self.performance_ema_alpha,
            winner=winner,
        )
        if opp_snap in self.performance:
            new_perf = effective_alpha * win_target + (1.0 - effective_alpha) * self.performance[opp_snap]
            self.performance[opp_snap] = new_perf
            # Chỉ số deterministic chỉ tăng, tuyệt đối không giảm khi hiệu năng biến động xuống lại
            det_span = max(1e-6, self.snapshot_replace_performance_threshold - 0.5)
            candidate_det = float(np.clip((new_perf - 0.5) / det_span, 0.0, 1.0))
            self.snapshot_deterministic_prob[opp_snap] = max(
                float(self.snapshot_deterministic_prob.get(opp_snap, 0.0)), candidate_det
            )
        elif opp_snap in self.heuristic_raw_performance:
            self.heuristic_raw_performance[opp_snap] = (
                effective_alpha * win_target + (1.0 - effective_alpha) * self.heuristic_raw_performance[opp_snap]
            )
            hit_rate = self.get_heuristic_hit_rate(opp_snap)
            self.heuristic_performance[opp_snap] = float(self.heuristic_raw_performance[opp_snap] * hit_rate)
            pol = self.heuristics.get(opp_snap)
            if isinstance(pol, ScriptedTacticalPolicy):
                pol.miss_rate = float(1.0 - hit_rate)

    def summary_dict(self) -> dict:
        return {
            "num_snapshots": self.count,
            "heuristics": list(self._heuristic_names),
            "performance": {k: round(v, 3) for k, v in self.performance.items()},
            "snapshot_deterministic_prob": {k: round(v, 3) for k, v in self.snapshot_deterministic_prob.items()},
            "heuristic_raw_performance": {k: round(v, 3) for k, v in self.heuristic_raw_performance.items()},
            "heuristic_performance": {k: round(v, 3) for k, v in self.heuristic_performance.items()},
            "heuristic_miss_rates": {
                name: round(self.get_heuristic_miss_rate(name), 3) for name in self._tactical_names
            },
        }
