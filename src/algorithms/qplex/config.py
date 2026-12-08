"""Cấu hình siêu tham số cho `Central-Critic Duplex Dueling QPLEX` (`qplex.v4-CC_QPLEX` — Wang et al., ICLR 2021, `ADR-007`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QPLEXConfig:
    """Cấu hình `CC-QPLEX v4` đối chứng 1-1 với `QMIXConfig` (`qmix.v7-True_OW_QMIX`):
    - `HybridSpatialActionQNet` (`13x13` CNN target features + `LocalActionFeatures` + `LayerNorm`).
    - `TwinLiteCentralCritic` lấy `min(Q_c1, Q_c2)` tạo nhãn mục tiêu không phóng đại cho `ActionAttentiveQPLEXMixer`.
    - `Symmetric Dual-Team Replay` + `AlphaStarPFSPPool` + giải đấu vòng tròn cuối kỳ chọn Nhà vô địch thực tế.
    """

    spec_version: str = "qplex.v4-CC_QPLEX"

    # Môi trường song song 4 nhân CPU & 1-Step Off-Policy TD chuẩn xác
    num_envs: int = 4
    max_cycles: int = 500
    n_step: int = 1
    gamma: float = 0.99

    # Tối ưu hóa tốc độ cao (~80k Easy / ~165k Hard steps trong 55 phút)
    lr_start: float = 3.0e-4
    lr_end: float = 6.0e-5
    mixer_weight_decay: float = 1.0e-4
    batch_size: int = 32
    buffer_capacity: int = 8000
    warmup_steps: int = 256
    train_every: int = 8
    updates_per_train: int = 1
    tau: float = 0.005
    ema_beta: float = 0.999
    ema_start_frac: float = 0.45
    max_grad_norm: float = 8.0
    use_amp: bool = True
    use_vflip_aug: bool = True

    # Duplex Dueling QPLEX (Complete-IGM đối xứng) + Clipped Twin Central Critic + Aux Individual TD bền bỉ
    central_td_coef: float = 1.0
    ind_td_start: float = 0.50
    ind_td_end: float = 0.30

    # Lịch khám phá Epsilon-Greedy hợp lệ
    eps_start: float = 0.85
    eps_end: float = 0.03
    eps_decay_frac: float = 0.45

    # Thang phần thưởng gốc + Engaged-Squad 7x7 Credit Sharing + PBRS tránh vùng Đỏ
    step_reward: float = 0.0
    dead_penalty: float = -1.0
    attack_penalty: float = -0.02
    attack_opponent_reward: float = 0.22
    pbrs_app_start: float = 0.04
    pbrs_app_end: float = 0.015
    pbrs_zone_coef: float = 0.08
    squad_alpha: float = 0.20
    team_alpha: float = 0.10

    # Dual-Team Live Self-Play (40%) + AlphaStar Variance PFSP (50%) + Random (10%)
    warmup_min_frac: float = 0.12
    warmup_selfplay_frac: float = 0.18
    warmup_rand_win_gate: float = 0.85
    live_selfplay_prob: float = 0.40
    rand_anchor_prob: float = 0.10
    snap_every_episodes: int = 12
    max_pfsp_snapshots: int = 12
    ref_steps_easy: int = 80000
    ref_steps_hard: int = 165000
    print_every_steps: int = 2000

    def env_reward_args(self) -> dict:
        return dict(
            step_reward=float(self.step_reward),
            dead_penalty=float(self.dead_penalty),
            attack_penalty=float(self.attack_penalty),
            attack_opponent_reward=float(self.attack_opponent_reward),
        )


QPLEX_CFG = QPLEXConfig()
