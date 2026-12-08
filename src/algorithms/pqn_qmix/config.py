"""Cấu hình siêu tham số cho `PQN_QMIX — ICLR 2025` (`pqn_qmix.v1-PQN_QMIX_ICLR2025`, Gallici et al., ICLR 2025 Spotlight — `ADR-008`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PQNQMIXConfig:
    """Cấu hình `PQN_QMIX` (Parallelised Q-Network with Monotonic QMIX — không dùng Replay Buffer):
    - Thu thập trực tiếp chuỗi rollout song song `4 envs x 64 steps = 256` bước đội tươi mới 100%.
    - Tính mục tiêu đa bước `Peng's Q(lambda)` (`q_lambda = 0.70`) lan truyền tức thì phần thưởng hạ gục `+5.0`.
    - Huấn luyện đa kỷ nguyên (`4 epochs x 4 minibatches`) ổn định toán học nhờ `nn.LayerNorm`.
    """

    spec_version: str = "pqn_qmix.v1-PQN_QMIX_ICLR2025"

    # Rollout song song 4 nhân CPU & Mục tiêu đa bước Q(lambda) (0 Replay Buffer)
    num_envs: int = 4
    max_cycles: int = 500
    rollout_len: int = 64
    gamma: float = 0.99
    q_lambda: float = 0.70

    # Tối ưu hóa Minibatch Đa Kỷ nguyên chuẩn PQN (ICLR 2025)
    pqn_epochs: int = 4
    num_minibatches: int = 4
    lr_start: float = 3.5e-4
    lr_end: float = 5.0e-5
    mixer_weight_decay: float = 1.0e-4
    ema_beta: float = 0.995
    ema_start_frac: float = 0.35
    max_grad_norm: float = 5.0
    use_amp: bool = True
    use_vflip_aug: bool = True

    # Monotonic QMIX + Trọng số lạc quan nhẹ + Aux Individual Q(lambda)
    ow_alpha: float = 0.75
    ind_td_start: float = 0.50
    ind_td_end: float = 0.30

    # Lịch khám phá Epsilon-Greedy hội tụ sớm để giữ đường truy hồi Q(lambda) sạch nhiễu
    eps_start: float = 0.55
    eps_end: float = 0.02
    eps_decay_frac: float = 0.32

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

    # Live Self-Play (35%) + AlphaStar Variance PFSP (55%) + Random (10%)
    warmup_min_frac: float = 0.10
    warmup_selfplay_frac: float = 0.16
    warmup_rand_win_gate: float = 0.85
    live_selfplay_prob: float = 0.35
    rand_anchor_prob: float = 0.10
    snap_every_episodes: int = 12
    max_pfsp_snapshots: int = 12
    ref_steps_easy: int = 150000
    ref_steps_hard: int = 240000
    print_every_rollouts: int = 8

    def env_reward_args(self) -> dict:
        return dict(
            step_reward=float(self.step_reward),
            dead_penalty=float(self.dead_penalty),
            attack_penalty=float(self.attack_penalty),
            attack_opponent_reward=float(self.attack_opponent_reward),
        )


PQN_QMIX_CFG = PQNQMIXConfig()
