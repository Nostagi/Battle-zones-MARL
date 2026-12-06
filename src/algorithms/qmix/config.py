"""Cấu hình tập trung cho QMIX (`QMIXConfig`, `QMIX_CFG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.common.reward_shaper import RewardShaperConfig


@dataclass
class QMIXConfig:
    """Cấu hình tập trung cho quá trình huấn luyện Double QMIX đa môi trường."""

    # Môi trường & Rollout
    num_envs: int = 4
    max_cycles: int = 500
    rollout_len: int = 64
    use_multiprocessing: bool = True

    # Double QMIX & Tối ưu hóa
    gamma: float = 0.99
    lr: float = 2.5e-4
    lr_end: float | None = None
    epochs: int = 4
    minibatch_size: int = 32
    tau: float = 0.005
    ind_td_coef: float = 0.5
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.45
    max_grad_norm: float = 5.0
    use_vflip_aug: bool = True
    greedy_logit: float = 25.0

    # Phần thưởng & Reward Shaping: toàn bộ được RewardShaper (gắn trong MultiEnv) lưu trữ và áp dụng
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)

    # PFSP Self-Play (tuyệt đối không dùng base_policy_hard.pt)
    warmup_frac: float = 0.18
    snapshot_interval_iters: int = 20
    max_snapshots: int = 8
    random_opponent_prob: float = 0.10

    # Thiết bị lưu trữ RolloutBuffer & nén state (45 // 3 = 15 cho MaskedQMIXMixer)
    buffer_device: str | torch.device | None = None
    state_pooling_size: int = 3

    # Nhật ký
    print_every: int = 5


QMIX_CFG = QMIXConfig()
