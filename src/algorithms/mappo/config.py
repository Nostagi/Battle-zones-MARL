"""Cấu hình tập trung cho MAPPO (`MAPPOConfig`, `MAPPO_CFG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MAPPOConfig:
    """Cấu hình tập trung cho quá trình huấn luyện MAPPO đa môi trường."""
    # Môi trường & Rollout
    num_envs: int = 4
    max_cycles: int = 500
    rollout_len: int = 64
    use_multiprocessing: bool = True

    # PPO & GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_end: float | None = 1e-4
    epochs: int = 4
    minibatch_size: int = 2048
    clip_eps: float = 0.2
    ent_coef: float = 0.015
    ent_end: float | None = 0.003
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Phần thưởng & Reward Shaping: toàn bộ được RewardShaper (gắn trong MultiEnv) lưu trữ và áp dụng
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)

    # PFSP Self-Play (tuyệt đối không dùng base_policy_hard.pt)
    warmup_frac: float = 0.15
    snapshot_interval_iters: int = 20     # Chụp snapshot theo số iteration
    max_snapshots: int = 8
    random_opponent_prob: float = 0.10

    # Thiết bị lưu trữ RolloutBuffer:
    buffer_device: str | torch.device | None = None
    state_pooling_size: int = 5

    # Nhật ký
    print_every: int = 5


MAPPO_CFG = MAPPOConfig()
