"""Cấu hình tập trung cho Discrete MASAC (`MASACConfig`, `MASAC_CONFIG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.algorithms.masac.net import MASACNetworkConfig
from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MASACConfig:
    """Cấu hình chuẩn cho Discrete MASAC với Twin Dueling Q-Critics & Actor Fast-then-Slow."""

    # ───────── Môi trường & Thu thập Off-Policy ─────────
    num_envs: int = 4
    rollout_length: int = 32
    max_cycles: int = 500
    max_cycles_min: int = 200
    max_cycles_max: int = 400

    # ───────── Kiến trúc mạng ─────────
    network: MASACNetworkConfig = field(default_factory=MASACNetworkConfig)

    # ───────── Replay Buffer & RLPD Mixed Sampling ─────────
    replay_capacity: int = 4096
    min_replay_steps: int = 128
    batch_steps: int = 128
    minibatch_steps: int = 16
    fresh_sample_ratio: float = 0.35
    replay_storage_dtype: str = "float16"

    # ───────── Off-Policy SAC Objective & Polyak Target ─────────
    gamma: float = 0.99
    tau: float = 0.005
    huber_beta: float = 1.0
    q_target_clip: float = 15.0

    # ───────── Auto-Temperature (Entropy Constraint theo Action hợp lệ) ─────────
    auto_alpha: bool = True
    init_alpha: float = 0.05
    alpha_min: float = 1e-4
    alpha_max: float = 0.5
    alpha_learning_rate: float = 3.0e-4
    target_entropy_ratio_start: float = 0.55
    target_entropy_ratio_end: float = 0.20

    # ───────── Schedule Learning Rate (Two-Timescale: Critic LR > Actor LR) ─────────
    actor_learning_rate_start: float = 3.0e-4
    actor_learning_rate_end: float = 1.0e-4
    critic_learning_rate_start: float = 5.0e-4
    critic_learning_rate_end: float = 1.5e-4
    lr_restart_initial_fraction: float = 0.14
    lr_restart_multiplier: float = 2.0
    lr_restart_cycles: int = 3
    schedule_fraction: float = 0.80

    # ───────── Actor Fast-then-Slow & Auxiliary Objectives ─────────
    sac_epochs: int = 2
    actor_fast_slow_cycle_iterations: int = 5
    actor_fast_epoch_multiplier: float = 1.5
    actor_slow_epoch_multiplier: float = 0.5
    actor_max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 1.0
    validity_loss_coef: float = 0.02
    invalid_mass_loss_coef: float = 0.01

    # ───────── Tăng cường đối xứng bản đồ (HFlip / VFlip) ─────────
    use_horizontal_flip_augmentation: bool = True
    use_vertical_flip_augmentation: bool = True
    flip_augmentation_sample_ratio: float = 0.5
    flip_augmentation_iteration_probability: float = 0.15

    # ───────── Định hình phần thưởng hợp nhất & Reward Scaling ─────────
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)
    use_reward_scaling: bool = True
    reward_scale: float = 0.4
    return_clip_value: float = 8.0

    # ───────── PFSP Self-Play & Heuristic (15% Heuristic, hit_rate bắt đầu 0%) ─────────
    warmup_fraction: float = 0.03
    heuristic_opponent_ratio: float = 0.15
    heuristic_hit_rate_start: float = 0.0
    heuristic_full_hit_fraction: float = 0.7
    static_snapshot_every_iterations: int = 5
    periodic_snapshot_every_iterations: int = 10
    snapshot_max_lifetime_iterations: int = 80
    snapshot_replace_performance_threshold: float = 0.7
    snapshot_evict_performance_threshold: float = 0.9
    max_snapshots: int = 8
    pfsp_performance_ema_alpha: float = 0.46
    actor_deterministic_episode_probability: float = 0.05

    # ───────── Bộ đệm & Nhật ký ─────────
    buffer_device: str | torch.device = "cuda"
    print_every: int = 10

    def __post_init__(self) -> None:
        if int(self.rollout_length) < 1 or int(self.minibatch_steps) < 1 or int(self.batch_steps) < 1:
            raise ValueError("rollout_length, batch_steps và minibatch_steps phải >= 1.")
        if int(self.replay_capacity) < int(self.min_replay_steps) or int(self.min_replay_steps) < 1:
            raise ValueError("Cần 1 <= min_replay_steps <= replay_capacity.")
        if not (0.0 <= float(self.fresh_sample_ratio) <= 1.0):
            raise ValueError(f"fresh_sample_ratio phải thuộc [0.0, 1.0], nhận {self.fresh_sample_ratio}.")
        if not (0.0 < float(self.tau) <= 1.0):
            raise ValueError(f"tau phải thuộc (0.0, 1.0], nhận {self.tau}.")
        if float(self.huber_beta) <= 0.0 or float(self.q_target_clip) <= 0.0:
            raise ValueError("huber_beta và q_target_clip phải > 0.")
        if not (0.0 < float(self.alpha_min) <= float(self.init_alpha) <= float(self.alpha_max)):
            raise ValueError("Cần 0 < alpha_min <= init_alpha <= alpha_max.")
        if float(self.alpha_learning_rate) <= 0.0:
            raise ValueError("alpha_learning_rate phải > 0.")
        if not (0.0 < float(self.target_entropy_ratio_end) <= float(self.target_entropy_ratio_start) <= 1.0):
            raise ValueError("Cần 0 < target_entropy_ratio_end <= target_entropy_ratio_start <= 1.0.")
        if not (0.0 <= float(self.warmup_fraction) <= float(self.heuristic_full_hit_fraction) <= 1.0):
            raise ValueError("Cần 0 <= warmup_fraction <= heuristic_full_hit_fraction <= 1.")
        if not (0.0 <= float(self.flip_augmentation_sample_ratio) <= 1.0):
            raise ValueError("flip_augmentation_sample_ratio phải thuộc [0.0, 1.0].")
        if not (0.0 <= float(self.flip_augmentation_iteration_probability) <= 1.0):
            raise ValueError("flip_augmentation_iteration_probability phải thuộc [0.0, 1.0].")
        if not (0.0 < float(self.schedule_fraction) <= 1.0):
            raise ValueError("schedule_fraction phải thuộc (0.0, 1.0].")
        if float(self.actor_learning_rate_start) <= 0.0 or float(self.actor_learning_rate_end) <= 0.0:
            raise ValueError("actor_learning_rate_start và actor_learning_rate_end phải > 0.")
        if float(self.critic_learning_rate_start) <= 0.0 or float(self.critic_learning_rate_end) <= 0.0:
            raise ValueError("critic_learning_rate_start và critic_learning_rate_end phải > 0.")
        if int(self.sac_epochs) < 1 or int(self.actor_fast_slow_cycle_iterations) < 1:
            raise ValueError("sac_epochs và actor_fast_slow_cycle_iterations phải >= 1.")
        if float(self.actor_fast_epoch_multiplier) <= 0.0 or float(self.actor_slow_epoch_multiplier) <= 0.0:
            raise ValueError("actor_fast_epoch_multiplier và actor_slow_epoch_multiplier phải > 0.")
        if float(self.actor_max_grad_norm) <= 0.0 or float(self.critic_max_grad_norm) <= 0.0:
            raise ValueError("actor_max_grad_norm và critic_max_grad_norm phải > 0.")
        if float(self.validity_loss_coef) < 0.0 or float(self.invalid_mass_loss_coef) < 0.0:
            raise ValueError("validity_loss_coef và invalid_mass_loss_coef phải >= 0.")
        if not (0.0 <= float(self.heuristic_hit_rate_start) <= 1.0):
            raise ValueError("heuristic_hit_rate_start phải thuộc [0.0, 1.0].")
        if not (0.0 <= float(self.heuristic_opponent_ratio) <= 1.0):
            raise ValueError("heuristic_opponent_ratio phải thuộc [0.0, 1.0].")
        if not (0.5 < float(self.snapshot_replace_performance_threshold) <= 1.0):
            raise ValueError("snapshot_replace_performance_threshold phải thuộc (0.5, 1.0].")
        if not (0.5 < float(self.snapshot_evict_performance_threshold) <= 1.0):
            raise ValueError("snapshot_evict_performance_threshold phải thuộc (0.5, 1.0].")
        if float(self.reward_scale) <= 0.0 or float(self.return_clip_value) <= 0.0:
            raise ValueError("reward_scale và return_clip_value phải > 0.")
        if not (0.0 < float(self.lr_restart_initial_fraction) <= 1.0) or float(self.lr_restart_multiplier) < 1.0:
            raise ValueError("lr_restart_initial_fraction phải thuộc (0, 1] và lr_restart_multiplier >= 1.0.")
        if int(self.lr_restart_cycles) < 1:
            raise ValueError("lr_restart_cycles phải >= 1.")
        if int(self.max_cycles_min) <= 0 or int(self.max_cycles_min) > int(self.max_cycles_max):
            raise ValueError("Cần 0 < max_cycles_min <= max_cycles_max.")


MASAC_CONFIG = MASACConfig()
