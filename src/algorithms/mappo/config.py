"""Cấu hình tập trung cho MAPPO (`MAPPOConfig`, `MAPPO_CONFIG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.algorithms.mappo.net import MAPPONetworkConfig
from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MAPPOConfig:
    """Cấu hình chuẩn cho MAPPO theo đặc tả kiến trúc (không viết tắt tên biến)."""

    # ───────── Môi trường & Rollout ─────────
    num_envs: int = 4
    rollout_length: int = 64
    max_cycles: int = 500
    max_cycles_min: int = 200
    max_cycles_max: int = 400

    # ───────── Kiến trúc mạng ─────────
    network: MAPPONetworkConfig = field(default_factory=MAPPONetworkConfig)

    # ───────── Unified Critic & GAE ─────────
    gamma: float = 0.99
    gae_lambda: float = 0.95
    value_loss_coef: float = 1.0
    use_value_norm: bool = True

    # ───────── Schedule Learning Rate (Cosine Annealing Warm Restarts) & Entropy ─────────
    actor_learning_rate_start: float = 3.0e-4
    actor_learning_rate_end: float = 1.0e-4
    critic_learning_rate_start: float = 5.0e-4
    critic_learning_rate_end: float = 1.5e-4
    lr_restart_initial_fraction: float = 0.14
    lr_restart_multiplier: float = 2.0
    lr_restart_cycles: int = 3
    entropy_coef_start: float = 0.015
    entropy_coef_end: float = 0.003
    schedule_fraction: float = 0.80

    # ───────── PPO Update, Fast-then-Slow Actor & Auxiliary Objectives ─────────
    ppo_epochs: int = 2
    minibatch_steps: int = 12
    clip_epsilon: float = 0.2
    log_prob_epsilon: float = 1e-8
    max_ppo_ratio: float = 10.0
    # Công tắc bật/tắt dừng sớm theo KL (khác None = bật, kết hợp các ngưỡng cứng/mềm bên dưới)
    target_kl: float | None = 0.02
    kl_p90_hard_limit: float = 0.055
    kl_mean_hard_limit: float = 0.025
    kl_median_hard_limit: float = 0.012
    kl_soft_mean_weight: float = 0.4
    kl_soft_median_weight: float = 0.2
    kl_soft_p90_weight: float = 0.4
    kl_soft_combined_threshold: float = 0.85
    advantage_clip: float = 10.0
    actor_max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 0.5
    actor_fast_slow_cycle_iterations: int = 5
    actor_fast_epoch_multiplier: float = 1.5
    actor_slow_epoch_multiplier: float = 0.5
    # Tăng cường đối xứng bản đồ tích lũy: 100% gốc + 2 nhánh HFlip/VFlip theo tỉ lệ chung (0-1)
    use_horizontal_flip_augmentation: bool = True
    use_vertical_flip_augmentation: bool = True
    flip_augmentation_sample_ratio: float = 0.5
    flip_augmentation_iteration_probability: float = 0.10
    validity_loss_coef: float = 0.02
    invalid_mass_loss_coef: float = 0.01

    # ───────── Định hình phần thưởng hợp nhất & Reward Scaling ─────────
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)
    use_reward_scaling: bool = True
    reward_scale: float = 0.4
    return_clip_value: float = 8.0

    # ───────── PFSP Self-Play & Heuristic (Tách tỉ lệ nhóm rõ ràng) ─────────
    warmup_fraction: float = 0.03
    heuristic_opponent_ratio: float = 0.15
    heuristic_hit_rate_start: float = 0.0
    heuristic_full_hit_fraction: float = 0.7
    static_snapshot_every_iterations: int = 5
    periodic_snapshot_every_iterations: int = 10
    snapshot_kl_cooldown_iterations: int = 5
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
        if int(self.minibatch_steps) < 1:
            raise ValueError(f"minibatch_steps phải >= 1, nhận {self.minibatch_steps}.")
        if not (0.0 <= float(self.warmup_fraction) <= float(self.heuristic_full_hit_fraction) <= 1.0):
            raise ValueError(
                f"Cần 0 <= warmup_fraction ({self.warmup_fraction}) "
                f"<= heuristic_full_hit_fraction ({self.heuristic_full_hit_fraction}) <= 1."
            )
        if not (0.0 <= float(self.flip_augmentation_sample_ratio) <= 1.0):
            raise ValueError(
                f"flip_augmentation_sample_ratio phải thuộc [0.0, 1.0], nhận {self.flip_augmentation_sample_ratio}."
            )
        if not (0.0 <= float(self.flip_augmentation_iteration_probability) <= 1.0):
            raise ValueError(
                "flip_augmentation_iteration_probability phải thuộc [0.0, 1.0], "
                f"nhận {self.flip_augmentation_iteration_probability}."
            )
        if not (0.0 < float(self.schedule_fraction) <= 1.0):
            raise ValueError(f"schedule_fraction phải thuộc (0.0, 1.0], nhận {self.schedule_fraction}.")
        if float(self.actor_learning_rate_start) <= 0.0 or float(self.actor_learning_rate_end) <= 0.0:
            raise ValueError("actor_learning_rate_start và actor_learning_rate_end phải > 0.")
        if float(self.critic_learning_rate_start) <= 0.0 or float(self.critic_learning_rate_end) <= 0.0:
            raise ValueError("critic_learning_rate_start và critic_learning_rate_end phải > 0.")
        if not (0.0 < float(self.pfsp_performance_ema_alpha) <= 1.0):
            raise ValueError(f"pfsp_performance_ema_alpha phải thuộc (0.0, 1.0], nhận {self.pfsp_performance_ema_alpha}.")
        if int(self.ppo_epochs) < 1:
            raise ValueError(f"ppo_epochs phải >= 1, nhận {self.ppo_epochs}.")
        if float(self.actor_max_grad_norm) <= 0.0 or float(self.critic_max_grad_norm) <= 0.0:
            raise ValueError("actor_max_grad_norm và critic_max_grad_norm phải > 0.")
        if int(self.actor_fast_slow_cycle_iterations) < 1 or int(self.static_snapshot_every_iterations) < 1:
            raise ValueError("actor_fast_slow_cycle_iterations và static_snapshot_every_iterations phải >= 1.")
        if int(self.snapshot_kl_cooldown_iterations) < 0:
            raise ValueError("snapshot_kl_cooldown_iterations phải >= 0.")
        if float(self.actor_fast_epoch_multiplier) <= 0.0 or float(self.actor_slow_epoch_multiplier) <= 0.0:
            raise ValueError("actor_fast_epoch_multiplier và actor_slow_epoch_multiplier phải > 0.")
        if float(self.validity_loss_coef) < 0.0 or float(self.invalid_mass_loss_coef) < 0.0:
            raise ValueError("validity_loss_coef và invalid_mass_loss_coef phải >= 0.")
        if not (0.0 <= float(self.actor_deterministic_episode_probability) <= 1.0):
            raise ValueError(
                "actor_deterministic_episode_probability phải thuộc [0.0, 1.0], "
                f"nhận {self.actor_deterministic_episode_probability}."
            )
        if not (0.0 <= float(self.heuristic_hit_rate_start) <= 1.0):
            raise ValueError(f"heuristic_hit_rate_start phải thuộc [0.0, 1.0], nhận {self.heuristic_hit_rate_start}.")
        if not (0.0 <= float(self.heuristic_opponent_ratio) <= 1.0):
            raise ValueError(
                f"heuristic_opponent_ratio phải thuộc [0.0, 1.0], nhận {self.heuristic_opponent_ratio}."
            )
        if not (0.5 < float(self.snapshot_replace_performance_threshold) <= 1.0):
            raise ValueError(
                "snapshot_replace_performance_threshold phải thuộc (0.5, 1.0], "
                f"nhận {self.snapshot_replace_performance_threshold}."
            )
        if (
            float(self.kl_p90_hard_limit) <= 0.0
            or float(self.kl_mean_hard_limit) <= 0.0
            or float(self.kl_median_hard_limit) <= 0.0
            or float(self.kl_soft_combined_threshold) <= 0.0
        ):
            raise ValueError("Các ngưỡng dừng sớm KL (cứng/mềm) phải > 0.")
        if (
            float(self.kl_soft_mean_weight) < 0.0
            or float(self.kl_soft_median_weight) < 0.0
            or float(self.kl_soft_p90_weight) < 0.0
            or (
                float(self.kl_soft_mean_weight)
                + float(self.kl_soft_median_weight)
                + float(self.kl_soft_p90_weight)
            )
            <= 0.0
        ):
            raise ValueError("Các trọng số KL mềm phải >= 0 và có tổng > 0.")
        if float(self.reward_scale) <= 0.0 or float(self.return_clip_value) <= 0.0:
            raise ValueError("reward_scale và return_clip_value phải > 0.")
        if int(self.periodic_snapshot_every_iterations) < 1 or int(self.snapshot_max_lifetime_iterations) < 1:
            raise ValueError("periodic_snapshot_every_iterations và snapshot_max_lifetime_iterations phải >= 1.")
        if not (0.5 < float(self.snapshot_evict_performance_threshold) <= 1.0):
            raise ValueError("snapshot_evict_performance_threshold phải thuộc (0.5, 1.0].")
        if float(self.log_prob_epsilon) < 0.0:
            raise ValueError(f"log_prob_epsilon phải >= 0, nhận {self.log_prob_epsilon}.")
        if float(self.max_ppo_ratio) < 1.0:
            raise ValueError(f"max_ppo_ratio phải >= 1.0, nhận {self.max_ppo_ratio}.")
        if not (0.0 < float(self.lr_restart_initial_fraction) <= 1.0):
            raise ValueError(f"lr_restart_initial_fraction phải thuộc (0, 1], nhận {self.lr_restart_initial_fraction}.")
        if float(self.lr_restart_multiplier) < 1.0:
            raise ValueError(f"lr_restart_multiplier phải >= 1.0, nhận {self.lr_restart_multiplier}.")
        if int(self.lr_restart_cycles) < 1:
            raise ValueError(f"lr_restart_cycles phải >= 1, nhận {self.lr_restart_cycles}.")
        if int(self.max_cycles_min) <= 0 or int(self.max_cycles_min) > int(self.max_cycles_max):
            raise ValueError(
                f"Cần 0 < max_cycles_min ({self.max_cycles_min}) <= max_cycles_max ({self.max_cycles_max})."
            )


MAPPO_CONFIG = MAPPOConfig()
