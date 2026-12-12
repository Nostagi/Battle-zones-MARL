"""Cấu hình tập trung cho MATRPO (`MATRPOConfig`, `MATRPO_CONFIG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.algorithms.matrpo.net import MATRPONetworkConfig
from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MATRPOConfig:
    """Cấu hình chuẩn cho MATRPO (Trust Region Policy Optimization với Centralized Q-Critic, CG & Line Search)."""

    # ───────── Môi trường & Rollout ─────────
    num_envs: int = 8
    rollout_length: int = 64
    max_cycles: int = 300
    max_cycles_min: int = 300
    max_cycles_max: int = 300

    # ───────── Kiến trúc mạng ─────────
    network: MATRPONetworkConfig = field(default_factory=MATRPONetworkConfig)

    # ───────── Centralized Q-Critic & GAE ─────────
    gamma: float = 0.99
    gae_lambda: float = 0.95
    q_advantage_blend: float = 0.5
    value_loss_coef: float = 1.0
    use_value_norm: bool = True

    # ───────── Trust Region Actor (Conjugate Gradient & Backtracking Line Search) ─────────
    max_kl: float = 0.015
    kl_p90_hard_limit: float = 0.06
    cg_iterations: int = 10
    cg_damping: float = 0.1
    cg_residual_tolerance: float = 1e-10
    line_search_max_backtracks: int = 10
    line_search_backtrack_coeff: float = 0.5
    line_search_accept_ratio: float = 0.1
    fvp_subsample_ratio: float = 0.5
    fvp_chunk_steps: int = 8
    log_prob_epsilon: float = 1e-8
    max_importance_ratio: float = 10.0
    advantage_clip: float = 10.0

    # ───────── Schedule Critic / Validity Learning Rate & Entropy ─────────
    critic_learning_rate_start: float = 5.0e-4
    critic_learning_rate_end: float = 1.5e-4
    validity_learning_rate: float = 3.0e-4
    lr_restart_initial_fraction: float = 0.14
    lr_restart_multiplier: float = 2.0
    lr_restart_cycles: int = 3
    entropy_coef_start: float = 0.015
    entropy_coef_end: float = 0.003
    schedule_fraction: float = 0.80

    # ───────── Cập nhật Q-Critic, Flip Augmentation & Auxiliary Objectives ─────────
    critic_epochs: int = 4
    minibatch_steps: int = 12
    critic_max_grad_norm: float = 0.5
    validity_loss_coef: float = 0.02
    invalid_mass_loss_coef: float = 0.01
    use_horizontal_flip_augmentation: bool = True
    use_vertical_flip_augmentation: bool = True
    flip_augmentation_sample_ratio: float = 0.5
    flip_augmentation_iteration_probability: float = 0.10

    # ───────── Định hình phần thưởng hợp nhất & Reward Scaling ─────────
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)
    use_reward_scaling: bool = True
    reward_scale: float = 0.4
    return_clip_value: float = 5.0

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
        if int(self.minibatch_steps) < 1 or int(self.fvp_chunk_steps) < 1:
            raise ValueError("minibatch_steps và fvp_chunk_steps phải >= 1.")
        if not (0.0 <= float(self.q_advantage_blend) <= 1.0):
            raise ValueError(f"q_advantage_blend phải thuộc [0.0, 1.0], nhận {self.q_advantage_blend}.")
        if float(self.max_kl) <= 0.0 or float(self.kl_p90_hard_limit) <= 0.0:
            raise ValueError("max_kl và kl_p90_hard_limit phải > 0.")
        if int(self.cg_iterations) < 1 or float(self.cg_damping) <= 0.0 or float(self.cg_residual_tolerance) <= 0.0:
            raise ValueError("Tham số Conjugate Gradient không hợp lệ.")
        if int(self.line_search_max_backtracks) < 1 or not (0.0 < float(self.line_search_backtrack_coeff) < 1.0):
            raise ValueError("Tham số Backtracking Line Search không hợp lệ.")
        if not (0.0 < float(self.fvp_subsample_ratio) <= 1.0):
            raise ValueError(f"fvp_subsample_ratio phải thuộc (0.0, 1.0], nhận {self.fvp_subsample_ratio}.")
        if not (0.0 <= float(self.warmup_fraction) <= float(self.heuristic_full_hit_fraction) <= 1.0):
            raise ValueError("Cần 0 <= warmup_fraction <= heuristic_full_hit_fraction <= 1.")
        if not (0.0 <= float(self.heuristic_opponent_ratio) <= 1.0):
            raise ValueError("heuristic_opponent_ratio phải thuộc [0.0, 1.0].")
        if not (0.0 <= float(self.flip_augmentation_sample_ratio) <= 1.0):
            raise ValueError("flip_augmentation_sample_ratio phải thuộc [0.0, 1.0].")
        if not (0.0 <= float(self.flip_augmentation_iteration_probability) <= 1.0):
            raise ValueError("flip_augmentation_iteration_probability phải thuộc [0.0, 1.0].")
        if not (0.0 < float(self.schedule_fraction) <= 1.0):
            raise ValueError("schedule_fraction phải thuộc (0.0, 1.0].")
        if float(self.critic_learning_rate_start) <= 0.0 or float(self.critic_learning_rate_end) <= 0.0:
            raise ValueError("critic_learning_rate_start và critic_learning_rate_end phải > 0.")
        if float(self.validity_learning_rate) <= 0.0:
            raise ValueError("validity_learning_rate phải > 0.")
        if int(self.critic_epochs) < 1 or float(self.critic_max_grad_norm) <= 0.0:
            raise ValueError("critic_epochs phải >= 1 và critic_max_grad_norm phải > 0.")
        if not (0.0 < float(self.pfsp_performance_ema_alpha) <= 1.0):
            raise ValueError("pfsp_performance_ema_alpha phải thuộc (0.0, 1.0].")
        if float(self.log_prob_epsilon) < 0.0 or float(self.max_importance_ratio) < 1.0:
            raise ValueError("log_prob_epsilon phải >= 0 và max_importance_ratio phải >= 1.0.")
        if float(self.reward_scale) <= 0.0 or float(self.return_clip_value) <= 0.0:
            raise ValueError("reward_scale và return_clip_value phải > 0.")
        if not (0.0 < float(self.lr_restart_initial_fraction) <= 1.0) or float(self.lr_restart_multiplier) < 1.0 or int(self.lr_restart_cycles) < 1:
            raise ValueError("Tham số Cosine Warm Restarts không hợp lệ.")
        if int(self.max_cycles_min) <= 0 or int(self.max_cycles_min) > int(self.max_cycles_max):
            raise ValueError("Cần 0 < max_cycles_min <= max_cycles_max.")


MATRPO_CONFIG = MATRPOConfig()
