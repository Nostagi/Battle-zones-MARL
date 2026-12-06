"""Cấu hình tập trung cho MAPPO (`MAPPOConfig`, `MAPPO_CFG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.algorithms.mappo.net import MAPPONetworkConfig
from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MAPPOConfig:
    """Cấu hình tập trung cho quá trình huấn luyện MAPPO đa môi trường."""

    # Môi trường & Rollout
    num_envs: int = 4                                      # Số môi trường chạy song song
    max_cycles: int = 500                                  # Số bước tối đa mỗi ván đấu
    rollout_len: int = 64                                  # Độ dài mỗi rollout trên từng env
    state_pooling_size: int = 3                            # Hệ số nén state toàn cục không padding (45 -> 15, 9 kênh)

    # Kiến trúc mạng (V0 modular)
    net: MAPPONetworkConfig = field(default_factory=MAPPONetworkConfig)

    # PPO & GAE
    gamma: float = 0.99                                    # Hệ số chiết khấu phần thưởng
    gae_lambda: float = 0.95                               # Hệ số làm mượt GAE
    lr: float = 3e-4                                       # Learning rate khởi đầu
    lr_end: float | None = 1e-4                            # Learning rate cuối (None = cố định)
    epochs: int = 4                                        # Số epoch cập nhật mỗi rollout
    minibatch_size: int = 2048                             # Kích thước minibatch (theo số agent)
    clip_eps: float = 0.2                                  # Ngưỡng cắt PPO-Clip
    ent_coef: float = 0.015                                # Hệ số thưởng entropy khởi đầu
    ent_end: float | None = 0.003                          # Hệ số thưởng entropy cuối (None = cố định)
    vf_coef: float = 0.5                                   # Trọng số loss Critic
    max_grad_norm: float = 0.5                             # Ngưỡng cắt chuẩn gradient

    # Phần thưởng & Reward Shaping
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)  # Cấu hình RewardShaper

    # PFSP Self-Play (tuyệt đối không dùng base_policy_hard.pt)
    warmup_frac: float = 0.1                               # Tỉ lệ thời gian đầu chỉ đấu RandomPolicy
    random_decay_mult: float = 3.0                         # Hệ số nhân warmup_frac để giảm tuyến tính random về 0 (cụ thể là decay trong 0.1 * 3)
    snapshot_interval_iters: int = 20                      # Chu kỳ lưu snapshot theo iteration
    max_snapshots: int = 8                                 # Số snapshot tối đa giữ trong pool
    heuristic_count: int = 1                               # Số đối thủ heuristic được rút trong mỗi cửa sổ
    heuristic_window: int = 2                              # Số iteration của một cửa sổ phân bổ heuristic

    # Bộ đệm & Nhật ký
    buffer_device: str | torch.device = "cuda"             # Thiết bị lưu RolloutBuffer
    print_every: int = 5                                   # Chu kỳ in log theo iteration


MAPPO_CFG = MAPPOConfig()
