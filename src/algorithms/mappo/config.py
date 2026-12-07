"""Cấu hình tập trung cho MAPPO (`MAPPOConfig`, `MAPPO_CFG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.algorithms.mappo.net import MAPPONetworkConfig
from src.common.reward_shaper import RewardShaperConfig


@dataclass
class MAPPOConfig:
    """Cấu hình chuẩn cho MAPPO (Shared Actor + Centralized Dual-Value Critic)."""

    # Môi trường & Rollout
    num_envs: int = 4                           # Số môi trường song song
    max_cycles: int = 500                       # Số bước tối đa mặc định (dùng cho eval)
    max_cycles_min: int = 300                   # Độ dài trận tối thiểu khi train (400 - 100)
    max_cycles_max: int = 500                   # Độ dài trận tối đa khi train (400 + 100)
    rollout_len: int = 64                       # Độ dài mỗi rollout trên từng env
    state_pooling_size: int = 3                 # Nén Global State (45, 45, 7) -> (15, 15, 9) khớp STATE_CHANNELS=9

    # Kiến trúc mạng
    net: MAPPONetworkConfig = field(default_factory=MAPPONetworkConfig)

    # Dual-Value & PPO-Clip
    reward_alpha: float = 0.5                   # Trọng số kết hợp advantage: alpha * A_self + (1 - alpha) * A_team
    gamma: float = 0.99                         # Hệ số chiết khấu phần thưởng
    gae_lambda: float = 0.95                    # Hệ số làm mượt GAE
    lr_start: float = 3.5e-4                    # Learning rate khởi đầu cho Actor/Critic heads
    shared_lr: float = 1.5e-4                   # Learning rate khởi đầu riêng cho shared ObsEncoder (thấp hơn heads)
    lr_end: float = 1e-4                        # Learning rate cuối cho Actor/Critic heads sau khi decay
    ent_start: float = 0.015                    # Hệ số entropy khởi đầu
    ent_end: float = 0.003                      # Hệ số entropy cuối sau khi decay
    schedule_frac: float = 0.80                 # Tỉ lệ progress đầu thực hiện decay cho LR & entropy
    epochs: int = 4                             # Số epoch cập nhật mỗi rollout
    minibatch_steps: int = 8                    # Số bước (t, env) mỗi mini-batch (~8*81=648 agent slots)
    clip_eps: float = 0.2                       # Ngưỡng cắt PPO-Clip
    target_kl: float | None = 0.02              # Ngưỡng KL mục tiêu cho early stop PPO epoch (dừng khi > 1.5 * target_kl)
    adv_clip: float = 10.0                      # Ngưỡng clip advantage sau normalize (<= 0 để tắt)
    self_vf_coef: float = 0.5                   # Hệ số value loss cá nhân (c_s)
    team_vf_coef: float = 0.5                   # Hệ số value loss tập thể (c_t)
    max_grad_norm: float = 0.5                  # Ngưỡng cắt chuẩn gradient
    use_value_norm: bool = True                 # Chuẩn hóa mục tiêu Value bằng RunningValueNorm
    use_vflip_aug: bool = True                  # Tăng cường dữ liệu lật dọc đối xứng 50% trong PPO update

    # Định hình phần thưởng
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)

    # PFSP Self-Play & Heuristic theo thời gian (tuyệt đối không dùng base_policy_hard.pt)
    warmup_frac: float = 0.10                   # Tỉ lệ thời gian đầu chỉ đấu RandomPolicy; sau đó tắt hẳn RandomPolicy
    heuristic_full_hit_frac: float = 0.80       # Mốc progress mà heuristic đạt 100% đánh trúng (miss_rate = 0.0)
    heuristic_prob: float = 0.25                # Xác suất chọn Tactical Heuristic khi bắt đầu episode mới sau warmup
    snapshot_interval_sec: float = 110.0        # Chu kỳ lưu / đào thải snapshot theo thời gian thực (giây)
    win_trigger_threshold: float = 0.85         # Ngưỡng win-rate gần đây để kích hoạt thêm snapshot sớm
    win_trigger_window: int = 12                # Số episode gần nhất dùng tính recent win-rate
    win_trigger_min_episodes: int = 8           # Số episode tối thiểu trước khi kích hoạt win-rate trigger
    max_snapshots: int = 8                      # Số snapshot tối đa giữ trong pool

    # Đánh giá tất định định kỳ (B7 — không cập nhật buffer, tuyệt đối không dùng base_policy_hard.pt)
    eval_every_iters: int = 10                  # Chu kỳ chạy eval định kỳ theo iteration (0 = tắt)
    eval_episodes: int = 4                      # Số episode đánh giá deterministic mỗi chu kỳ
    eval_opponent: str = "random"               # Tên đối thủ eval trong PFSPPool.heuristics ('random', 'rush', ...)

    # Bộ đệm & Nhật ký
    buffer_device: str | torch.device = "cuda"  # Thiết bị lưu DualRolloutBuffer
    print_every: int = 5                        # Chu kỳ in log theo iteration

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.reward_alpha) <= 1.0):
            raise ValueError(f"reward_alpha phải nằm trong [0.0, 1.0], nhận {self.reward_alpha}.")
        if int(self.minibatch_steps) < 1:
            raise ValueError(f"minibatch_steps phải >= 1, nhận {self.minibatch_steps}.")
        if int(self.state_pooling_size) <= 1 or 45 % int(self.state_pooling_size) != 0:
            raise ValueError(
                f"state_pooling_size phải > 1 và là ước của 45 (để xuất state 9 kênh cho StateEncoder), "
                f"nhận {self.state_pooling_size}."
            )
        if not (0.0 <= float(self.warmup_frac) <= float(self.heuristic_full_hit_frac) <= 1.0):
            raise ValueError(
                f"Cần 0 <= warmup_frac ({self.warmup_frac}) <= heuristic_full_hit_frac ({self.heuristic_full_hit_frac}) <= 1."
            )
        if not (0.0 <= float(self.heuristic_prob) <= 1.0):
            raise ValueError(f"heuristic_prob phải nằm trong [0.0, 1.0], nhận {self.heuristic_prob}.")
        if not (0.0 < float(self.schedule_frac) <= 1.0):
            raise ValueError(f"schedule_frac phải nằm trong (0.0, 1.0], nhận {self.schedule_frac}.")
        if float(self.snapshot_interval_sec) <= 0.0:
            raise ValueError(f"snapshot_interval_sec phải > 0, nhận {self.snapshot_interval_sec}.")
        if float(self.shared_lr) <= 0.0 or float(self.lr_start) <= 0.0 or float(self.lr_end) <= 0.0:
            raise ValueError("shared_lr, lr_start và lr_end phải > 0.")
        if int(self.eval_every_iters) < 0 or int(self.eval_episodes) < 0:
            raise ValueError("eval_every_iters và eval_episodes phải >= 0.")
        if int(self.max_cycles_min) <= 0 or int(self.max_cycles_min) > int(self.max_cycles_max):
            raise ValueError(
                f"Cần 0 < max_cycles_min ({self.max_cycles_min}) <= max_cycles_max ({self.max_cycles_max})."
            )


MAPPO_CFG = MAPPOConfig()
