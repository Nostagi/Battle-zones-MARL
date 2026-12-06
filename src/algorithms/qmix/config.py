"""Cấu hình tập trung cho QMIX (`QMIXConfig`, `QMIX_CFG`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.common.reward_shaper import RewardShaperConfig


@dataclass
class QMIXConfig:
    """Cấu hình tập trung cho quá trình huấn luyện Double QMIX đa môi trường."""

    # Môi trường
    num_envs: int = 4                                      # Số môi trường chạy song song
    max_cycles: int = 500                                  # Số bước tối đa mỗi ván đấu
    state_pooling_size: int = 3                            # Hệ số nén state cho Mixer (45 -> 15)

    # Bộ đệm (Rollout / Replay / Mixed)
    buffer_type: str = "mixed"                             # Loại buffer: "rollout" | "replay" | "mixed"
    rollout_len: int = 64                                  # Độ dài mỗi rollout trên từng env
    buffer_device: str | torch.device = "cuda"             # Thiết bị lưu RolloutBuffer
    replay_capacity: int = 4096                            # Sức chứa tối đa FIFO của ReplayBuffer
    replay_device: str | torch.device = "cuda"             # Thiết bị lưu ReplayBuffer (tối ưu trên CUDA)
    replay_storage_dtype: str = "float16"                  # Kiểu lưu obs/state trong ReplayBuffer
    replay_steps_per_epoch: int | None = 512               # Số mẫu rút mỗi epoch cho ReplayBuffer
    mixed_batch_size: int = 512                            # Kích thước batch mỗi iteration của MixedBuffer (toàn bộ rollout + replay bù thêm)

    # Double QMIX & Tối ưu hóa (tham chiếu theo MAPPOConfig)
    gamma: float = 0.99                                    # Hệ số chiết khấu phần thưởng
    lr: float = 3e-4                                       # Learning rate khởi đầu
    lr_end: float | None = 1e-4                            # Learning rate cuối (None = cố định)
    epochs: int = 4                                        # Số epoch cập nhật mỗi rollout
    minibatch_size: int = 32                               # Kích thước minibatch (theo số env-step)
    tau: float = 0.005                                     # Hệ số cập nhật mềm mạng target (Polyak)
    ind_td_coef: float = 0.5                               # Trọng số Aux Individual TD loss
    eps_start: float = 1.0                                 # Epsilon khám phá khởi đầu
    eps_end: float = 0.05                                  # Epsilon khám phá cuối
    eps_decay_frac: float = 0.45                           # Tỉ lệ thời gian để epsilon giảm về eps_end
    max_grad_norm: float = 5.0                             # Ngưỡng cắt chuẩn gradient
    use_vflip_aug: bool = True                             # Bật tăng cường lật dọc đối xứng 50%
    greedy_logit: float = 25.0                             # Giá trị logit one-hot khi xuất TorchScript

    # Phần thưởng & Reward Shaping
    reward: RewardShaperConfig = field(default_factory=RewardShaperConfig)  # Cấu hình RewardShaper

    # PFSP Self-Play (tuyệt đối không dùng base_policy_hard.pt)
    warmup_frac: float = 0.1                               # Tỉ lệ thời gian đầu chỉ đấu RandomPolicy
    random_decay_mult: float = 3.0                         # Hệ số nhân warmup_frac để giảm tuyến tính random về 0
    snapshot_interval_iters: int = 20                      # Chu kỳ lưu snapshot theo iteration
    max_snapshots: int = 8                                 # Số snapshot tối đa giữ trong pool
    heuristic_count: int = 3                               # Số đối thủ heuristic được rút trong mỗi cửa sổ
    heuristic_window: int = 2                              # Số iteration của một cửa sổ phân bổ heuristic

    # Nhật ký
    print_every: int = 5                                   # Chu kỳ in log theo iteration


QMIX_CFG = QMIXConfig()
