"""Các hàm tiện ích mở rộng (có thể chỉnh sửa tự do) và được đồng bộ trực tiếp vào mục `## 6` của notebook.

Tách biệt hoàn toàn khỏi `src/common/utils.py` (vốn chỉ chứa các hàm bất biến ngoài mục `## 5` và `## 6`)
để đảm bảo đồng bộ sang notebook không bị thiếu ký hiệu như `stack_obs_into` hay `act_policy_batch`.
"""

from __future__ import annotations

import numpy as np
import torch

from src.common.utils import Policy, TorchPolicy

STATE_DOWNSAMPLED_CHANNELS = 9
STATE_FINE_POOL_SIZE = 3
STATE_COARSE_POOL_SIZE = 5
_HP_CHANNEL_INDICES = (2, 4)


def stack_obs_into(
    obs_dict: dict[str, np.ndarray],
    agent_names: list[str],
    live_agents: set[str] | object,
    out_obs: np.ndarray,
    out_mask: np.ndarray,
) -> None:
    """Ghi trực tiếp obs `(N, 13, 13, 7)` và alive mask `(N,)` vào bộ đệm cấp phát sẵn để tránh malloc lặp."""
    out_obs.fill(0.0)
    out_mask.fill(0.0)
    for agent_index, agent_name in enumerate(agent_names):
        if agent_name in live_agents:
            out_obs[agent_index] = obs_dict[agent_name]
            out_mask[agent_index] = 1.0


@torch.no_grad()
def act_policy_batch(policy: Policy, obs_batch: np.ndarray) -> np.ndarray:
    """Suy luận gộp nhiều môi trường `(K, N, 13, 13, 7) -> (K, N)` ngay cả với `TorchPolicy` gốc từ notebook."""
    if hasattr(policy, "act_batch"):
        return policy.act_batch(obs_batch)
    if isinstance(policy, TorchPolicy) or (
        hasattr(policy, "m") and hasattr(policy, "device") and hasattr(policy, "det")
    ):
        obs_array = np.asarray(obs_batch, dtype=np.float32) if not isinstance(obs_batch, torch.Tensor) else obs_batch
        batch_shape = tuple(obs_array.shape[:-3])
        is_empty = (obs_array.numel() == 0) if isinstance(obs_array, torch.Tensor) else (obs_array.size == 0)
        if is_empty:
            return np.zeros(batch_shape, dtype=np.int64)
        obs_tensor = torch.as_tensor(obs_array, dtype=torch.float32, device=policy.device)  # (K, N, 13, 13, 7)
        flat_obs = obs_tensor.reshape(-1, *obs_tensor.shape[-3:])                          # (K*N, 13, 13, 7)
        logits = policy.m(flat_obs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        actions = logits.argmax(-1) if policy.det else torch.distributions.Categorical(logits=logits).sample()
        return actions.reshape(batch_shape).cpu().numpy()
    return np.stack([policy.act(obs_single) for obs_single in obs_batch], axis=0)


def downsample_state(state, pooling_size: int = 3) -> np.ndarray:
    """Nén Global State `(..., H, W, 7)` về `(..., H//p, W//p, 9)` (7 kênh mean + 2 kênh max HP)."""
    array = np.asarray(state, dtype=np.float32)
    height, width, channels = array.shape[-3], array.shape[-2], array.shape[-1]
    if height % pooling_size or width % pooling_size:
        raise ValueError(f"height={height}, width={width} không chia hết cho pooling_size={pooling_size}")
    height_out = height // pooling_size
    width_out = width // pooling_size
    # Tách từng ô thành khối p x p để gộp đồng thời mean (7 kênh) và max HP (2 kênh)
    blocks = array.reshape(*array.shape[:-3], height_out, pooling_size, width_out, pooling_size, channels)
    mean_pooled = blocks.mean(axis=(-4, -2))
    hp_max_pooled = blocks[..., _HP_CHANNEL_INDICES].max(axis=(-4, -2))
    return np.concatenate([mean_pooled, hp_max_pooled], axis=-1)


def preprocess_dual_state(raw_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nén ngay sau mô phỏng thành 2 mức độ phân giải: `(15, 15, 9)` và `(9, 9, 9)`."""
    state_fine = downsample_state(raw_state, pooling_size=STATE_FINE_POOL_SIZE)      # (15, 15, 9)
    state_coarse = downsample_state(raw_state, pooling_size=STATE_COARSE_POOL_SIZE)  # (9, 9, 9)
    return state_fine, state_coarse
