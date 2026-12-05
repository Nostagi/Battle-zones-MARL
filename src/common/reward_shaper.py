"""`RewardShaperConfig`, `PreActionContext`, `PostActionContext` + `RewardShaper` — dùng chung cho mọi thuật toán."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class RewardShaperConfig:
    # =========================================================
    # Mixing factor
    # =========================================================

    team_reward_alpha: float = 0.10             # Tỉ lệ phần thưởng toàn đội (global)
    local_reward_alpha: float = 0.30            # Tỉ lệ phần thưởng từ đồng đội xung quanh (local)
    individual_reward_alpha: float = 0.60       # Tỉ lệ phần thưởng cá nhân (individual)

    reward_scale: float = 0.4                   # Nhân hệ số toàn cục trước khi clip
    reward_clip: Optional[float] = None         # Cắt về [-clip, +clip]; None = không cắt

    # =========================================================
    # Individual layer
    # =========================================================

    max_hp: float = 1.0

    # Base reward (từ env)
    # const KILL_REWARD = 5.0 (không thể thay đổi, tự scaling cho hợp lý với các reward khác)
    step_reward: float = 0.1
    dead_penalty: float = -1.0
    attack_penalty: float = -0.02
    attack_opponent_reward: float = 0.2

    healing_reward: float = 0.1                 # Heal: (green - red) * healing_reward * missing_hp
    healing_wound_threshold: float = 0.4        # Ngưỡng tối thiểu cho ReLU-shaped wound
    repeat_action_reward: float = 0.001         # Lặp lại action trước đó
    blocking_penalty: float = 0.002             # Phạt vì đứng chắn đường đồng đội

    # =========================================================
    # Local layer
    # =========================================================

    ally_heal_share: float = 0.15               # Hưởng sái từ hồi phục của đồng đội
    first_contact_reward: float = 0.02          # Reward khi phát hiện kẻ thù đầu tiên
    contact_increment_reward: float = 0.02      # Reward cho mỗi lần quan sát thấy kẻ thù tiếp theo
    ally_opposite_quadrant_reward: float = 0.01 # Thưởng cho việc quan sát trung gian: P = Q1*Q3 + Q2*Q4

    # =========================================================
    # Global layer
    # =========================================================

    map_control_reward: float = 0.10            # Thưởng bao phủ bản đồ

    def env_reward_args(self) -> dict:
        """Bộ kwargs reward gốc truyền cho bz.parallel_env() (không gồm kill_reward vì env không hỗ trợ)."""
        return dict(
            step_reward=float(self.step_reward),
            dead_penalty=float(self.dead_penalty),
            attack_penalty=float(self.attack_penalty),
            attack_opponent_reward=float(self.attack_opponent_reward),
        )


# ============================================================
# Hằng số module-level (trên CPU để worker không khởi tạo CUDA context)
# ============================================================
_CPU = torch.device("cpu")
OBS_SIZE = 13
CENTER = 6
STAY_ACTION = 6
N_CHANNELS = 7

# Tên kênh (channel) theo đúng thứ tự trong obs/state tensor (..., N_CHANNELS).
OBSTACLE, ALLY_PRESENCE, ALLY_HP, ENEMY_PRESENCE, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(N_CHANNELS)

# Mask bản thân tại tâm (loại self khỏi ally_presence trong obs).
SELF_MASK = torch.zeros((OBS_SIZE, OBS_SIZE), dtype=torch.bool, device=_CPU)
SELF_MASK[CENTER, CENTER] = True

# 4 hướng cardinal: trên, dưới, trái, phải — dùng fancy-index thay torch.stack.
CARDINAL_Y = torch.tensor([CENTER - 1, CENTER + 1, CENTER,     CENTER    ], device=_CPU)
CARDINAL_X = torch.tensor([CENTER,     CENTER,     CENTER - 1, CENTER + 1], device=_CPU)

# Quadrant masks (4, H, W). Thứ tự: Q0 top-right, Q1 top-left, Q2 bottom-left, Q3 bottom-right.
_axis = torch.arange(OBS_SIZE, device=_CPU)
QUADRANT_MASKS = torch.stack(
    [
        (_axis[:, None] < CENTER) & (_axis[None, :] > CENTER),   # top-right
        (_axis[:, None] < CENTER) & (_axis[None, :] < CENTER),   # top-left
        (_axis[:, None] > CENTER) & (_axis[None, :] < CENTER),   # bottom-left
        (_axis[:, None] > CENTER) & (_axis[None, :] > CENTER),   # bottom-right
    ],
    dim=0,
)
del _axis


# ============================================================
# Helper dùng chung
# ============================================================
def _split_obs(obs: torch.Tensor, exclude_self_ally: bool = True) -> Tuple[torch.Tensor, ...]:
    """Rã obs (N, H, W, C) thành tuple 7 tensor theo thứ tự channel const (đã chuẩn hoá dtype)."""
    ally_presence = obs[..., ALLY_PRESENCE].bool()
    if exclude_self_ally:
        self_mask = SELF_MASK if obs.device.type == "cpu" else SELF_MASK.to(obs.device)
        ally_presence = ally_presence & ~self_mask
    return (
        obs[..., OBSTACLE].bool(),
        ally_presence,
        obs[..., ALLY_HP].float(),
        obs[..., ENEMY_PRESENCE].bool(),
        obs[..., ENEMY_HP].float(),
        obs[..., RED_ZONE].float(),
        obs[..., GREEN_ZONE].float(),
    )


def _healing_value(channels: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    """+1 nếu green, -1 nếu red, 0 nếu thường; red ưu tiên khi cả hai cùng bật."""
    red = channels[RED_ZONE]
    green = channels[GREEN_ZONE]
    return green * (1.0 - red) - red


def _sum_pool(x: torch.Tensor, k: int) -> torch.Tensor:
    """Sum-pool (H, W) theo block (k, k). Yêu cầu H, W chia hết cho k."""
    h, w = x.shape[-2:]
    return x.reshape(h // k, k, w // k, k).sum(dim=(1, 3))


def _any_pool(x: torch.Tensor, k: int) -> torch.Tensor:
    """OR-pool bool (H, W) theo block (k, k). Yêu cầu H, W chia hết cho k."""
    h, w = x.shape[-2:]
    return x.reshape(h // k, k, w // k, k).any(dim=(1, 3))


# ============================================================
# Context
# ============================================================
@dataclass
class PreActionContext:
    """Ngữ cảnh TRƯỚC khi gọi env.step() cho MỘT môi trường (chỉ gồm dữ liệu red_agents)."""
    obs: torch.Tensor            # float32, shape (N, 13, 13, 7)
    state: torch.Tensor          # float32, shape (45, 45, 7)
    pre_actions: torch.Tensor    # int64, shape (N,)
    alive_mask: torch.Tensor     # float32, shape (N,)
    actions: torch.Tensor        # int64, shape (N,)
    device: torch.device | str | None = None

    def __post_init__(self):
        dev = (
            torch.device(self.device)
            if self.device is not None
            else (self.obs.device if isinstance(self.obs, torch.Tensor) else _CPU)
        )
        obs = torch.as_tensor(self.obs, dtype=torch.float32, device=dev)
        if obs.ndim != 4 or obs.shape[1:] != (OBS_SIZE, OBS_SIZE, N_CHANNELS):
            raise ValueError(
                f"PreActionContext.obs phải có shape (N, {OBS_SIZE}, {OBS_SIZE}, {N_CHANNELS}), nhận {tuple(obs.shape)}"
            )
        n = obs.shape[0]

        state = torch.as_tensor(self.state, dtype=torch.float32, device=dev)
        if state.ndim != 3 or state.shape[-1] != N_CHANNELS:
            raise ValueError(
                f"PreActionContext.state phải có shape (H, W, {N_CHANNELS}), nhận {tuple(state.shape)}"
            )

        pre_actions = torch.as_tensor(self.pre_actions, dtype=torch.long, device=dev)
        alive_mask = torch.as_tensor(self.alive_mask, dtype=torch.float32, device=dev)
        actions = torch.as_tensor(self.actions, dtype=torch.long, device=dev)
        for field_name, tensor in (("pre_actions", pre_actions), ("alive_mask", alive_mask), ("actions", actions)):
            if tensor.shape != (n,):
                raise ValueError(
                    f"PreActionContext.{field_name} phải có shape ({n},), nhận {tuple(tensor.shape)}"
                )

        self.device = dev
        self.obs = _split_obs(obs, exclude_self_ally=True)
        self.state = state
        self.pre_actions = pre_actions
        self.alive_mask = alive_mask
        self.actions = actions


@dataclass
class PostActionContext:
    """Ngữ cảnh SAU khi gọi env.step() cho MỘT môi trường (chỉ gồm dữ liệu red_agents)."""
    obs: torch.Tensor           # float32, shape (N, 13, 13, 7)
    state: torch.Tensor         # float32, shape (45, 45, 7)
    raw_rewards: torch.Tensor   # float32, shape (N,)
    dones: torch.Tensor         # bool, shape (N,)
    alive_mask: torch.Tensor | None = None
    device: torch.device | str | None = None

    healing_value: torch.Tensor = field(init=False, repr=False)
    post_alive: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        dev = (
            torch.device(self.device)
            if self.device is not None
            else (self.obs.device if isinstance(self.obs, torch.Tensor) else _CPU)
        )
        obs = torch.as_tensor(self.obs, dtype=torch.float32, device=dev)
        if obs.ndim != 4 or obs.shape[1:] != (OBS_SIZE, OBS_SIZE, N_CHANNELS):
            raise ValueError(
                f"PostActionContext.obs phải có shape (N, {OBS_SIZE}, {OBS_SIZE}, {N_CHANNELS}), nhận {tuple(obs.shape)}"
            )
        n = obs.shape[0]

        state = torch.as_tensor(self.state, dtype=torch.float32, device=dev)
        if state.ndim != 3 or state.shape[-1] != N_CHANNELS:
            raise ValueError(
                f"PostActionContext.state phải có shape (H, W, {N_CHANNELS}), nhận {tuple(state.shape)}"
            )

        raw_rewards = torch.as_tensor(self.raw_rewards, dtype=torch.float32, device=dev)
        dones = torch.as_tensor(self.dones, dtype=torch.bool, device=dev)
        if raw_rewards.shape != (n,):
            raise ValueError(
                f"PostActionContext.raw_rewards phải có shape ({n},), nhận {tuple(raw_rewards.shape)}"
            )
        if dones.shape != (n,):
            raise ValueError(
                f"PostActionContext.dones phải có shape ({n},), nhận {tuple(dones.shape)}"
            )

        channels = _split_obs(obs, exclude_self_ally=True)
        self.device = dev
        self.obs = channels
        self.state = state
        self.raw_rewards = raw_rewards
        self.dones = dones
        self.healing_value = _healing_value(channels)

        if self.alive_mask is not None:
            alive_mask = torch.as_tensor(self.alive_mask, dtype=torch.float32, device=dev)
            if alive_mask.shape != (n,):
                raise ValueError(
                    f"PostActionContext.alive_mask phải có shape ({n},), nhận {tuple(alive_mask.shape)}"
                )
            self.alive_mask = alive_mask
            self.post_alive = alive_mask > 0.5
        else:
            self.post_alive = channels[ALLY_HP][:, CENTER, CENTER] > 0


# ============================================================
# RewardShaper
# ============================================================
class RewardShaper:
    """Bộ định hình phần thưởng 3 lớp GẮN CHẶT vào MultiEnv."""

    def __init__(self, cfg):
        self.cfg: RewardShaperConfig = cfg if isinstance(cfg, RewardShaperConfig) else cfg.reward

        tot = (
            float(self.cfg.team_reward_alpha)
            + float(self.cfg.local_reward_alpha)
            + float(self.cfg.individual_reward_alpha)
        )
        if tot <= 0.0:
            raise ValueError("Tổng alpha phần thưởng phải > 0")
        self.global_alpha = float(self.cfg.team_reward_alpha) / tot
        self.local_alpha = float(self.cfg.local_reward_alpha) / tot
        self.individual_alpha = float(self.cfg.individual_reward_alpha) / tot

        self.reward_scale = float(self.cfg.reward_scale)
        self.reward_clip = None if self.cfg.reward_clip is None else float(self.cfg.reward_clip)

        self._max_hp = float(self.cfg.max_hp)
        self._healing_reward = float(self.cfg.healing_reward)
        self._healing_wound_threshold = float(self.cfg.healing_wound_threshold)
        self._repeat_action_reward = float(self.cfg.repeat_action_reward)
        self._blocking_penalty = float(self.cfg.blocking_penalty)

        self._first_contact_reward = float(self.cfg.first_contact_reward)
        self._contact_increment_reward = float(self.cfg.contact_increment_reward)
        self._opposite_quadrant_reward = float(self.cfg.ally_opposite_quadrant_reward)
        self._heal_share_scale = self._healing_reward * float(self.cfg.ally_heal_share)

        self._map_control_reward = float(self.cfg.map_control_reward)

    @property
    def env_reward_args(self) -> dict:
        """kwargs reward gốc truyền cho bz.parallel_env() của mọi env trong MultiEnv."""
        return self.cfg.env_reward_args()

    @staticmethod
    def rewards_to_array(rewards: dict, agent_names: list[str]) -> np.ndarray:
        """dict reward của env -> mảng (N,) theo thứ tự slot cố định `agent_names`."""
        return np.array([rewards.get(name, 0.0) for name in agent_names], dtype=np.float32)

    def _shape_wound(self, wound: torch.Tensor) -> torch.Tensor:
        """ReLU-style shaping cho wound ∈ [0, 1]."""
        t = self._healing_wound_threshold
        return torch.where(wound > 0.0, wound.clamp(min=t), torch.zeros_like(wound))

    def compute_individual(self, pre: PreActionContext, post: PostActionContext) -> torch.Tensor:
        """Self-healing (post, ReLU-shaped wound), repeat action (pre-actions), blocking penalty + offset (pre & post)."""
        post_obs = post.obs
        max_hp = self._max_hp
        pre_alive = pre.alive_mask > 0.5
        post_alive = post.post_alive

        self_wound_raw = ((max_hp - post_obs[ALLY_HP][:, CENTER, CENTER]) / max_hp).clamp(min=0.0)
        self_wound = self._shape_wound(self_wound_raw)
        rewards = post.healing_value[:, CENTER, CENTER] * self_wound * self._healing_reward * post_alive.float()

        repeated = pre_alive & (pre.pre_actions >= 0) & (pre.actions >= 0) & (pre.pre_actions == pre.actions)
        repeat_amount = self._repeat_action_reward
        repeat_value = torch.where(
            pre.actions == STAY_ACTION,
            torch.full_like(rewards, -repeat_amount),
            torch.full_like(rewards, repeat_amount),
        )
        rewards = rewards + torch.where(repeated, repeat_value, torch.zeros_like(rewards))

        dev = post_obs[ALLY_HP].device
        cy, cx = (CARDINAL_Y, CARDINAL_X) if dev.type == "cpu" else (CARDINAL_Y.to(dev), CARDINAL_X.to(dev))
        blocked_pre = pre.obs[OBSTACLE] | pre.obs[ALLY_PRESENCE] | pre.obs[ENEMY_PRESENCE]
        blocked_post = post_obs[OBSTACLE] | post_obs[ALLY_PRESENCE] | post_obs[ENEMY_PRESENCE]
        blocked_continuously = blocked_pre[:, cy, cx] & blocked_post[:, cy, cx]

        blocking_on = (blocked_continuously.any(dim=1) & pre_alive & post_alive).float()

        nearby_ally = post_obs[ALLY_PRESENCE][:, cy, cx]
        nearby_enemy = post_obs[ENEMY_PRESENCE][:, cy, cx]
        nearby_presence = nearby_ally | nearby_enemy
        nearby_hp = torch.where(
            nearby_ally,
            post_obs[ALLY_HP][:, cy, cx],
            post_obs[ENEMY_HP][:, cy, cx],
        ) * nearby_presence.float()
        max_nearby_hp = nearby_hp.max(dim=1).values
        has_neighbor = nearby_presence.any(dim=1).float()

        less_wound = ((max_hp - max_nearby_hp) / max_hp).clamp(0.0, 1.0) * has_neighbor
        rewards = rewards + blocking_on * self._blocking_penalty * (less_wound - 1.0)

        return rewards

    def compute_local_group(self, post: PostActionContext) -> torch.Tensor:
        """Heal contribute (ally side ReLU-shaped), observation (4), opposite quadrant (5) — tất cả post."""
        obs = post.obs
        healing_value = post.healing_value
        max_hp = self._max_hp

        ally_presence = obs[ALLY_PRESENCE]
        enemy_presence = obs[ENEMY_PRESENCE]

        ally_wound = self._shape_wound(((max_hp - obs[ALLY_HP]) / max_hp).clamp(min=0.0))
        enemy_wound = ((max_hp - obs[ENEMY_HP]) / max_hp).clamp(min=0.0)

        ally_heal = (healing_value * ally_wound * ally_presence).sum(dim=(1, 2))
        enemy_heal = (healing_value * enemy_wound * enemy_presence).sum(dim=(1, 2))
        rewards = (ally_heal - enemy_heal) * self._heal_share_scale

        num_allies = ally_presence.sum(dim=(1, 2)).float()
        num_enemies = enemy_presence.sum(dim=(1, 2)).float()
        first_r = self._first_contact_reward
        inc_r = self._contact_increment_reward

        ally_obs_r = torch.where(num_allies > 0, first_r + num_allies * inc_r, torch.zeros_like(num_allies))
        enemy_obs_r = torch.where(num_enemies > 0, first_r + num_enemies * inc_r, torch.zeros_like(num_enemies))
        rewards = rewards + (enemy_obs_r - ally_obs_r)

        q0 = ally_presence[:, :CENTER, CENTER + 1 :].any(dim=(1, 2))
        q1 = ally_presence[:, :CENTER, :CENTER].any(dim=(1, 2))
        q2 = ally_presence[:, CENTER + 1 :, :CENTER].any(dim=(1, 2))
        q3 = ally_presence[:, CENTER + 1 :, CENTER + 1 :].any(dim=(1, 2))
        paired = (q0 & q2).to(torch.float32) + (q1 & q3).to(torch.float32)
        rewards = rewards + paired * self._opposite_quadrant_reward

        return rewards * post.post_alive.float()

    def compute_global_team(self, post: PostActionContext) -> torch.Tensor:
        """Presence coverage reward (pooling k=3, 5) cho cả 2 đội trên toàn map."""
        state = post.state
        ally_presence = state[..., ALLY_PRESENCE].bool()
        enemy_presence = state[..., ENEMY_PRESENCE].bool()

        total = torch.zeros((), device=state.device, dtype=torch.float32)

        for k in (3, 5):
            ap = _any_pool(ally_presence, k)
            ep = _any_pool(enemy_presence, k)

            num_pools = ap.numel()
            net_presence = ap.sum().float() - ep.sum().float()

            total = total + net_presence / num_pools * self._map_control_reward

        n_agents = post.obs[ALLY_HP].shape[0]
        return total.expand(n_agents).clone()

    def compute_episode_end_kd_penalty(self, post: PostActionContext) -> torch.Tensor:
        """Phạt K/D tại bước cuối episode (`dones.all()`), an toàn khi `num_enemy_alive == 0`."""
        n_agents = post.obs[ALLY_HP].shape[0]
        state = post.state
        if not bool(post.dones.all()):
            return torch.zeros(n_agents, device=state.device, dtype=torch.float32)

        enemy_presence = state[..., ENEMY_PRESENCE].bool()
        num_enemy_alive = enemy_presence.sum().float()
        if num_enemy_alive > 0.0:
            ally_presence = state[..., ALLY_PRESENCE].bool()
            num_ally_alive = ally_presence.sum().float()
            penalty = -5.0 * (num_ally_alive / num_enemy_alive)
            return penalty.expand(n_agents).clone()

        return torch.zeros(n_agents, device=state.device, dtype=torch.float32)

    @torch.no_grad()
    def compute(self, pre: PreActionContext, post: PostActionContext) -> np.ndarray:
        """Trộn 3 lớp theo alpha, mask pre_alive/survivor, scale và clip. Trả về numpy (N,) float32."""
        pre_alive = (pre.alive_mask > 0.5).to(dtype=torch.float32)
        survivor = ((pre.alive_mask > 0.5) & post.post_alive).to(dtype=torch.float32)

        ind_reward = self.compute_individual(pre, post) * pre_alive
        reward_total = self.individual_alpha * (ind_reward + post.raw_rewards * pre_alive)
        if self.local_alpha > 0.0:
            reward_total = reward_total + self.local_alpha * (self.compute_local_group(post) * survivor)
        if self.global_alpha > 0.0:
            global_r = self.compute_global_team(post) * survivor
            if bool(post.dones.all()):
                global_r = global_r + self.compute_episode_end_kd_penalty(post) * pre_alive
            reward_total = reward_total + self.global_alpha * global_r

        reward_total = reward_total * self.reward_scale
        out = reward_total.numpy() if reward_total.device.type == "cpu" else reward_total.detach().cpu().numpy()
        out = out.astype(np.float32, copy=False)

        if self.reward_clip is not None:
            out = np.clip(out, -self.reward_clip, self.reward_clip)

        return out

    __call__ = compute
