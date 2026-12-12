"""`RewardShaperConfig`, `PreActionContext`, `PostActionContext` + `RewardShaper` hợp nhất một reward duy nhất."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from src.common.utils import DEVICE


@dataclass
class RewardShaperConfig:
    """Siêu tham số phần thưởng hợp nhất (đặt 0.0 để tắt thành phần tương ứng)."""

    # Công tắc tổng: True = dùng reward & shaping tùy chỉnh; False = chạy hoàn toàn trên raw reward gốc của môi trường
    use_custom_reward: bool = True

    # Phần thưởng ngoại sinh truyền cho môi trường battle_zones (KILL_REWARD = 5.0 cố định trong C++ engine)
    step_reward: float = -0.005
    dead_penalty: float = -2.0
    attack_penalty: float = -0.1
    attack_opponent_reward: float = 1.0

    # Phần thưởng kết quả trận ở bước kết thúc episode (phạt theo tỉ số khi timeout và chốt thắng/thua)
    outcome_reward: float = 10.0
    timeout_outcome_scale: float = 0.5

    # Thế năng tiếp xúc (Contact Potential-Based Reward Shaping)
    contact_potential_reward: float = 0.03
    contact_max_distance: float = 7.0
    contact_gamma: float = 0.99

    # Thưởng hồi máu theo lượng HP thực tăng khi HP trước bước thấp hơn ngưỡng (tăng biên độ & ngưỡng)
    healing_reward: float = 0.8
    healing_hp_threshold: float = 0.85

    # Phạt trực tiếp mỗi bước đứng trên vùng đỏ (RED_ZONE_CHANNEL)
    red_zone_penalty: float = -0.05

    # Phạt dồn cụm ở 4 ô lân cận cardinal
    crowding_penalty: float = -0.005

    def env_reward_args(self) -> dict[str, float]:
        """Bộ kwargs reward gốc truyền cho `battle_zones.parallel_env()`; trả về `{}` khi chạy raw reward."""
        if not self.use_custom_reward:
            return {}
        return {
            "step_reward": float(self.step_reward),
            "dead_penalty": float(self.dead_penalty),
            "attack_penalty": float(self.attack_penalty),
            "attack_opponent_reward": float(self.attack_opponent_reward),
        }


# ============================================================
# Hằng số module-level (đặt cố định trên biến toàn cục DEVICE)
# ============================================================
OBSERVATION_SIZE = 13
OBSERVATION_CENTER = 6
OBSERVATION_CHANNELS = 7

OBSTACLE_CHANNEL, ALLY_PRESENCE_CHANNEL, ALLY_HP_CHANNEL, ENEMY_PRESENCE_CHANNEL, ENEMY_HP_CHANNEL, RED_ZONE_CHANNEL, GREEN_ZONE_CHANNEL = range(
    OBSERVATION_CHANNELS
)

CARDINAL_ROWS = torch.tensor(
    [OBSERVATION_CENTER - 1, OBSERVATION_CENTER + 1, OBSERVATION_CENTER, OBSERVATION_CENTER],
    device=DEVICE,
)
CARDINAL_COLS = torch.tensor(
    [OBSERVATION_CENTER, OBSERVATION_CENTER, OBSERVATION_CENTER - 1, OBSERVATION_CENTER + 1],
    device=DEVICE,
)

_coords = torch.arange(OBSERVATION_SIZE, device=DEVICE, dtype=torch.float32) - OBSERVATION_CENTER
CHEBYSHEV_DISTANCE = torch.maximum(_coords[:, None].abs(), _coords[None, :].abs())
del _coords


@dataclass
class PreActionContext:
    """Ngữ cảnh TRƯỚC khi gọi `env.step()` cho một môi trường."""

    obs: torch.Tensor
    actions: torch.Tensor

    def __post_init__(self):
        self.obs = torch.as_tensor(self.obs, dtype=torch.float32, device=DEVICE)
        self.actions = torch.as_tensor(self.actions, dtype=torch.long, device=DEVICE)

    @property
    def alive_mask(self) -> torch.Tensor:
        """Mặt nạ bool `(N,)` suy ra từ HP bản thân tại tâm obs."""
        return self.obs[:, OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL] > 0.0


@dataclass
class PostActionContext:
    """Ngữ cảnh SAU khi gọi `env.step()` cho một môi trường; chỉ chuyển `state` lên DEVICE khi `done=True`."""

    obs: torch.Tensor
    state: torch.Tensor | np.ndarray | None
    raw_rewards: torch.Tensor
    done: bool = False
    episode_step: int | None = None

    alive_mask: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        self.obs = torch.as_tensor(self.obs, dtype=torch.float32, device=DEVICE)
        if self.state is not None:
            self.state = torch.as_tensor(self.state, dtype=torch.float32, device=DEVICE)
        self.raw_rewards = torch.as_tensor(self.raw_rewards, dtype=torch.float32, device=DEVICE)
        self.alive_mask = self.obs[:, OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL] > 0.0


class RewardShaper:
    """Bộ định hình phần thưởng hợp nhất chạy trực tiếp trên `DEVICE` theo batch `(E, N)`."""

    def __init__(self, config):
        self.config: RewardShaperConfig = (
            config if isinstance(config, RewardShaperConfig) else config.reward
        )
        self._use_custom_reward = bool(self.config.use_custom_reward)
        self._outcome_reward = float(self.config.outcome_reward)
        self._timeout_outcome_scale = float(self.config.timeout_outcome_scale)
        self._contact_potential_reward = float(self.config.contact_potential_reward)
        self._contact_max_distance = float(self.config.contact_max_distance)
        self._contact_gamma = float(self.config.contact_gamma)
        self._healing_reward = float(self.config.healing_reward)
        self._healing_hp_threshold = float(self.config.healing_hp_threshold)
        self._red_zone_penalty = float(self.config.red_zone_penalty)
        self._crowding_penalty = float(self.config.crowding_penalty)

    @property
    def env_reward_args(self) -> dict[str, float]:
        """kwargs reward gốc truyền cho `battle_zones.parallel_env()` của mọi environment."""
        return self.config.env_reward_args()

    @staticmethod
    def rewards_to_array(rewards: dict, agent_names: list[str]) -> np.ndarray:
        """Chuyển dict reward của environment thành mảng `(N,)` float32 theo thứ tự slot cố định."""
        return np.array([rewards.get(name, 0.0) for name in agent_names], dtype=np.float32)

    def _contact_potential(self, obs: torch.Tensor) -> torch.Tensor:
        """Thế năng tiếp xúc `-min_distance / contact_max_distance` trên tensor `(..., 13, 13, 7)`."""
        enemy_mask = obs[..., ENEMY_PRESENCE_CHANNEL] > 0.5
        distance_grid = torch.where(enemy_mask, CHEBYSHEV_DISTANCE, self._contact_max_distance)
        min_distance = distance_grid.amin(dim=(-2, -1))
        return -min_distance / self._contact_max_distance

    @torch.no_grad()
    def compute_batch(
        self,
        pre_obs: torch.Tensor | np.ndarray,
        post_obs: torch.Tensor | np.ndarray,
        raw_rewards: torch.Tensor | np.ndarray,
        dones: torch.Tensor | np.ndarray,
        done_states: torch.Tensor | np.ndarray | None = None,
        done_indices: list[int] | np.ndarray | None = None,
        episode_steps: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        """Tính 1 tensor phần thưởng hợp nhất `(E, N)` trên `DEVICE` sau khi simulate xong toàn bộ `E` environments."""
        del episode_steps
        pre_obs_tensor = torch.as_tensor(pre_obs, dtype=torch.float32, device=DEVICE)
        post_obs_tensor = torch.as_tensor(post_obs, dtype=torch.float32, device=DEVICE)
        rewards = torch.as_tensor(raw_rewards, dtype=torch.float32, device=DEVICE)

        # Mặt nạ còn sống trước bước [E, N]; lọc sạch phần thưởng của agent đã chết
        pre_alive_bool = pre_obs_tensor[..., OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL] > 0.0
        post_alive_bool = post_obs_tensor[..., OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL] > 0.0
        pre_alive_mask = pre_alive_bool.to(dtype=torch.float32)  # (E, N)
        rewards = rewards * pre_alive_mask
        if not self._use_custom_reward:
            return rewards

        # Bước 1: Thế năng tiếp cận dựa trên khoảng cách Chebyshev tới kẻ địch gần nhất
        if self._contact_potential_reward != 0.0:
            potential_pre = self._contact_potential(pre_obs_tensor)    # (E, N)
            potential_post = self._contact_potential(post_obs_tensor)  # (E, N)
            contact_reward = self._contact_potential_reward * (
                self._contact_gamma * potential_post - potential_pre
            )
            rewards = rewards + pre_alive_mask * contact_reward

        # Bước 2: Thưởng hồi phục HP thực tế khi máu trước bước còn thấp hơn ngưỡng
        if self._healing_reward != 0.0:
            pre_hp = pre_obs_tensor[..., OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL]    # (E, N)
            post_hp = post_obs_tensor[..., OBSERVATION_CENTER, OBSERVATION_CENTER, ALLY_HP_CHANNEL]  # (E, N)
            hp_gain = (post_hp - pre_hp).clamp(min=0.0)
            healing_bonus = (
                self._healing_reward
                * hp_gain
                * (pre_hp < self._healing_hp_threshold).to(dtype=torch.float32)
            )
            rewards = rewards + pre_alive_mask * healing_bonus

        # Bước 3: Phạt trực tiếp mỗi bước đứng trên vùng đỏ
        if self._red_zone_penalty != 0.0:
            on_red_zone = (
                post_obs_tensor[..., OBSERVATION_CENTER, OBSERVATION_CENTER, RED_ZONE_CHANNEL] > 0.5
            ).to(dtype=torch.float32)
            rewards = rewards + pre_alive_mask * post_alive_bool.to(dtype=torch.float32) * (
                self._red_zone_penalty * on_red_zone
            )

        # Bước 4: Phạt dồn cụm dựa theo số đồng minh ở 4 ô kề cardinal
        if self._crowding_penalty != 0.0:
            adjacent_allies = (
                post_obs_tensor[..., CARDINAL_ROWS, CARDINAL_COLS, ALLY_PRESENCE_CHANNEL] > 0.5
            ).sum(dim=-1).to(dtype=torch.float32)  # (E, N)
            crowding_cost = self._crowding_penalty * (adjacent_allies - 1.0).clamp(min=0.0) / 3.0
            rewards = rewards + pre_alive_mask * crowding_cost

        # Bước 5: Thưởng/phạt kết quả trận ở bước kết thúc episode (thắng/thua tuyệt đối và phạt theo tỉ số HP khi timeout)
        episode_done_bool = torch.as_tensor(dones, dtype=torch.bool, device=DEVICE)  # (E,)
        terminal_agent_mask = episode_done_bool.unsqueeze(-1) & pre_alive_bool       # (E, N)
        if done_indices is None:
            terminal_env_indices = torch.nonzero(episode_done_bool, as_tuple=False).reshape(-1)
        else:
            terminal_env_indices = torch.as_tensor(done_indices, dtype=torch.long, device=DEVICE).reshape(-1)

        if terminal_env_indices.numel() > 0 and self._outcome_reward != 0.0 and done_states is not None:
            states_done = torch.as_tensor(done_states, dtype=torch.float32, device=DEVICE)  # (K, 45, 45, 7)
            own_alive = (states_done[..., ALLY_PRESENCE_CHANNEL] > 0.5).sum(dim=(-2, -1))    # (K,)
            enemy_alive = (states_done[..., ENEMY_PRESENCE_CHANNEL] > 0.5).sum(dim=(-2, -1)) # (K,)
            own_hp = states_done[..., ALLY_HP_CHANNEL].sum(dim=(-2, -1))                     # (K,)
            enemy_hp = states_done[..., ENEMY_HP_CHANNEL].sum(dim=(-2, -1))                  # (K,)
            hp_advantage = (own_hp - enemy_hp) / (own_hp + enemy_hp).clamp(min=1e-8)         # (K,)
            outcome = torch.where(
                (enemy_alive == 0) & (own_alive > 0),
                torch.full_like(hp_advantage, self._outcome_reward),
                torch.where(
                    (own_alive == 0) & (enemy_alive > 0),
                    torch.full_like(hp_advantage, -self._outcome_reward),
                    torch.where(
                        (own_alive > 0) & (enemy_alive > 0),
                        self._outcome_reward * self._timeout_outcome_scale * hp_advantage,
                        torch.zeros_like(hp_advantage),
                    ),
                ),
            )  # (K,)
            rewards[terminal_env_indices] = rewards[terminal_env_indices] + (
                terminal_agent_mask[terminal_env_indices].to(dtype=torch.float32) * outcome.unsqueeze(-1)
            )

        return rewards

    @torch.no_grad()
    def compute(self, pre_context: PreActionContext, post_context: PostActionContext) -> torch.Tensor:
        """Tính phần thưởng hợp nhất `(N,)` cho một môi trường đơn lẻ."""
        needs_terminal_state = post_context.done and post_context.state is not None
        done_states = post_context.state.unsqueeze(0) if needs_terminal_state else None
        rewards = self.compute_batch(
            pre_obs=pre_context.obs.unsqueeze(0),
            post_obs=post_context.obs.unsqueeze(0),
            raw_rewards=post_context.raw_rewards.unsqueeze(0),
            dones=np.array([post_context.done], dtype=bool),
            done_states=done_states,
            done_indices=[0] if needs_terminal_state else [],
        )
        return rewards.squeeze(0)

    __call__ = compute
