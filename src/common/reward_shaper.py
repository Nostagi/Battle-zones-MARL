"""`RewardShaperConfig`, `PreActionContext`, `PostActionContext` + `RewardShaper` theo `docs/environment/reward_design.md`."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from src.common.utils import DEVICE


@dataclass
class RewardShaperConfig:
    """Siêu tham số phần thưởng (reward mang dấu dương, penalty mang dấu âm; đặt 0.0 để tắt thành phần)."""

    # =========================================================
    # Reward ngoại sinh truyền cho môi trường battle_zones
    # (const KILL_REWARD = 5.0 cố định trong C++ engine)
    # =========================================================
    step_reward: float = -0.01             # s: thưởng mỗi bước sống (0.0 = tắt)
    dead_penalty: float = -2.0             # -c_dead: phạt khi bị tiêu diệt
    attack_penalty: float = -0.1           # -c_atk: chi phí mỗi hành động tấn công
    attack_opponent_reward: float = 0.6    # r_hit: thưởng khi đánh trúng địch

    # =========================================================
    # O — Phần thưởng kết quả trận (bắt buộc ở bước cuối T)
    # =========================================================
    outcome_reward: float = 10.0           # B: độ lớn thưởng thắng / phạt thua (0.0 = tắt)
    timeout_outcome_scale: float = 0.5     # rho in (0, 1): hệ số chênh lệch HP khi hết giờ

    # =========================================================
    # C — Thế năng tiếp xúc (Contact PBRS)
    # =========================================================
    contact_potential_reward: float = 0.03 # c_C: hệ số thế năng tiếp cận địch (0.0 = tắt)
    contact_d_max: float = 7.0             # d_max: khoảng cách quy ước khi không thấy địch
    contact_gamma: float = 0.99            # gamma: bằng hệ số chiết khấu của thuật toán

    # =========================================================
    # L — Thưởng hồi máu theo lượng HP thực tăng
    # =========================================================
    healing_reward: float = 0.5            # c_L: hệ số thưởng theo [x_{t+1} - x_t]_+ (0.0 = tắt)
    healing_hp_threshold: float = 0.6      # theta: chỉ thưởng khi x_t < theta

    # =========================================================
    # W — Phạt dồn cụm ở 4 ô cardinal
    # =========================================================
    crowding_penalty: float = -0.005       # -c_W: phạt tối đa khi 4 ô kề đều có đồng minh (0.0 = tắt)

    def env_reward_args(self) -> dict:
        """Bộ kwargs reward gốc truyền cho bz.parallel_env()."""
        return dict(
            step_reward=float(self.step_reward),
            dead_penalty=float(self.dead_penalty),
            attack_penalty=float(self.attack_penalty),
            attack_opponent_reward=float(self.attack_opponent_reward),
        )


# ============================================================
# Hằng số module-level (đặt cố định trên biến toàn cục DEVICE)
# ============================================================
OBS_SIZE = 13
CENTER = 6
N_CHANNELS = 7

# Tên kênh (channel) theo đúng thứ tự trong obs/state tensor (..., N_CHANNELS).
OBSTACLE, ALLY_PRESENCE, ALLY_HP, ENEMY_PRESENCE, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(N_CHANNELS)

# 4 hướng cardinal quanh tâm (trên, dưới, trái, phải) trên DEVICE.
CARDINAL_Y = torch.tensor([CENTER - 1, CENTER + 1, CENTER,     CENTER    ], device=DEVICE)
CARDINAL_X = torch.tensor([CENTER,     CENTER,     CENTER - 1, CENTER + 1], device=DEVICE)

# Bảng khoảng cách Chebyshev ||p - center||_inf kích thước (13, 13) trên DEVICE.
_coords = torch.arange(OBS_SIZE, device=DEVICE, dtype=torch.float32) - CENTER
CHEBYSHEV_DIST = torch.maximum(_coords[:, None].abs(), _coords[None, :].abs())
del _coords


# ============================================================
# Context (giữ nguyên cách khởi tạo, lưu trữ trực tiếp trên DEVICE)
# ============================================================
@dataclass
class PreActionContext:
    """Ngữ cảnh TRƯỚC khi gọi env.step() cho một môi trường (chỉ giữ obs & actions trên DEVICE)."""
    obs: torch.Tensor       # float32 (N, 13, 13, 7) — trạng thái sống suy ra trực tiếp từ tâm obs
    actions: torch.Tensor   # int64 (N,)

    def __post_init__(self):
        self.obs = torch.as_tensor(self.obs, dtype=torch.float32, device=DEVICE)
        self.actions = torch.as_tensor(self.actions, dtype=torch.long, device=DEVICE)

    @property
    def alive(self) -> torch.Tensor:
        """Mặt nạ bool (N,) suy ra từ HP bản thân tại tâm obs."""
        return self.obs[:, CENTER, CENTER, ALLY_HP] > 0.0


@dataclass
class PostActionContext:
    """Ngữ cảnh SAU khi gọi env.step() cho một môi trường (chỉ giữ dữ liệu cốt lõi trên DEVICE)."""
    obs: torch.Tensor          # float32 (N, 13, 13, 7)
    state: torch.Tensor        # float32 (45, 45, 7) — raw state từ env.state(team="red")
    raw_rewards: torch.Tensor  # float32 (N,) — phần thưởng thô từ env.step()
    done: bool = False         # True khi episode kết thúc (len(env.agents) == 0)

    alive: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        self.obs = torch.as_tensor(self.obs, dtype=torch.float32, device=DEVICE)
        self.state = torch.as_tensor(self.state, dtype=torch.float32, device=DEVICE)
        self.raw_rewards = torch.as_tensor(self.raw_rewards, dtype=torch.float32, device=DEVICE)
        self.alive = self.obs[:, CENTER, CENTER, ALLY_HP] > 0.0


# ============================================================
# RewardShaper
# ============================================================
class RewardShaper:
    """Bộ định hình phần thưởng outcome-driven (O + C + L + W) chạy trực tiếp trên DEVICE."""

    def __init__(self, cfg):
        self.cfg: RewardShaperConfig = cfg if isinstance(cfg, RewardShaperConfig) else cfg.reward

        self._outcome_reward = float(self.cfg.outcome_reward)
        self._timeout_outcome_scale = float(self.cfg.timeout_outcome_scale)

        self._contact_potential_reward = float(self.cfg.contact_potential_reward)
        self._contact_d_max = float(self.cfg.contact_d_max)
        self._contact_gamma = float(self.cfg.contact_gamma)

        self._healing_reward = float(self.cfg.healing_reward)
        self._healing_hp_threshold = float(self.cfg.healing_hp_threshold)

        self._crowding_penalty = float(self.cfg.crowding_penalty)

    @property
    def env_reward_args(self) -> dict:
        """kwargs reward gốc truyền cho bz.parallel_env() của mọi env trong MultiEnv."""
        return self.cfg.env_reward_args()

    @staticmethod
    def rewards_to_array(rewards: dict, agent_names: list[str]) -> np.ndarray:
        """dict reward của env -> mảng (N,) float32 theo thứ tự slot cố định `agent_names`."""
        return np.array([rewards.get(name, 0.0) for name in agent_names], dtype=np.float32)

    def _contact_phi(self, obs: torch.Tensor) -> torch.Tensor:
        """Thế năng tiếp xúc Phi_{i,t} = -d_{i,t} / d_max in [-1, -1/d_max]."""
        enemy_mask = obs[..., ENEMY_PRESENCE] > 0.5
        dist_grid = torch.where(enemy_mask, CHEBYSHEV_DIST, self._contact_d_max)
        min_dist = dist_grid.amin(dim=(1, 2))
        return -min_dist / self._contact_d_max

    @torch.no_grad()
    def compute_dual(
        self, pre: PreActionContext, post: PostActionContext
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tách phần thưởng thành 2 thành phần gốc `(r_self (N,), r_team ())` trên DEVICE.

        - `r_self`: phần thưởng cá nhân `R^env_{i,t} + alpha_{i,t}(C_{i,t} + L_{i,t} + W_{i,t})`.
        - `r_team`: phần thưởng tập thể `1[t=T] * O_T` (0.0 ở các bước chưa kết thúc).
        """
        pre_alive = pre.alive.to(dtype=torch.float32)
        r_self = post.raw_rewards * pre_alive

        # C: Thế năng tiếp xúc (Contact PBRS)
        if self._contact_potential_reward != 0.0:
            phi_pre = self._contact_phi(pre.obs)
            phi_post = self._contact_phi(post.obs)
            c_rew = self._contact_potential_reward * (self._contact_gamma * phi_post - phi_pre)
            r_self = r_self + pre_alive * c_rew

        # L: Thưởng hồi máu theo lượng HP thực tăng khi x_t < theta
        if self._healing_reward != 0.0:
            pre_hp = pre.obs[:, CENTER, CENTER, ALLY_HP]
            post_hp = post.obs[:, CENTER, CENTER, ALLY_HP]
            hp_gain = (post_hp - pre_hp).clamp(min=0.0)
            l_rew = self._healing_reward * hp_gain * (pre_hp < self._healing_hp_threshold).to(dtype=torch.float32)
            r_self = r_self + pre_alive * l_rew

        # W: Phạt dồn cụm khi có >= 2 đồng minh ở 4 ô cardinal
        if self._crowding_penalty != 0.0:
            n_adj = (post.obs[:, CARDINAL_Y, CARDINAL_X, ALLY_PRESENCE] > 0.5).sum(dim=1).to(dtype=torch.float32)
            w_pen = self._crowding_penalty * (n_adj - 1.0).clamp(min=0.0) / 3.0
            r_self = r_self + pre_alive * w_pen

        # O: Thưởng kết quả trận ở bước kết thúc T (scalar dùng chung cho toàn đội)
        r_team = torch.zeros((), dtype=torch.float32, device=DEVICE)
        if post.done and self._outcome_reward != 0.0:
            own_alive = int((post.state[..., ALLY_PRESENCE] > 0.5).sum().item())
            enemy_alive = int((post.state[..., ENEMY_PRESENCE] > 0.5).sum().item())
            if enemy_alive == 0 and own_alive > 0:
                outcome = self._outcome_reward
            elif own_alive == 0 and enemy_alive > 0:
                outcome = -self._outcome_reward
            elif own_alive > 0 and enemy_alive > 0:
                own_hp = post.state[..., ALLY_HP].sum()
                enemy_hp = post.state[..., ENEMY_HP].sum()
                adv = (own_hp - enemy_hp) / (own_hp + enemy_hp).clamp(min=1e-8)
                outcome = self._outcome_reward * self._timeout_outcome_scale * adv
            else:
                outcome = 0.0
            r_team = torch.as_tensor(outcome, dtype=torch.float32, device=DEVICE)

        return r_self, r_team

    @torch.no_grad()
    def compute(self, pre: PreActionContext, post: PostActionContext) -> torch.Tensor:
        """Tính R_{i,t} = r_self_{i,t} + alpha_{i,t} * r_team_t. Trả về Tensor (N,) float32 trên DEVICE."""
        r_self, r_team = self.compute_dual(pre, post)
        if post.done and self._outcome_reward != 0.0:
            pre_alive = pre.alive.to(dtype=torch.float32)
            return r_self + pre_alive * r_team
        return r_self

    __call__ = compute
