"""`EnvBatch` + `MultiEnv`: E môi trường battle_zones chạy tuần tự trong cùng tiến trình,
tích hợp `RewardShaper` trực tiếp trên `DEVICE`.
"""

from __future__ import annotations

from dataclasses import dataclass

import battle_zones as bz
import numpy as np
import torch

from src.common.reward_shaper import PostActionContext, PreActionContext, RewardShaper
from src.common.utils import DEVICE, Policy, stack_obs, team_names


STATE_DOWNSAMPLED_CHANNELS = 9
_HP_CHANNEL_INDICES = (2, 4)  # own_hp (kênh 2) và enemy_hp (kênh 4)


def downsample_state(state, pooling_size: int = 3) -> np.ndarray:
    """Nén Global State (..., H, W, 7) -> (..., H//p, W//p, 9) tuyệt đối không padding.

    - 7 kênh đầu: mean pooling trên toàn bộ 7 kênh gốc
      [obstacle, own_presence, own_hp, enemy_presence, enemy_hp, red_zone, green_zone].
    - 2 kênh sau: max pooling cho 2 lớp HP [own_hp_max (kênh 2), enemy_hp_max (kênh 4)].
    """
    arr = np.asarray(state, dtype=np.float32)
    H, W, C = arr.shape[-3], arr.shape[-2], arr.shape[-1]
    if H % pooling_size or W % pooling_size:
        raise ValueError(f"H={H}, W={W} không chia hết cho pooling_size={pooling_size}")
    h_out = H // pooling_size
    w_out = W // pooling_size
    blocks = arr.reshape(*arr.shape[:-3], h_out, pooling_size, w_out, pooling_size, C)
    mean_pooled = blocks.mean(axis=(-4, -2))
    hp_max_pooled = blocks[..., _HP_CHANNEL_INDICES].max(axis=(-4, -2))
    return np.concatenate([mean_pooled, hp_max_pooled], axis=-1)


@dataclass
class EnvBatch:
    """Ảnh chụp trạng thái đã đóng gói của toàn bộ E môi trường tại một bước thời gian."""
    obs_red: torch.Tensor     # float32 (E, N, 13, 13, 7) trên DEVICE
    alive_red: torch.Tensor   # float32 (E, N) trên DEVICE
    obs_blue: np.ndarray      # float32 (E, N, 13, 13, 7) trên CPU cho đối thủ
    alive_blue: np.ndarray    # float32 (E, N) trên CPU
    state: torch.Tensor       # float32 (E, H', W', C_s) trên DEVICE (45x45x7 nếu pooling_size<=1, ngược lại 15x15x9)


@dataclass
class DualStepResult:
    """Kết quả 1 bước song song tách bạch phần thưởng và cờ kết thúc `self` / `team`."""
    next_batch: EnvBatch
    self_rewards: torch.Tensor     # (E, N) float32
    team_rewards: torch.Tensor     # (E,) float32
    self_dones: torch.Tensor       # (E, N) float32
    self_truncations: torch.Tensor # (E, N) float32
    team_dones: torch.Tensor       # (E,) float32
    team_truncations: torch.Tensor # (E,) float32
    trunc_batch: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor] | None
    finished_episodes: list[tuple[int, dict]]


class MultiEnv:
    """Quản lý đồng thời E môi trường tuần tự trong cùng tiến trình, gắn trực tiếp RewardShaper trên DEVICE."""

    def __init__(
        self,
        setting: str,
        seed: int,
        cfg,
        reward_shaper: RewardShaper | None = None,
    ):
        self.reward_shaper = reward_shaper if reward_shaper is not None else RewardShaper(cfg)
        self.envs: list[bz.BattleZonesParallelEnv] = [
            bz.parallel_env(setting, max_cycles=cfg.max_cycles, **self.reward_shaper.env_reward_args)
            for _ in range(cfg.num_envs)
        ]
        self.num_envs = len(self.envs)
        self.pooling_size = int(getattr(cfg, "state_pooling_size", 1))
        self.episode_seeds = [seed + env_idx * 10000 for env_idx in range(self.num_envs)]
        mc_min = getattr(cfg, "max_cycles_min", None)
        mc_max = getattr(cfg, "max_cycles_max", None)
        self._max_cycles_range: tuple[int, int] | None = (
            (int(mc_min), int(mc_max)) if (mc_min is not None and mc_max is not None) else None
        )
        self._max_cycles_rng = np.random.default_rng(seed + 777)

        self.red_agents = team_names(self.envs[0], "red")
        self.blue_agents = team_names(self.envs[0], "blue")
        self.num_agents = len(self.red_agents)
        assert self.num_agents == 81, f"Expected 81 red agents, got {self.num_agents}"

        self.obs_shape = (13, 13, 7)
        raw_h, raw_w = 45, 45
        if self.pooling_size <= 1:
            self.state_shape = (raw_h, raw_w, 7)
        else:
            self.state_shape = (raw_h // self.pooling_size, raw_w // self.pooling_size, STATE_DOWNSAMPLED_CHANNELS)

        # Trạng thái hiện hành của từng môi trường (cập nhật tuần tự trong vòng for)
        self._obs_envs: list[dict] = [{} for _ in range(self.num_envs)]
        self._state_envs: list[np.ndarray] = [
            np.zeros(self.state_shape, dtype=np.float32) for _ in range(self.num_envs)
        ]
        self._alive_red_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __getitem__(self, idx: int):
        return self.envs[idx]

    def __iter__(self):
        return iter(self.envs)

    def agents(self, idx: int) -> set[str]:
        return set(self.envs[idx].agents)

    def _format_state(self, raw_state: np.ndarray) -> np.ndarray:
        if self.pooling_size <= 1:
            return np.asarray(raw_state, dtype=np.float32)
        return downsample_state(raw_state, self.pooling_size)

    def state(self, idx: int) -> np.ndarray:
        return self._format_state(self.envs[idx].state(team="red"))

    def get_kill_deaths(self) -> list[tuple[int, int]]:
        """Trả về danh sách (red_kills, red_deaths) hiện tại của từng môi trường từ env.get_stats()."""
        out: list[tuple[int, int]] = []
        for env in self.envs:
            stats = env.get_stats()
            out.append((int(stats["red_kills"]), int(stats["red_deaths"])))
        return out

    def reset_env(self, idx: int) -> None:
        """Reset một môi trường cụ thể và cập nhật obs/state nội bộ."""
        env = self.envs[idx]
        if self._max_cycles_range is not None:
            lo, hi = self._max_cycles_range
            env.max_cycles = int(self._max_cycles_rng.integers(lo, hi + 1))
        obs_dict, _ = env.reset(seed=self.episode_seeds[idx])
        self.episode_seeds[idx] += 1
        self._obs_envs[idx] = obs_dict
        self._state_envs[idx] = self._format_state(env.state(team="red"))

    def reset_all(self) -> EnvBatch:
        """Reset toàn bộ E môi trường và trả về EnvBatch đầu tiên trên DEVICE."""
        for env_idx in range(self.num_envs):
            self.reset_env(env_idx)
        return self.current_batch()

    def current_batch(self) -> EnvBatch:
        """Đóng gói obs và state hiện tại của E môi trường thành 1 EnvBatch trên DEVICE."""
        obs_red = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)
        alive_red = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)
        obs_blue = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)
        alive_blue = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)

        for env_idx in range(self.num_envs):
            live_agents = self.agents(env_idx)
            obs_red[env_idx], alive_red[env_idx] = stack_obs(self._obs_envs[env_idx], self.red_agents, live_agents)
            obs_blue[env_idx], alive_blue[env_idx] = stack_obs(self._obs_envs[env_idx], self.blue_agents, live_agents)

        self._alive_red_np = alive_red
        return EnvBatch(
            obs_red=torch.tensor(obs_red, dtype=torch.float32, device=DEVICE),
            alive_red=torch.tensor(alive_red, dtype=torch.float32, device=DEVICE),
            obs_blue=obs_blue,
            alive_blue=alive_blue,
            state=torch.tensor(np.stack(self._state_envs, axis=0), dtype=torch.float32, device=DEVICE),
        )

    def _step_batch_impl(
        self,
        batch: EnvBatch,
        actions_red: torch.Tensor | np.ndarray,
        opponents: list[tuple[int | str | None, Policy]],
        dual_rewards: bool,
    ):
        actions_red_t = torch.as_tensor(actions_red, dtype=torch.long, device=DEVICE)
        actions_red_np = actions_red_t.detach().cpu().numpy()

        self_rewards_batch = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE)
        team_rewards_batch = torch.zeros((self.num_envs,), dtype=torch.float32, device=DEVICE)
        self_dones_batch = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE)
        self_trunc_batch = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE)
        team_dones_batch = torch.zeros((self.num_envs,), dtype=torch.float32, device=DEVICE)
        team_trunc_batch = torch.zeros((self.num_envs,), dtype=torch.float32, device=DEVICE)
        finished_episodes: list[tuple[int, dict]] = []

        trunc_indices: list[int] = []
        trunc_obs_list: list[torch.Tensor] = []
        trunc_alive_list: list[torch.Tensor] = []
        trunc_state_list: list[np.ndarray] = []

        next_obs_red_list: list[torch.Tensor] = []
        next_alive_red_list: list[torch.Tensor] = []
        next_alive_red_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)
        next_obs_blue_np = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)
        next_alive_blue_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)

        for env_idx in range(self.num_envs):
            env = self.envs[env_idx]
            _opponent_id, opponent_policy = opponents[env_idx]

            actions_blue = {
                name: int(act)
                for name, act, alive in zip(
                    self.blue_agents, opponent_policy.act(batch.obs_blue[env_idx]), batch.alive_blue[env_idx]
                )
                if alive
            }
            actions_red_dict = {
                name: int(act)
                for name, act, alive in zip(
                    self.red_agents, actions_red_np[env_idx], self._alive_red_np[env_idx]
                )
                if alive
            }

            pre_ctx = PreActionContext(
                obs=batch.obs_red[env_idx],
                actions=actions_red_t[env_idx],
            )

            next_obs, rewards, _terminated, _truncated, _info = env.step(actions_red_dict | actions_blue)
            next_raw_state = env.state(team="red")
            episode_done = len(env.agents) == 0

            live_post = next_obs.keys() if episode_done else set(env.agents)
            post_obs_red_np, post_alive_red_np = stack_obs(next_obs, self.red_agents, live_post)
            raw_rew = RewardShaper.rewards_to_array(rewards, self.red_agents)

            post_ctx = PostActionContext(
                obs=post_obs_red_np,
                state=next_raw_state,
                raw_rewards=raw_rew,
                done=episode_done,
            )
            if dual_rewards:
                r_self, r_team = self.reward_shaper.compute_dual(pre_ctx, post_ctx)
                self_rewards_batch[env_idx] = r_self
                team_rewards_batch[env_idx] = r_team
            else:
                self_rewards_batch[env_idx] = self.reward_shaper.compute(pre_ctx, post_ctx)

            if episode_done:
                stats = env.get_stats()
                finished_episodes.append((env_idx, stats))
                self_dones_batch[env_idx] = 1.0
                team_dones_batch[env_idx] = 1.0

                # Nếu bị cắt do hết max_cycles khi cả hai phe còn quân -> gom dữ liệu để bootstrap theo batch
                if stats["red_alive"] > 0 and stats["blue_alive"] > 0 and next_obs:
                    self_trunc_batch[env_idx] = post_ctx.alive.float()
                    if self.reward_shaper._outcome_reward == 0.0:
                        team_trunc_batch[env_idx] = 1.0
                    trunc_indices.append(env_idx)
                    trunc_obs_list.append(post_ctx.obs)
                    trunc_alive_list.append(post_ctx.alive.float())
                    trunc_state_list.append(self._format_state(next_raw_state))

                self.reset_env(env_idx)
                live_reset = self.agents(env_idx)
                reset_obs_red, reset_alive_red = stack_obs(self._obs_envs[env_idx], self.red_agents, live_reset)
                next_obs_blue_np[env_idx], next_alive_blue_np[env_idx] = stack_obs(
                    self._obs_envs[env_idx], self.blue_agents, live_reset
                )
                next_alive_red_np[env_idx] = reset_alive_red
                next_obs_red_list.append(torch.tensor(reset_obs_red, dtype=torch.float32, device=DEVICE))
                next_alive_red_list.append(torch.tensor(reset_alive_red, dtype=torch.float32, device=DEVICE))
            else:
                self_dones_batch[env_idx] = 1.0 - post_ctx.alive.float()
                self._obs_envs[env_idx] = next_obs
                self._state_envs[env_idx] = self._format_state(next_raw_state)
                next_alive_red_np[env_idx] = post_alive_red_np
                next_obs_red_list.append(post_ctx.obs)
                next_alive_red_list.append(post_ctx.alive.float())
                next_obs_blue_np[env_idx], next_alive_blue_np[env_idx] = stack_obs(
                    next_obs, self.blue_agents, live_post
                )

        trunc_batch = None
        if trunc_indices:
            trunc_batch = (
                trunc_indices,
                torch.stack(trunc_obs_list, dim=0),
                torch.stack(trunc_alive_list, dim=0),
                torch.tensor(np.stack(trunc_state_list, axis=0), dtype=torch.float32, device=DEVICE),
            )

        self._alive_red_np = next_alive_red_np
        next_batch = EnvBatch(
            obs_red=torch.stack(next_obs_red_list, dim=0),
            alive_red=torch.stack(next_alive_red_list, dim=0),
            obs_blue=next_obs_blue_np,
            alive_blue=next_alive_blue_np,
            state=torch.tensor(np.stack(self._state_envs, axis=0), dtype=torch.float32, device=DEVICE),
        )
        if dual_rewards:
            return DualStepResult(
                next_batch=next_batch,
                self_rewards=self_rewards_batch,
                team_rewards=team_rewards_batch,
                self_dones=self_dones_batch,
                self_truncations=self_trunc_batch,
                team_dones=team_dones_batch,
                team_truncations=team_trunc_batch,
                trunc_batch=trunc_batch,
                finished_episodes=finished_episodes,
            )
        return next_batch, self_rewards_batch, self_dones_batch, trunc_batch, finished_episodes

    def step_batch(
        self,
        batch: EnvBatch,
        actions_red: torch.Tensor | np.ndarray,
        opponents: list[tuple[int | str | None, Policy]],
    ):
        """Thực thi tuần tự 1 bước trên E môi trường (tương thích QMIX và giao diện cũ)."""
        return self._step_batch_impl(batch, actions_red, opponents, dual_rewards=False)

    def step_batch_dual(
        self,
        batch: EnvBatch,
        actions_red: torch.Tensor | np.ndarray,
        opponents: list[tuple[int | str | None, Policy]],
    ) -> DualStepResult:
        """Thực thi tuần tự 1 bước trên E môi trường, tách riêng `self_rewards (E,N)` và `team_rewards (E,)`."""
        return self._step_batch_impl(batch, actions_red, opponents, dual_rewards=True)

    def close(self) -> None:
        for env in self.envs:
            env.close()
