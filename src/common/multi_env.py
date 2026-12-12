"""`EnvBatch`, `StepResult` + `MultiEnv`: mô phỏng toàn bộ E môi trường rồi tính phần thưởng một thể theo batch."""

from __future__ import annotations

from dataclasses import dataclass

import battle_zones as bz
import numpy as np
import torch

from src.common.custom_utils import (
    STATE_DOWNSAMPLED_CHANNELS,
    act_policy_batch,
    preprocess_dual_state,
    stack_obs_into,
)
from src.common.reward_shaper import RewardShaper
from src.common.utils import DEVICE, Policy, TorchPolicy, team_names


@dataclass
class EnvBatch:
    """Ảnh chụp trạng thái đã đóng gói của toàn bộ E môi trường tại một bước thời gian."""

    obs_red: torch.Tensor       # float32 (E, N, 13, 13, 7) trên DEVICE
    alive_red: torch.Tensor     # float32 (E, N) trên DEVICE
    obs_blue: np.ndarray        # float32 (E, N, 13, 13, 7) trên CPU cho đối thủ
    alive_blue: np.ndarray      # float32 (E, N) trên CPU
    state_fine: torch.Tensor    # float32 (E, 15, 15, 9) trên DEVICE
    state_coarse: torch.Tensor  # float32 (E, 9, 9, 9) trên DEVICE


@dataclass
class StepResult:
    """Kết quả một bước mô phỏng đồng thời E môi trường với 1 luồng phần thưởng hợp nhất."""

    next_batch: EnvBatch
    rewards: torch.Tensor          # float32 (E, N) trên DEVICE
    dones: torch.Tensor            # float32 (E, N) trên DEVICE
    truncations: torch.Tensor      # float32 (E, N) trên DEVICE
    truncation_batch: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    finished_episodes: list[tuple[int, dict]]


class MultiEnv:
    """Quản lý E môi trường trong cùng tiến trình: mô phỏng toàn bộ rồi tính `RewardShaper` một thể."""

    def __init__(
        self,
        setting: str,
        seed: int,
        config,
        reward_shaper: RewardShaper | None = None,
    ):
        self.reward_shaper = reward_shaper if reward_shaper is not None else RewardShaper(config)
        self.envs: list[bz.BattleZonesParallelEnv] = [
            bz.parallel_env(
                setting,
                max_cycles=int(config.max_cycles),
                **self.reward_shaper.env_reward_args,
            )
            for _ in range(int(config.num_envs))
        ]
        self.num_envs = len(self.envs)
        self.episode_seeds = [int(seed) + env_index * 10000 for env_index in range(self.num_envs)]

        min_cycles = getattr(config, "max_cycles_min", None)
        max_cycles = getattr(config, "max_cycles_max", None)
        self._max_cycles_range: tuple[int, int] | None = (
            (int(min_cycles), int(max_cycles)) if (min_cycles is not None and max_cycles is not None) else None
        )
        self._max_cycles_rng = np.random.default_rng(int(seed) + 777)

        self.red_agents = team_names(self.envs[0], "red")
        self.blue_agents = team_names(self.envs[0], "blue")
        self.num_agents = len(self.red_agents)
        assert self.num_agents == 81, f"Expected 81 red agents, got {self.num_agents}"

        self.obs_shape = (13, 13, 7)
        self.state_fine_shape = (15, 15, STATE_DOWNSAMPLED_CHANNELS)
        self.state_coarse_shape = (9, 9, STATE_DOWNSAMPLED_CHANNELS)

        # Bộ đệm NumPy tái sử dụng: state toàn cục được nén ngay sau step/reset để giảm bộ nhớ lưu trữ
        self._obs_red_np = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)       # (E, N, 13, 13, 7)
        self._alive_red_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                      # (E, N)
        self._obs_blue_np = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)      # (E, N, 13, 13, 7)
        self._alive_blue_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                     # (E, N)
        self._state_fine_np = np.zeros((self.num_envs,) + self.state_fine_shape, dtype=np.float32)             # (E, 15, 15, 9)
        self._state_coarse_np = np.zeros((self.num_envs,) + self.state_coarse_shape, dtype=np.float32)         # (E, 9, 9, 9)

        self._post_obs_red_np = np.zeros((self.num_envs, self.num_agents) + self.obs_shape, dtype=np.float32)  # (E, N, 13, 13, 7)
        self._post_alive_red_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                 # (E, N)
        self._raw_rewards_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                    # (E, N)
        self._dones_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                          # (E, N)
        self._truncations_np = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)                    # (E, N)
        self._episode_heal_np = np.zeros((self.num_envs,), dtype=np.float32)                                   # (E,) tổng HP hồi phe đỏ trong episode
        self._episode_steps_np = np.zeros((self.num_envs,), dtype=np.int64)                                    # (E,) số step hiện tại của episode

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, env_index: int):
        return self.envs[env_index]

    def __iter__(self):
        return iter(self.envs)

    def agents(self, env_index: int) -> set[str]:
        return set(self.envs[env_index].agents)

    def state(self, env_index: int) -> np.ndarray:
        return np.asarray(self.envs[env_index].state(team="red"), dtype=np.float32)

    def get_kill_deaths(self) -> list[tuple[int, int]]:
        """Trả về danh sách `(red_kills, red_deaths)` hiện tại của từng environment."""
        output: list[tuple[int, int]] = []
        for env in self.envs:
            stats = env.get_stats()
            output.append((int(stats["red_kills"]), int(stats["red_deaths"])))
        return output

    def reset_env(self, env_index: int) -> None:
        """Reset một environment cụ thể và cập nhật bộ đệm obs/state nội bộ."""
        env = self.envs[env_index]
        if self._max_cycles_range is not None:
            min_cycles, max_cycles = self._max_cycles_range
            env.max_cycles = int(self._max_cycles_rng.integers(min_cycles, max_cycles + 1))
        obs_dict, _ = env.reset(seed=self.episode_seeds[env_index])
        self.episode_seeds[env_index] += 1
        live_agents = set(env.agents)
        stack_obs_into(obs_dict, self.red_agents, live_agents, self._obs_red_np[env_index], self._alive_red_np[env_index])
        stack_obs_into(obs_dict, self.blue_agents, live_agents, self._obs_blue_np[env_index], self._alive_blue_np[env_index])
        # Nén ngay raw state (45, 45, 7) thành state_fine (15, 15, 9) và state_coarse (9, 9, 9)
        raw_state = np.asarray(env.state(team="red"), dtype=np.float32)
        state_fine, state_coarse = preprocess_dual_state(raw_state)
        self._state_fine_np[env_index] = state_fine
        self._state_coarse_np[env_index] = state_coarse
        self._episode_heal_np[env_index] = 0.0
        self._episode_steps_np[env_index] = 0

    def reset_all(self) -> EnvBatch:
        """Reset toàn bộ E môi trường và trả về `EnvBatch` đầu tiên trên `DEVICE`."""
        for env_index in range(self.num_envs):
            self.reset_env(env_index)
        return self.current_batch()

    def current_batch(self) -> EnvBatch:
        """Đóng gói obs và dual-scale state đã nén hiện tại thành `EnvBatch` trên `DEVICE`."""
        return EnvBatch(
            obs_red=torch.tensor(self._obs_red_np, dtype=torch.float32, device=DEVICE),            # (E, N, 13, 13, 7)
            alive_red=torch.tensor(self._alive_red_np, dtype=torch.float32, device=DEVICE),        # (E, N)
            obs_blue=self._obs_blue_np.copy(),                                                     # (E, N, 13, 13, 7)
            alive_blue=self._alive_blue_np.copy(),                                                 # (E, N)
            state_fine=torch.tensor(self._state_fine_np, dtype=torch.float32, device=DEVICE),      # (E, 15, 15, 9)
            state_coarse=torch.tensor(self._state_coarse_np, dtype=torch.float32, device=DEVICE),  # (E, 9, 9, 9)
        )

    def _compute_opponent_actions(
        self,
        batch: EnvBatch,
        opponents: list[tuple[int | str | None, Policy]],
    ) -> np.ndarray:
        """Tính hành động phe xanh, gom micro-batch cho các env dùng chung cùng một `TorchPolicy`."""
        blue_actions = np.zeros((self.num_envs, self.num_agents), dtype=np.int32)
        policy_groups: dict[tuple, list[int]] = {}
        policy_objects: dict[tuple, Policy] = {}
        for env_index, (opponent_id, opponent_policy) in enumerate(opponents):
            group_key = (
                opponent_id,
                bool(getattr(opponent_policy, "det", False)),
                id(getattr(opponent_policy, "m", opponent_policy)),
            )
            policy_groups.setdefault(group_key, []).append(env_index)
            policy_objects[group_key] = opponent_policy

        for group_key, env_indices in policy_groups.items():
            opponent_policy = policy_objects[group_key]
            if len(env_indices) > 1 and (isinstance(opponent_policy, TorchPolicy) or hasattr(opponent_policy, "act_batch")):
                blue_actions[env_indices] = act_policy_batch(opponent_policy, batch.obs_blue[env_indices])
            else:
                for env_index in env_indices:
                    blue_actions[env_index] = opponent_policy.act(batch.obs_blue[env_index])
        return blue_actions

    def step_batch(
        self,
        batch: EnvBatch,
        actions_red: torch.Tensor | np.ndarray,
        opponents: list[tuple[int | str | None, Policy]],
    ) -> StepResult:
        """Simulate toàn bộ E môi trường trước, nén state ngay tại chỗ, rồi tính RewardShaper theo batch."""
        # Chuyển hành động phe đỏ về CPU int64 (E, N) và lấy hành động phe xanh (E, N)
        actions_red_np = torch.as_tensor(actions_red, dtype=torch.long).detach().cpu().numpy()
        actions_blue_np = self._compute_opponent_actions(batch, opponents)

        pre_obs_np = self._obs_red_np.copy()                    # (E, N, 13, 13, 7)
        episode_dones_np = np.zeros((self.num_envs,), dtype=bool)
        step_counts_np = np.zeros((self.num_envs,), dtype=np.int64)
        terminal_indices: list[int] = []
        terminal_raw_states: list[np.ndarray] = []              # K x (45, 45, 7) cho env có agent tử trận hoặc hết trận
        finished_episodes: list[tuple[int, dict]] = []

        truncation_indices: list[int] = []
        truncation_obs_list: list[np.ndarray] = []
        truncation_alive_list: list[np.ndarray] = []
        truncation_state_fine_list: list[np.ndarray] = []
        truncation_state_coarse_list: list[np.ndarray] = []

        # Pha 1: Mô phỏng tuần tự E môi trường và nén state ngay sau env.step()
        for env_index in range(self.num_envs):
            env = self.envs[env_index]
            action_dict = {
                name: int(action)
                for name, action, alive in zip(
                    self.blue_agents, actions_blue_np[env_index], batch.alive_blue[env_index]
                )
                if alive
            }
            action_dict.update(
                {
                    name: int(action)
                    for name, action, alive in zip(
                        self.red_agents, actions_red_np[env_index], self._alive_red_np[env_index]
                    )
                    if alive
                }
            )

            next_obs, rewards, _terminated, _truncated, _info = env.step(action_dict)
            self._episode_steps_np[env_index] += 1
            step_counts_np[env_index] = self._episode_steps_np[env_index]
            next_raw_state = np.asarray(env.state(team="red"), dtype=np.float32)  # (45, 45, 7)
            episode_done = len(env.agents) == 0
            live_post = next_obs.keys() if episode_done else set(env.agents)

            # Đọc obs (N, 13, 13, 7), alive (N,) và reward gốc (N,) vào bộ đệm hậu bước
            stack_obs_into(
                next_obs,
                self.red_agents,
                live_post,
                self._post_obs_red_np[env_index],
                self._post_alive_red_np[env_index],
            )
            self._raw_rewards_np[env_index] = RewardShaper.rewards_to_array(rewards, self.red_agents)

            # Tích lũy lượng HP hồi phục thực tế của cả đội đỏ trong bước hiện tại
            pre_hp = pre_obs_np[env_index, :, 6, 6, 2]
            post_hp = self._post_obs_red_np[env_index, :, 6, 6, 2]
            alive_pre_mask = pre_hp > 0.0
            if np.any(alive_pre_mask):
                self._episode_heal_np[env_index] += float(np.maximum(0.0, post_hp - pre_hp)[alive_pre_mask].sum())
            has_agent_death = bool(np.any(alive_pre_mask & (post_hp <= 0.0)))

            if episode_done or has_agent_death:
                terminal_indices.append(env_index)
                terminal_raw_states.append(next_raw_state)

            if episode_done:
                episode_dones_np[env_index] = True
                stats = env.get_stats()
                survival_hp = float(next_raw_state[..., 2].sum())
                stats["red_heal_total"] = float(self._episode_heal_np[env_index])
                stats["red_survival_hp"] = survival_hp
                stats["red_survival_hp_pct"] = 100.0 * survival_hp / max(1, int(stats["n_red"]))
                finished_episodes.append((env_index, stats))
                self._dones_np[env_index] = 1.0

                # Nếu hết giờ mà 2 đội còn sống, lưu trạng thái nén để bootstrap V(s_T)
                if stats["red_alive"] > 0 and stats["blue_alive"] > 0 and next_obs:
                    state_fine_trunc, state_coarse_trunc = preprocess_dual_state(next_raw_state)
                    self._truncations_np[env_index] = self._post_alive_red_np[env_index]
                    truncation_indices.append(env_index)
                    truncation_obs_list.append(self._post_obs_red_np[env_index].copy())
                    truncation_alive_list.append(self._post_alive_red_np[env_index].copy())
                    truncation_state_fine_list.append(state_fine_trunc)
                    truncation_state_coarse_list.append(state_coarse_trunc)
                else:
                    self._truncations_np[env_index] = 0.0

                self.reset_env(env_index)
            else:
                state_fine, state_coarse = preprocess_dual_state(next_raw_state)
                self._dones_np[env_index] = 1.0 - self._post_alive_red_np[env_index]
                self._truncations_np[env_index] = 0.0
                self._obs_red_np[env_index] = self._post_obs_red_np[env_index]
                self._alive_red_np[env_index] = self._post_alive_red_np[env_index]
                self._state_fine_np[env_index] = state_fine
                self._state_coarse_np[env_index] = state_coarse
                stack_obs_into(
                    next_obs,
                    self.blue_agents,
                    live_post,
                    self._obs_blue_np[env_index],
                    self._alive_blue_np[env_index],
                )

        # Pha 2: Tính phần thưởng hợp nhất (E, N) một lần trên DEVICE cho toàn batch
        terminal_states_array = np.stack(terminal_raw_states, axis=0) if terminal_raw_states else None
        rewards_tensor = self.reward_shaper.compute_batch(
            pre_obs=pre_obs_np,
            post_obs=self._post_obs_red_np,
            raw_rewards=self._raw_rewards_np,
            dones=episode_dones_np,
            done_states=terminal_states_array,
            done_indices=terminal_indices,
            episode_steps=step_counts_np,
        )

        # Đóng gói batch bootstrap (K, ...) cho các env bị cắt do timeout
        truncation_batch = None
        if truncation_indices:
            truncation_batch = (
                truncation_indices,
                torch.tensor(np.stack(truncation_obs_list, axis=0), dtype=torch.float32, device=DEVICE),           # (K, N, 13, 13, 7)
                torch.tensor(np.stack(truncation_alive_list, axis=0), dtype=torch.float32, device=DEVICE),         # (K, N)
                torch.tensor(np.stack(truncation_state_fine_list, axis=0), dtype=torch.float32, device=DEVICE),    # (K, 15, 15, 9)
                torch.tensor(np.stack(truncation_state_coarse_list, axis=0), dtype=torch.float32, device=DEVICE),  # (K, 9, 9, 9)
            )

        next_batch = self.current_batch()
        return StepResult(
            next_batch=next_batch,
            rewards=rewards_tensor,
            dones=torch.tensor(self._dones_np, dtype=torch.float32, device=DEVICE),
            truncations=torch.tensor(self._truncations_np, dtype=torch.float32, device=DEVICE),
            truncation_batch=truncation_batch,
            finished_episodes=finished_episodes,
        )

    def close(self) -> None:
        for env in self.envs:
            env.close()
