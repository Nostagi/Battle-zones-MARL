"""`EnvBatch` + `MultiEnv`: E môi trường battle_zones chạy song song qua multiprocessing + SharedMemory,
tính RewardShaper ngay trên CPU trong từng worker, và giữ toàn bộ pipeline huấn luyện trên GPU.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from multiprocessing import shared_memory

import battle_zones as bz
import numpy as np
import torch

from src.common.pfsp_pool import PFSPPool
from src.common.reward_shaper import PostActionContext, PreActionContext, RewardShaper
from src.common.utils import DEVICE, Policy, TorchPolicy, team_names


def _stack_obs_into(obs_dict, names, live, out_obs: np.ndarray, out_mask: np.ndarray) -> None:
    """Ghi trực tiếp obs và alive mask vào bộ đệm cấp phát sẵn để tránh malloc lặp."""
    out_obs.fill(0.0)
    out_mask.fill(0.0)
    for i, n in enumerate(names):
        if n in live:
            out_obs[i] = obs_dict[n]
            out_mask[i] = 1.0


def downsample_state(state, pooling_size: int = 3) -> np.ndarray:
    """Mean pooling (..., H, W, C) -> (..., H//p, W//p, C)."""
    arr = np.asarray(state, dtype=np.float32)
    H, W, C = arr.shape[-3], arr.shape[-2], arr.shape[-1]
    if H % pooling_size or W % pooling_size:
        raise ValueError(f"H={H}, W={W} không chia hết cho pooling_size={pooling_size}")
    h_out = H // pooling_size
    w_out = W // pooling_size
    return arr.reshape(*arr.shape[:-3], h_out, pooling_size, w_out, pooling_size, C).mean(axis=(-4, -2))


@dataclass
class EnvBatch:
    """Ảnh chụp trạng thái đã đóng gói của toàn bộ E môi trường tại một bước thời gian."""
    obs_red: torch.Tensor
    alive_red: torch.Tensor
    obs_blue: np.ndarray
    alive_blue: np.ndarray
    state: torch.Tensor


class _SingleEnvRunner:
    """Bộ chạy 1 môi trường `battle_zones` + `RewardShaper` hoàn toàn trên CPU với bộ đệm tái sử dụng."""

    def __init__(
        self,
        setting: str,
        seed: int,
        cfg,
        reward_shaper: RewardShaper | None = None,
    ):
        self.reward_shaper = reward_shaper if reward_shaper is not None else RewardShaper(cfg)
        self.env: bz.BattleZonesParallelEnv = bz.parallel_env(
            setting, max_cycles=cfg.max_cycles, **self.reward_shaper.env_reward_args
        )
        self.episode_seed = int(seed)
        self.pooling_size = int(cfg.state_pooling_size)

        self.red_agents = team_names(self.env, "red")
        self.blue_agents = team_names(self.env, "blue")
        self.num_agents = len(self.red_agents)
        assert self.num_agents == 81, f"Expected 81 red agents, got {self.num_agents}"

        self._pre_obs_red = np.zeros((self.num_agents, 13, 13, 7), dtype=np.float32)
        self._pre_alive_red = np.zeros((self.num_agents,), dtype=np.float32)
        self._pre_raw_state = np.zeros((45, 45, 7), dtype=np.float32)
        self._pre_actions = np.full((self.num_agents,), -1, dtype=np.int64)
        self._alive_blue = np.zeros((self.num_agents,), dtype=np.float32)

        self._post_obs_red = np.zeros((self.num_agents, 13, 13, 7), dtype=np.float32)
        self._post_alive_red = np.zeros((self.num_agents,), dtype=np.float32)
        self._raw_rewards_red = np.zeros((self.num_agents,), dtype=np.float32)
        self._dones_red = np.zeros((self.num_agents,), dtype=bool)
        self._red_actions_buf = np.full((self.num_agents,), -1, dtype=np.int64)

    def _live_post_red(
        self,
        next_obs: dict,
        terminated: dict[str, bool],
        episode_done: bool,
        any_truncated: bool,
        all_terminated: bool,
    ) -> set[str]:
        """Xác định chính xác tập `red_agents` còn sống ngay sau `env.step()`."""
        if not episode_done:
            return {a for a in self.env.agents if a.startswith("red") and a in next_obs}

        if any_truncated and not all_terminated:
            return {name for name in self.red_agents if name in next_obs and not terminated.get(name, True)}

        env = self.env
        if env.alive_counts()[0] == 0:
            return set()

        if hasattr(env, "handles") and hasattr(env, "env"):
            h0 = env.handles[0]
            if env.env.get_num(h0) > 0:
                ids = env.env.get_agent_id(h0)
                alive_flags = env.env.get_alive(h0)
                return {
                    env.possible_agents[int(i)]
                    for i, ok in zip(ids, alive_flags)
                    if ok and env.possible_agents[int(i)] in next_obs
                }
            return set()

        return {name for name in self.red_agents if name in next_obs and float(next_obs[name][6, 6, 2]) > 0.0}

    def reset_into(
        self,
        out_obs_red: np.ndarray,
        out_alive_red: np.ndarray,
        out_obs_blue: np.ndarray,
        out_alive_blue: np.ndarray,
        out_ds_state: np.ndarray,
    ) -> None:
        """Reset env và ghi trực tiếp trạng thái khởi đầu vào bộ đệm dùng chung."""
        obs_dict, _ = self.env.reset(seed=self.episode_seed)
        self.episode_seed += 1
        live = set(self.env.agents)

        _stack_obs_into(obs_dict, self.red_agents, live, self._pre_obs_red, self._pre_alive_red)
        _stack_obs_into(obs_dict, self.blue_agents, live, out_obs_blue, out_alive_blue)
        np.copyto(self._alive_blue, out_alive_blue)
        np.copyto(out_obs_red, self._pre_obs_red)
        np.copyto(out_alive_red, self._pre_alive_red)

        raw_state = self.env.state(team="red")
        np.copyto(self._pre_raw_state, raw_state)
        out_ds_state[:] = downsample_state(raw_state, self.pooling_size)
        self._pre_actions.fill(-1)

    def step_into(
        self,
        act_red: np.ndarray,
        act_blue: np.ndarray,
        out_obs_red: np.ndarray,
        out_alive_red: np.ndarray,
        out_obs_blue: np.ndarray,
        out_alive_blue: np.ndarray,
        out_ds_state: np.ndarray,
        out_rewards: np.ndarray,
        out_dones: np.ndarray,
        out_trunc_obs: np.ndarray,
        out_trunc_alive: np.ndarray,
        out_trunc_state: np.ndarray,
    ) -> tuple[bool, dict | None, bool]:
        """Thực thi 1 bước môi trường + RewardShaper trên CPU, tự reset nếu hết ván."""
        actions_all: dict[str, int] = {}
        pre_alive_red = self._pre_alive_red
        red_actions_arr = self._red_actions_buf
        for i, name in enumerate(self.red_agents):
            if pre_alive_red[i] > 0.5:
                a = int(act_red[i])
                actions_all[name] = a
                red_actions_arr[i] = a
            else:
                red_actions_arr[i] = -1

        alive_blue = self._alive_blue
        for i, name in enumerate(self.blue_agents):
            if alive_blue[i] > 0.5:
                actions_all[name] = int(act_blue[i])

        pre_ctx = PreActionContext(
            obs=self._pre_obs_red,
            state=self._pre_raw_state,
            pre_actions=self._pre_actions,
            alive_mask=pre_alive_red,
            actions=red_actions_arr,
        )

        next_obs, rewards, terminated, truncated, _info = self.env.step(actions_all)
        next_raw_state = self.env.state(team="red")

        episode_done = len(self.env.agents) == 0
        any_truncated = any(truncated.values())
        all_terminated = bool(terminated) and all(terminated.values())

        live_post_red = self._live_post_red(
            next_obs, terminated, episode_done, any_truncated, all_terminated
        )
        _stack_obs_into(next_obs, self.red_agents, live_post_red, self._post_obs_red, self._post_alive_red)

        raw_rew = self._raw_rewards_red
        for i, name in enumerate(self.red_agents):
            raw_rew[i] = float(rewards.get(name, 0.0))

        dones_red = self._dones_red
        if episode_done:
            dones_red.fill(True)
        else:
            for i, name in enumerate(self.red_agents):
                dones_red[i] = bool(terminated.get(name, True) or truncated.get(name, False))

        post_ctx = PostActionContext(
            obs=self._post_obs_red,
            state=next_raw_state,
            raw_rewards=raw_rew,
            dones=dones_red,
            alive_mask=self._post_alive_red,
        )
        out_rewards[:] = self.reward_shaper.compute(pre_ctx, post_ctx)
        out_dones[:] = dones_red

        if episode_done:
            stats = self.env.get_stats()
            has_trunc = False
            if any_truncated and not all_terminated:
                trunc_live_red = {
                    name
                    for name in self.red_agents
                    if name in next_obs and truncated.get(name, False) and not terminated.get(name, False)
                }
                if trunc_live_red:
                    _stack_obs_into(next_obs, self.red_agents, trunc_live_red, out_trunc_obs, out_trunc_alive)
                    out_trunc_state[:] = downsample_state(next_raw_state, self.pooling_size)
                    has_trunc = True

            self.reset_into(out_obs_red, out_alive_red, out_obs_blue, out_alive_blue, out_ds_state)
            return True, stats, has_trunc

        live_next = set(self.env.agents)
        np.copyto(self._pre_obs_red, self._post_obs_red)
        np.copyto(self._pre_alive_red, self._post_alive_red)
        np.copyto(self._pre_raw_state, next_raw_state)
        np.copyto(self._pre_actions, red_actions_arr)

        np.copyto(out_obs_red, self._post_obs_red)
        np.copyto(out_alive_red, self._post_alive_red)
        _stack_obs_into(next_obs, self.blue_agents, live_next, out_obs_blue, out_alive_blue)
        np.copyto(self._alive_blue, out_alive_blue)
        out_ds_state[:] = downsample_state(next_raw_state, self.pooling_size)
        return False, None, False

    def close(self) -> None:
        self.env.close()


def _env_worker_loop(
    env_idx: int,
    conn,
    setting: str,
    seed: int,
    cfg,
    reward_shaper: RewardShaper | None,
    shm_specs: list[tuple[str, tuple[int, ...], np.dtype]],
) -> None:
    """Vòng lặp worker process (spawn): cô lập hoàn toàn trên CPU, không tạo CUDA context."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)

    shms: list[shared_memory.SharedMemory] = []
    views: list[np.ndarray] = []
    for name, shape, dtype in shm_specs:
        shm = shared_memory.SharedMemory(name=name)
        shms.append(shm)
        views.append(np.ndarray(shape, dtype=dtype, buffer=shm.buf))

    (
        obs_red_arr,
        alive_red_arr,
        obs_blue_arr,
        alive_blue_arr,
        state_arr,
        rewards_arr,
        dones_arr,
        act_red_arr,
        act_blue_arr,
        trunc_obs_arr,
        trunc_alive_arr,
        trunc_state_arr,
    ) = views

    runner = _SingleEnvRunner(setting, seed, cfg, reward_shaper=reward_shaper)
    conn.send(("ready", runner.red_agents, runner.blue_agents))

    try:
        while True:
            cmd = conn.recv()
            if cmd == "step":
                res = runner.step_into(
                    act_red_arr[env_idx],
                    act_blue_arr[env_idx],
                    obs_red_arr[env_idx],
                    alive_red_arr[env_idx],
                    obs_blue_arr[env_idx],
                    alive_blue_arr[env_idx],
                    state_arr[env_idx],
                    rewards_arr[env_idx],
                    dones_arr[env_idx],
                    trunc_obs_arr[env_idx],
                    trunc_alive_arr[env_idx],
                    trunc_state_arr[env_idx],
                )
                conn.send(res)
            elif cmd == "reset":
                runner.reset_into(
                    obs_red_arr[env_idx],
                    alive_red_arr[env_idx],
                    obs_blue_arr[env_idx],
                    alive_blue_arr[env_idx],
                    state_arr[env_idx],
                )
                conn.send(None)
            elif cmd == "close":
                break
    finally:
        runner.close()
        for shm in shms:
            shm.close()
        conn.close()


class MultiEnv:
    """Quản lý đồng thời E môi trường qua worker processes + SharedMemory (hoặc in-process fallback) và bộ đệm đôi GPU."""

    def __init__(
        self,
        setting: str,
        seed: int,
        cfg,
        reward_shaper: RewardShaper | None = None,
    ):
        self.reward_shaper = reward_shaper if reward_shaper is not None else RewardShaper(cfg)
        self.num_envs = int(cfg.num_envs)
        self.pooling_size = int(cfg.state_pooling_size)
        can_spawn = _env_worker_loop.__module__ != "__main__"
        self.use_multiprocessing = bool(getattr(cfg, "use_multiprocessing", True)) and self.num_envs > 1 and can_spawn

        self.num_agents = 81
        self.obs_shape = (13, 13, 7)
        raw_h, raw_w, raw_c = (45, 45, 7)
        self.raw_state_shape = (raw_h, raw_w, raw_c)
        self.state_shape = (raw_h // self.pooling_size, raw_w // self.pooling_size, raw_c)

        self._closed = False
        self._shms: list[shared_memory.SharedMemory] = []
        self._conns: list = []
        self._procs: list = []
        self._runners: list[_SingleEnvRunner] = []

        specs: list[tuple[tuple[int, ...], np.dtype]] = [
            ((self.num_envs, self.num_agents, *self.obs_shape), np.dtype(np.float32)),   # obs_red
            ((self.num_envs, self.num_agents), np.dtype(np.float32)),                    # alive_red
            ((self.num_envs, self.num_agents, *self.obs_shape), np.dtype(np.float32)),   # obs_blue
            ((self.num_envs, self.num_agents), np.dtype(np.float32)),                    # alive_blue
            ((self.num_envs, *self.state_shape), np.dtype(np.float32)),                  # state (pooled)
            ((self.num_envs, self.num_agents), np.dtype(np.float32)),                    # rewards
            ((self.num_envs, self.num_agents), np.dtype(np.float32)),                    # dones
            ((self.num_envs, self.num_agents), np.dtype(np.int64)),                      # act_red
            ((self.num_envs, self.num_agents), np.dtype(np.int64)),                      # act_blue
            ((self.num_envs, self.num_agents, *self.obs_shape), np.dtype(np.float32)),   # trunc_obs
            ((self.num_envs, self.num_agents), np.dtype(np.float32)),                    # trunc_alive
            ((self.num_envs, *self.state_shape), np.dtype(np.float32)),                  # trunc_state
        ]

        arrays: list[np.ndarray] = []
        shm_specs: list[tuple[str, tuple[int, ...], np.dtype]] = []
        if self.use_multiprocessing:
            for shape, dtype in specs:
                nbytes = int(np.prod(shape)) * dtype.itemsize
                shm = shared_memory.SharedMemory(create=True, size=nbytes)
                self._shms.append(shm)
                arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
                arr.fill(0)
                arrays.append(arr)
                shm_specs.append((shm.name, shape, dtype))
        else:
            for shape, dtype in specs:
                arrays.append(np.zeros(shape, dtype=dtype))

        (
            self._obs_red_np,
            self._alive_red_np,
            self._obs_blue_np,
            self._alive_blue_np,
            self._state_np,
            self._rewards_np,
            self._dones_np,
            self._act_red_np,
            self._act_blue_np,
            self._trunc_obs_np,
            self._trunc_alive_np,
            self._trunc_state_np,
        ) = arrays

        self._cpu_obs_red = torch.from_numpy(self._obs_red_np)
        self._cpu_alive_red = torch.from_numpy(self._alive_red_np)
        self._cpu_state = torch.from_numpy(self._state_np)
        self._cpu_rewards = torch.from_numpy(self._rewards_np)
        self._cpu_dones = torch.from_numpy(self._dones_np)
        self._cpu_act_red = torch.from_numpy(self._act_red_np)

        self._gpu_slot = 0
        self._gpu_obs_red = [
            torch.zeros((self.num_envs, self.num_agents, *self.obs_shape), dtype=torch.float32, device=DEVICE),
            torch.zeros((self.num_envs, self.num_agents, *self.obs_shape), dtype=torch.float32, device=DEVICE),
        ]
        self._gpu_alive_red = [
            torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE),
            torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE),
        ]
        self._gpu_state = [
            torch.zeros((self.num_envs, *self.state_shape), dtype=torch.float32, device=DEVICE),
            torch.zeros((self.num_envs, *self.state_shape), dtype=torch.float32, device=DEVICE),
        ]
        self._gpu_rewards = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE)
        self._gpu_dones = torch.zeros((self.num_envs, self.num_agents), dtype=torch.float32, device=DEVICE)

        if self.use_multiprocessing:
            ctx = mp.get_context("spawn")
            try:
                for env_idx in range(self.num_envs):
                    p_conn, c_conn = ctx.Pipe()
                    proc = ctx.Process(
                        target=_env_worker_loop,
                        args=(env_idx, c_conn, setting, seed + env_idx * 10000, cfg, reward_shaper, shm_specs),
                        daemon=True,
                    )
                    proc.start()
                    c_conn.close()
                    self._conns.append(p_conn)
                    self._procs.append(proc)

                for p_conn in self._conns:
                    msg, red_names, blue_names = p_conn.recv()
                    assert msg == "ready"
                    self.red_agents = red_names
                    self.blue_agents = blue_names
            except Exception:
                self.close()
                raise
        else:
            self._runners = [
                _SingleEnvRunner(setting, seed + env_idx * 10000, cfg, reward_shaper=self.reward_shaper)
                for env_idx in range(self.num_envs)
            ]
            self.red_agents = self._runners[0].red_agents
            self.blue_agents = self._runners[0].blue_agents

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        self.close()

    def __getitem__(self, idx: int):
        if self.use_multiprocessing:
            raise RuntimeError("Không thể truy cập trực tiếp env con khi bật use_multiprocessing=True")
        return self._runners[idx].env

    def __iter__(self):
        if self.use_multiprocessing:
            raise RuntimeError("Không thể duyệt trực tiếp env con khi bật use_multiprocessing=True")
        return iter(r.env for r in self._runners)

    def agents(self, idx: int) -> set[str]:
        if self.use_multiprocessing:
            raise RuntimeError("Không thể gọi agents(idx) trực tiếp khi bật use_multiprocessing=True")
        return set(self._runners[idx].env.agents)

    def state(self, idx: int) -> np.ndarray:
        if self.use_multiprocessing:
            return self._state_np[idx].copy()
        return downsample_state(self._runners[idx].env.state(team="red"), self.pooling_size)

    def reset_env(self, idx: int) -> None:
        """Reset một môi trường cụ thể và cập nhật bộ đệm nội bộ."""
        if self.use_multiprocessing:
            self._conns[idx].send("reset")
            self._conns[idx].recv()
        else:
            self._runners[idx].reset_into(
                self._obs_red_np[idx],
                self._alive_red_np[idx],
                self._obs_blue_np[idx],
                self._alive_blue_np[idx],
                self._state_np[idx],
            )

    def _sync_batch_to_gpu(self, copy_rewards_dones: bool = False) -> EnvBatch:
        """Chép dữ liệu Red và State từ CPU sang bộ đệm đôi GPU đúng 1 lần và trả về EnvBatch."""
        slot = 1 - self._gpu_slot
        self._gpu_slot = slot
        non_blocking = DEVICE.type == "cuda"

        self._gpu_obs_red[slot].copy_(self._cpu_obs_red, non_blocking=non_blocking)
        self._gpu_alive_red[slot].copy_(self._cpu_alive_red, non_blocking=non_blocking)
        self._gpu_state[slot].copy_(self._cpu_state, non_blocking=non_blocking)
        if copy_rewards_dones:
            self._gpu_rewards.copy_(self._cpu_rewards, non_blocking=non_blocking)
            self._gpu_dones.copy_(self._cpu_dones, non_blocking=non_blocking)

        return EnvBatch(
            obs_red=self._gpu_obs_red[slot],
            alive_red=self._gpu_alive_red[slot],
            obs_blue=self._obs_blue_np,
            alive_blue=self._alive_blue_np,
            state=self._gpu_state[slot],
        )

    def reset_all(self) -> EnvBatch:
        """Reset toàn bộ E môi trường song song và trả về EnvBatch đầu tiên trên DEVICE."""
        if self.use_multiprocessing:
            for conn in self._conns:
                conn.send("reset")
            for conn in self._conns:
                conn.recv()
        else:
            for env_idx in range(self.num_envs):
                self.reset_env(env_idx)
        return self._sync_batch_to_gpu(copy_rewards_dones=False)

    def current_batch(self) -> EnvBatch:
        """Đóng gói trạng thái hiện tại thành EnvBatch mới trên DEVICE."""
        return self._sync_batch_to_gpu(copy_rewards_dones=False)

    def _select_blue_actions(
        self,
        batch: EnvBatch,
        opponents: list[tuple[int | None, Policy]],
    ) -> None:
        """Gom nhóm các env dùng chung `TorchPolicy` để suy luận 1 batch trên GPU; `RandomPolicy` chạy CPU."""
        torch_groups: dict[int, tuple[TorchPolicy, list[int]]] = {}
        for env_idx, (_opp_id, policy) in enumerate(opponents):
            if isinstance(policy, TorchPolicy):
                key = id(policy)
                if key not in torch_groups:
                    torch_groups[key] = (policy, [env_idx])
                else:
                    torch_groups[key][1].append(env_idx)
            else:
                self._act_blue_np[env_idx] = policy.act(batch.obs_blue[env_idx])

        for policy, idxs in torch_groups.values():
            if len(idxs) == 1:
                idx = idxs[0]
                self._act_blue_np[idx] = policy.act(batch.obs_blue[idx])
            elif hasattr(policy, "act_batch"):
                self._act_blue_np[idxs] = policy.act_batch(batch.obs_blue[idxs])
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(batch.obs_blue[idxs], dtype=torch.float32, device=policy.device)
                    flat = obs_t.reshape(-1, *obs_t.shape[-3:])
                    logits = policy.m(flat)
                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]
                    act = logits.argmax(-1) if policy.det else torch.distributions.Categorical(logits=logits).sample()
                    self._act_blue_np[idxs] = act.reshape(len(idxs), self.num_agents).cpu().numpy()

    def step_batch(
        self,
        batch: EnvBatch,
        actions_red: torch.Tensor | np.ndarray,
        opponents: list[tuple[int | None, Policy]],
        opponent_pool: PFSPPool,
        selfplay_enabled: bool,
        cfg,
    ):
        """Thực thi 1 bước song song trên E môi trường."""
        if isinstance(actions_red, torch.Tensor):
            self._cpu_act_red.copy_(actions_red.to(dtype=torch.long), non_blocking=False)
        else:
            np.copyto(self._act_red_np, np.asarray(actions_red, dtype=np.int64))

        self._select_blue_actions(batch, opponents)

        if self.use_multiprocessing:
            for conn in self._conns:
                conn.send("step")
            step_results = [conn.recv() for conn in self._conns]
        else:
            step_results = [
                self._runners[i].step_into(
                    self._act_red_np[i],
                    self._act_blue_np[i],
                    self._obs_red_np[i],
                    self._alive_red_np[i],
                    self._obs_blue_np[i],
                    self._alive_blue_np[i],
                    self._state_np[i],
                    self._rewards_np[i],
                    self._dones_np[i],
                    self._trunc_obs_np[i],
                    self._trunc_alive_np[i],
                    self._trunc_state_np[i],
                )
                for i in range(self.num_envs)
            ]

        finished_episodes: list[dict] = []
        trunc_indices: list[int] = []
        for env_idx, (ep_done, stats, has_trunc) in enumerate(step_results):
            if ep_done:
                assert stats is not None
                finished_episodes.append(stats)
                score = 1.0 if stats["winner"] == "red" else (0.5 if stats["winner"] == "draw" else 0.0)
                opponent_id = opponents[env_idx][0]
                opponent_pool.update_outcome(opponent_id, winning=score)
                if has_trunc:
                    trunc_indices.append(env_idx)
                opponents[env_idx] = opponent_pool.sample_opponent(
                    warmup_only=not selfplay_enabled,
                    random_prob=cfg.random_opponent_prob,
                )

        next_batch = self._sync_batch_to_gpu(copy_rewards_dones=True)

        trunc_batch = None
        if trunc_indices:
            idx_np = np.asarray(trunc_indices, dtype=np.int64)
            obs_tr = torch.from_numpy(self._trunc_obs_np[idx_np]).to(device=DEVICE, dtype=torch.float32)
            alive_tr = torch.from_numpy(self._trunc_alive_np[idx_np]).to(device=DEVICE, dtype=torch.float32)
            state_tr = torch.from_numpy(self._trunc_state_np[idx_np]).to(device=DEVICE, dtype=torch.float32)
            trunc_batch = (trunc_indices, obs_tr, alive_tr, state_tr)

        return next_batch, self._gpu_rewards, self._gpu_dones, trunc_batch, finished_episodes

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True

        for conn in self._conns:
            try:
                conn.send("close")
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()

        for proc in self._procs:
            try:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            except Exception:
                pass
        self._procs.clear()

        for runner in self._runners:
            try:
                runner.close()
            except Exception:
                pass
        self._runners.clear()

        for shm in self._shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()
