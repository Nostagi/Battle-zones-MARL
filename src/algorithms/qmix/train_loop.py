"""Vòng lặp huấn luyện một setting (`train_one_setting`) cho QMIX: rollout -> Double QMIX update, có kiểm soát ngân sách."""

from __future__ import annotations

import time

import numpy as np
import torch

from src.algorithms.qmix.config import QMIXConfig, QMIX_CFG
from src.algorithms.qmix.net import QMIXBundle, QToLogits
from src.algorithms.qmix.trainer import QMIXTrainer
from src.common.buffers.base import BaseBuffer
from src.common.buffers.mixed_buffer import MixedBuffer
from src.common.buffers.replay_buffer import ReplayBuffer
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.buffers.multi_env import MultiEnv
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, seed_everything

HEURISTIC_MISS_START = 0.90  # Tỉ lệ đánh trượt khởi đầu của Tactical Policy (90% miss / 10% trúng)
HEURISTIC_MISS_END = 0.0     # Tỉ lệ đánh trượt cuối phase heuristic (0% miss / 100% trúng)


def _build_qmix_buffer(envs: MultiEnv, cfg: QMIXConfig) -> BaseBuffer:
    """Khởi tạo buffer theo tùy chọn `cfg.buffer_type` (`rollout`, `replay`, `mixed`)."""
    buffer_device = cfg.buffer_device if cfg.buffer_device is not None else DEVICE
    buf_type = str(cfg.buffer_type).lower()
    if buf_type == "rollout":
        return RolloutBuffer(
            rollout_len=cfg.rollout_len,
            num_envs=cfg.num_envs,
            num_agents=envs.num_agents,
            obs_shape=envs.obs_shape,
            state_shape=envs.state_shape,
            device=buffer_device,
        )
    if buf_type == "replay":
        steps_per_epoch = (
            cfg.replay_steps_per_epoch
            if cfg.replay_steps_per_epoch is not None
            else cfg.rollout_len * cfg.num_envs
        )
        return ReplayBuffer(
            capacity=cfg.replay_capacity,
            num_envs=cfg.num_envs,
            num_agents=envs.num_agents,
            obs_shape=envs.obs_shape,
            state_shape=envs.state_shape,
            device=cfg.replay_device if cfg.replay_device is not None else buffer_device,
            storage_dtype=cfg.replay_storage_dtype,
            steps_per_epoch=steps_per_epoch,
        )
    if buf_type == "mixed":
        return MixedBuffer(
            rollout_len=cfg.rollout_len,
            num_envs=cfg.num_envs,
            num_agents=envs.num_agents,
            batch_size=cfg.mixed_batch_size,
            replay_capacity=cfg.replay_capacity,
            obs_shape=envs.obs_shape,
            state_shape=envs.state_shape,
            rollout_device=buffer_device,
            replay_device=cfg.replay_device if cfg.replay_device is not None else buffer_device,
            storage_dtype=cfg.replay_storage_dtype,
        )
    raise ValueError(f"buffer_type không hợp lệ: {cfg.buffer_type!r}. Chọn 'rollout', 'replay' hoặc 'mixed'.")


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: QMIXConfig = QMIX_CFG):
    seed_everything(seed)
    num_envs = cfg.num_envs
    rollout_len = cfg.rollout_len

    envs = MultiEnv(setting, seed, cfg)
    model = QMIXBundle(n_agents=envs.num_agents)
    trainer = QMIXTrainer(model, cfg, device=DEVICE)
    opponent_pool = PFSPPool(seed, max_snapshots=cfg.max_snapshots)
    buffer = _build_qmix_buffer(envs, cfg)

    batch = envs.reset_all()
    zero_log_probs = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)
    zero_values = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)

    start = time.monotonic()
    deadline = start + budget_seconds
    now = start
    estimate_elapse = 0.0
    last_snap_iter = 0
    warmup_ended = False
    heuristic_ended = False
    iteration = 0
    env_steps = 0
    history = []
    episodes = []

    try:
        while now + max(2.5, estimate_elapse) < deadline:
            iteration += 1
            start_iteration = time.monotonic()
            buffer.reset()

            progress = min(1.0, (start_iteration - start) / max(1e-3, budget_seconds))
            trainer.set_schedule(progress)
            selfplay_enabled = progress >= cfg.warmup_frac
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(f"[QMIX {setting}] Kết thúc warmup tại it={iteration}")
            if selfplay_enabled and (
                opponent_pool.count == 0
                or (iteration - last_snap_iter >= cfg.snapshot_interval_iters)
                or opponent_pool.broken
            ):
                opponent_pool.add_snapshot(QToLogits(model.agent_q, greedy_logit=cfg.greedy_logit))
                last_snap_iter = iteration
                print(f"[QMIX {setting}] Thêm snapshot #{opponent_pool.count} tại it={iteration}")

            # 3 phase: warm-up -> heuristic (decay random_prob & heuristic_miss) -> phần thời gian còn lại (100% hit, nửa tần suất)
            if not selfplay_enabled:
                random_prob = 1.0
                heuristic_miss = HEURISTIC_MISS_START
                heuristic_window = cfg.heuristic_window
            elif not heuristic_ended:
                decay_span = cfg.warmup_frac * cfg.random_decay_mult
                decay_ratio = min(1.0, max(0.0, (progress - cfg.warmup_frac) / decay_span)) if decay_span > 0.0 else 1.0
                random_prob = max(0.0, 1.0 - decay_ratio)
                heuristic_miss = HEURISTIC_MISS_START + (HEURISTIC_MISS_END - HEURISTIC_MISS_START) * decay_ratio
                if random_prob == 0.0:
                    heuristic_ended = True
                    heuristic_window = cfg.heuristic_window * 2
                    print(f"[QMIX {setting}] Kết thúc heuristic tại it={iteration}")
                else:
                    heuristic_window = cfg.heuristic_window
            else:
                random_prob = 0.0
                heuristic_miss = HEURISTIC_MISS_END
                heuristic_window = cfg.heuristic_window * 2

            # Lấy mẫu đối thủ mới đầu mỗi rollout và lưu (kill, death) lúc bắt đầu tiếp quản
            opponents = opponent_pool.sample_opponents(
                num_envs,
                warmup_only=not selfplay_enabled,
                heuristic_count=cfg.heuristic_count,
                heuristic_window=heuristic_window,
                random_prob=random_prob,
                heuristic_miss=heuristic_miss,
            )
            opp_start_kd = envs.get_kill_deaths()

            # ---------------- PHA 1: THU THẬP ROLLOUT ĐỒNG THỜI TRÊN E MÔI TRƯỜNG ----------------
            for _step in range(rollout_len):
                actions_tensor = trainer.act(batch.obs_red)

                next_batch, rewards_batch, dones_batch, trunc_batch, done_eps = envs.step_batch(
                    batch,
                    actions_tensor,
                    opponents,
                )
                env_steps += num_envs
                for env_idx, stats in done_eps:
                    episodes.append(stats)
                    start_k, start_d = opp_start_kd[env_idx]
                    opponent_pool.update_outcome(
                        opponents[env_idx][0],
                        start_kills=start_k,
                        start_deaths=start_d,
                        end_kills=stats["red_kills"],
                        end_deaths=stats["red_deaths"],
                        team_size=stats["n_red"],
                    )
                    opp_start_kd[env_idx] = (0, 0)

                if trunc_batch is not None:
                    trunc_indices, obs_tr, alive_tr, _state_tr = trunc_batch
                    q_trunc = trainer.bootstrap_values(obs_tr, alive_tr)
                    rewards_batch[trunc_indices] += cfg.gamma * q_trunc

                buffer.add(
                    batch.obs_red,
                    batch.state,
                    actions_tensor,
                    zero_log_probs,
                    rewards_batch,
                    zero_values,
                    dones_batch,
                    batch.alive_red,
                    next_obs=next_batch.obs_red,
                    next_state=next_batch.state,
                    next_masks=next_batch.alive_red,
                )
                batch = next_batch

            # Cập nhật performance cho các đối thủ khi kết thúc rollout
            for env_idx, (end_k, end_d) in enumerate(envs.get_kill_deaths()):
                start_k, start_d = opp_start_kd[env_idx]
                opponent_pool.update_outcome(
                    opponents[env_idx][0],
                    start_kills=start_k,
                    start_deaths=start_d,
                    end_kills=end_k,
                    end_deaths=end_d,
                    team_size=envs.num_agents,
                )

            # ---------------- PHA 2: CẬP NHẬT DOUBLE QMIX & GHI NHẬT KÝ ----------------
            metrics = trainer.update(
                buffer,
                last_obs=batch.obs_red,
                last_state=batch.state,
                last_alive=batch.alive_red,
                deadline=deadline,
            )

            recent = episodes[-10:]
            entry = dict(
                iter=iteration,
                env_steps=env_steps,
                minutes=round((time.monotonic() - start) / 60.0, 3),
                episodes=len(episodes),
                snapshots=opponent_pool.count,
                epsilon=round(trainer.cur_eps, 3),
                loss=round(metrics["loss"], 4),
                qmix_loss=round(metrics["qmix_loss"], 4),
                ind_loss=round(metrics["ind_loss"], 4),
                win=float(np.mean([ep["winner"] == "red" for ep in recent])) if recent else float("nan"),
                kill_pct=float(np.mean([100.0 * ep["red_kills"] / ep["n_blue"] for ep in recent])) if recent else float("nan"),
                death_pct=float(np.mean([100.0 * ep["red_deaths"] / ep["n_red"] for ep in recent])) if recent else float("nan"),
                kd=(
                    sum(ep["red_kills"] for ep in recent) / max(1, sum(ep["red_deaths"] for ep in recent))
                    if recent
                    else float("nan")
                ),
            )
            history.append(entry)
            if iteration % cfg.print_every == 0:
                print(
                    f"[QMIX {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d} | "
                    f"win={entry['win'] * 100:5.1f}% | "
                    f"kill={entry['kill_pct']:5.1f}% | death={entry['death_pct']:5.1f}% | "
                    f"K/D={entry['kd']:.2f}\n\t"
                    f"epsilon_greedy={entry['epsilon']:.2f} \n\t"
                    f"loss={entry['loss']:.4f} (qmix={entry['qmix_loss']:.4f}, individual={entry['ind_loss']:.4f})"
                )

            now = time.monotonic()
            iter_elapsed = now - start_iteration
            estimate_elapse = iter_elapsed if estimate_elapse == 0.0 else (estimate_elapse * 0.8 + iter_elapsed * 0.2)
    finally:
        envs.close()

    elapsed_total = time.monotonic() - start
    print(
        f"Hoàn tất QMIX [{setting}]: {elapsed_total:.1f}s | {env_steps} env_steps "
        f"({env_steps / max(1e-3, elapsed_total):.0f} steps/s)"
    )
    return model, history, episodes
