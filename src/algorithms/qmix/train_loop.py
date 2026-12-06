"""Vòng lặp huấn luyện một setting (`train_one_setting`) cho QMIX: rollout -> Double QMIX update, có kiểm soát ngân sách."""

from __future__ import annotations

import time

import numpy as np
import torch

from src.algorithms.qmix.config import QMIXConfig, QMIX_CFG
from src.algorithms.qmix.net import QMIXBundle, QToLogits
from src.algorithms.qmix.trainer import QMIXTrainer
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.multi_env import MultiEnv
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, seed_everything


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: QMIXConfig = QMIX_CFG):
    seed_everything(seed)
    num_envs = cfg.num_envs
    rollout_len = cfg.rollout_len

    envs = MultiEnv(setting, seed, cfg)
    model = QMIXBundle(n_agents=envs.num_agents)
    trainer = QMIXTrainer(model, cfg, device=DEVICE)
    opponent_pool = PFSPPool(seed, max_snapshots=cfg.max_snapshots)
    buffer_device = cfg.buffer_device if cfg.buffer_device is not None else DEVICE
    buffer = RolloutBuffer(
        rollout_len,
        num_envs,
        envs.num_agents,
        obs_shape=envs.obs_shape,
        state_shape=envs.state_shape,
        device=buffer_device,
    )

    batch = envs.reset_all()
    opponents = [
        opponent_pool.sample_opponent(warmup_only=True, random_prob=cfg.random_opponent_prob)
        for _ in range(num_envs)
    ]
    zero_log_probs = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)
    zero_values = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)

    start = time.monotonic()
    deadline = start + budget_seconds
    now = start
    estimate_elapse = 0.0
    last_snap_iter = 0
    warmup_ended = False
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

            # ---------------- PHA 1: THU THẬP ROLLOUT ĐỒNG THỜI TRÊN E MÔI TRƯỜNG ----------------
            for _step in range(rollout_len):
                actions_tensor = trainer.act(batch.obs_red)

                next_batch, rewards_batch, dones_batch, trunc_batch, done_eps = envs.step_batch(
                    batch,
                    actions_tensor,
                    opponents,
                    opponent_pool,
                    selfplay_enabled,
                    cfg,
                )
                env_steps += num_envs
                episodes.extend(done_eps)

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
                )
                batch = next_batch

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
                    f"[QMIX {setting}] progress={progress * 100:5.1f}% as {entry['minutes']:5.1f}m | "
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d}\n\t\t"
                    f"win={entry['win'] * 100:5.1f}% | "
                    f"kill={entry['kill_pct']:5.1f}% | death={entry['death_pct']:5.1f}% | "
                    f"K/D={entry['kd']:.2f}\n\t\t"
                    f"epsilon_greedy={entry['epsilon']:.2f} \n\t\t"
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
