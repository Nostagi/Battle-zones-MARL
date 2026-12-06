"""Vòng lặp huấn luyện một setting (`train_one_setting`): rollout -> GAE -> PPO update, có kiểm soát ngân sách."""

from __future__ import annotations

import time

import numpy as np

from src.algorithms.mappo.config import MAPPOConfig, MAPPO_CFG
from src.algorithms.mappo.net import MAPPO
from src.algorithms.mappo.trainer import MAPPOTrainer
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.multi_env import MultiEnv
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, seed_everything


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: MAPPOConfig = MAPPO_CFG):
    seed_everything(seed)
    num_envs = cfg.num_envs
    rollout_len = cfg.rollout_len

    envs = MultiEnv(setting, seed, cfg)
    model = MAPPO()
    trainer = MAPPOTrainer(model, cfg, device=DEVICE)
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
            selfplay_enabled = progress >= cfg.warmup_frac
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(f"[MAPPO {setting}] Kết thúc warmup tại it={iteration}")
            if selfplay_enabled and (
                opponent_pool.count == 0
                or (iteration - last_snap_iter >= cfg.snapshot_interval_iters)
                or opponent_pool.broken
            ):
                opponent_pool.add_snapshot(model.actor)
                last_snap_iter = iteration
                print(f"[MAPPO {setting}] Thêm snapshot tại it={iteration}")

            # ---------------- PHA 1: THU THẬP ROLLOUT ĐỒNG THỜI TRÊN E MÔI TRƯỜNG ----------------
            for _step in range(rollout_len):
                actions_tensor, log_probs_tensor, values_tensor = trainer.act_and_value(batch.obs_red, batch.state)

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
                    trunc_indices, obs_tr, alive_tr, state_tr = trunc_batch
                    v_trunc = trainer.bootstrap_values(obs_tr, alive_tr, state_tr)
                    rewards_batch[trunc_indices] += cfg.gamma * v_trunc

                buffer.add(
                    batch.obs_red,
                    batch.state,
                    actions_tensor,
                    log_probs_tensor,
                    rewards_batch,
                    values_tensor,
                    dones_batch,
                    batch.alive_red,
                )
                batch = next_batch

            # ---------------- PHA 2: TÍNH GAE CUỐI ROLLOUT ----------------
            last_values = trainer.bootstrap_values(batch.obs_red, batch.alive_red, batch.state)
            buffer.compute_gae(last_values, cfg.gamma, cfg.gae_lambda)

            # ---------------- PHA 3: CẬP NHẬT PPO & GHI NHẬT KÝ ----------------
            trainer.set_schedule(progress)
            metrics = trainer.update(buffer, deadline=deadline)

            recent = episodes[-10:]
            entry = dict(
                iter=iteration,
                env_steps=env_steps,
                minutes=round((time.monotonic() - start) / 60.0, 3),
                episodes=len(episodes),
                snapshots=opponent_pool.count,
                loss=round(metrics["loss"], 4),
                actor_loss=round(metrics["actor_loss"], 4),
                critic_loss=round(metrics["critic_loss"], 4),
                entropy=round(metrics["entropy"], 3),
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
                    f"[MAPPO {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d}\n\t"
                    f"win={entry['win'] * 100:5.1f}% | "
                    f"kill={entry['kill_pct']:5.1f}% | death={entry['death_pct']:5.1f}% | "
                    f"K/D={entry['kd']:.2f}\n\t"
                    f"loss={entry['loss']:.4f} (actor={entry['actor_loss']:.4f}, "
                    f"critic={entry['critic_loss']:.4f}) | ent={entry['entropy']:.2f}"
                )

            now = time.monotonic()
            iter_elapsed = now - start_iteration
            estimate_elapse = iter_elapsed if estimate_elapse == 0.0 else (estimate_elapse * 0.8 + iter_elapsed * 0.2)
    finally:
        envs.close()

    elapsed_total = time.monotonic() - start
    print(
        f"Hoàn tất MAPPO [{setting}]: {elapsed_total:.1f}s | {env_steps} env_steps "
        f"({env_steps / max(1e-3, elapsed_total):.0f} steps/s)"
    )
    return model, history, episodes