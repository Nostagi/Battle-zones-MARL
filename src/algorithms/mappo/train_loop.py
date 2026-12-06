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

HEURISTIC_MISS_START = 0.90  # Tỉ lệ đánh trượt khởi đầu của Tactical Policy (90% miss / 10% trúng)
HEURISTIC_MISS_END = 0.0     # Tỉ lệ đánh trượt cuối phase heuristic (0% miss / 100% trúng)


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: MAPPOConfig = MAPPO_CFG):
    seed_everything(seed)
    num_envs = cfg.num_envs
    rollout_len = cfg.rollout_len

    envs = MultiEnv(setting, seed, cfg)
    model = MAPPO(cfg.net)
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
                    print(f"[MAPPO {setting}] Kết thúc heuristic tại it={iteration}")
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
                actions_tensor, log_probs_tensor, values_tensor = trainer.act_and_value(batch.obs_red, batch.state)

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
                approx_kl=round(metrics.get("approx_kl", 0.0), 5),
                clip_fraction=round(metrics.get("clip_fraction", 0.0), 4),
                grad_norm=round(metrics.get("grad_norm", 0.0), 4),
                explained_variance=round(metrics.get("explained_variance", 0.0), 4),
                adv_mean=round(metrics.get("adv_mean", 0.0), 4),
                adv_std=round(metrics.get("adv_std", 0.0), 4),
                move_pct=round(metrics.get("move_pct", 0.0), 2),
                stay_pct=round(metrics.get("stay_pct", 0.0), 2),
                attack_pct=round(metrics.get("attack_pct", 0.0), 2),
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
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d} | "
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