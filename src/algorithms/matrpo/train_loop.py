"""Vòng lặp huấn luyện đa môi trường cho MATRPO (`train_one_setting`), dùng chung `MultiEnv`, `RewardShaper`, `PFSPPool`."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from src.algorithms.matrpo.config import MATRPO_CONFIG, MATRPOConfig
from src.algorithms.matrpo.net import MATRPOModel
from src.algorithms.matrpo.trainer import MATRPOTrainer, RunningRewardScaler
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.multi_env import MultiEnv
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, Policy, TorchPolicy, seed_everything


def _sample_episode_matchup(
    opponent_pool: PFSPPool,
    warmup_only: bool,
    heuristic_miss_rate: float,
    actor_deterministic_probability: float,
    episode_rng: np.random.Generator,
    heuristic_opponent_ratio: float = 0.35,
) -> tuple[tuple[int | str | None, Policy], bool]:
    """Lấy mẫu cặp đấu `(opponent, actor_deterministic)` cho 1 episode mới; giữ cố định suốt episode."""
    actor_deterministic = float(episode_rng.random()) < float(actor_deterministic_probability)
    opponent_id, opponent_policy = opponent_pool.sample_episode_opponent(
        warmup_only=warmup_only,
        heuristic_miss=heuristic_miss_rate,
        heuristic_ratio=heuristic_opponent_ratio,
    )
    if actor_deterministic:
        if isinstance(opponent_policy, TorchPolicy):
            opponent_policy = TorchPolicy(opponent_policy.m, device=opponent_policy.device, deterministic=True)
    elif isinstance(opponent_id, int) and isinstance(opponent_policy, TorchPolicy):
        opponent_deterministic_probability = opponent_pool.get_snapshot_deterministic_probability(opponent_id)
        opponent_deterministic = float(episode_rng.random()) < opponent_deterministic_probability
        opponent_policy = TorchPolicy(
            opponent_policy.m,
            device=opponent_policy.device,
            deterministic=opponent_deterministic,
        )
    return (opponent_id, opponent_policy), actor_deterministic


def train_one_setting(
    setting: str,
    seed: int,
    budget_seconds: float,
    config: MATRPOConfig = MATRPO_CONFIG,
):
    """Huấn luyện MATRPO cho một kịch bản (`easy` hoặc `hard`) trong ngân sách thời gian thực."""
    seed_everything(seed)
    num_envs = int(config.num_envs)
    rollout_length = int(config.rollout_length)

    envs = MultiEnv(setting, seed, config)
    model = MATRPOModel(config.network)
    trainer = MATRPOTrainer(model, config, device=DEVICE)
    reward_scaler: RunningRewardScaler | None = (
        RunningRewardScaler(
            num_envs=num_envs,
            num_agents=envs.num_agents,
            gamma=config.gamma,
            reward_scale=config.reward_scale,
            clip_value=config.return_clip_value,
            device=DEVICE,
        )
        if config.use_reward_scaling
        else None
    )
    opponent_pool = PFSPPool(
        seed,
        max_snapshots=config.max_snapshots,
        performance_ema_alpha=config.pfsp_performance_ema_alpha,
        snapshot_replace_performance_threshold=config.snapshot_replace_performance_threshold,
    )

    buffer_device = config.buffer_device if config.buffer_device is not None else DEVICE
    obs_height, obs_width, obs_channels = envs.obs_shape
    state_fine_height, state_fine_width, state_fine_channels = envs.state_fine_shape
    state_coarse_height, state_coarse_width, state_coarse_channels = envs.state_coarse_shape
    buffer = RolloutBuffer(
        rollout_length=rollout_length,
        num_envs=num_envs,
        num_agents=envs.num_agents,
        obs_shape=(obs_channels, obs_height, obs_width),
        state_shape=(state_fine_channels, state_fine_height, state_fine_width),
        state_coarse_shape=(state_coarse_channels, state_coarse_height, state_coarse_width),
        device=buffer_device,
        store_action_masks=False,
    )

    batch = envs.reset_all()
    start_time = time.monotonic()
    deadline = start_time + budget_seconds
    now = start_time
    estimated_iteration_seconds = 0.0
    latest_static_snapshot = None
    snapshot_cooldown_remaining = 0
    warmup_ended = config.warmup_fraction <= 0.0
    iteration = 0
    env_steps = 0
    history: list[dict] = []
    episodes: list[dict] = []

    episode_rng = np.random.default_rng(int(seed) + 2026)
    heuristic_miss_rate = PFSPPool.compute_heuristic_miss_rate(
        0.0,
        config.warmup_fraction,
        config.heuristic_full_hit_fraction,
        hit_rate_start=config.heuristic_hit_rate_start,
    )
    initial_matchups = [
        _sample_episode_matchup(
            opponent_pool=opponent_pool,
            warmup_only=not warmup_ended,
            heuristic_miss_rate=heuristic_miss_rate,
            actor_deterministic_probability=config.actor_deterministic_episode_probability,
            episode_rng=episode_rng,
            heuristic_opponent_ratio=config.heuristic_opponent_ratio,
        )
        for _ in range(num_envs)
    ]
    opponents = [matchup[0] for matchup in initial_matchups]
    actor_deterministic_flags = [matchup[1] for matchup in initial_matchups]

    try:
        while now + max(2.5, estimated_iteration_seconds) < deadline:
            iteration += 1
            start_iteration = time.monotonic()
            buffer.reset()

            progress = min(1.0, (start_iteration - start_time) / max(1e-3, budget_seconds))
            selfplay_enabled = progress >= config.warmup_fraction
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(
                    f"[MATRPO {setting}] Kết thúc warmup tại it={iteration} "
                    f"(tỷ lệ đối thủ: 35% Tactical Heuristic + 65% Snapshot PFSP)"
                )

            heuristic_miss_rate = PFSPPool.compute_heuristic_miss_rate(
                progress,
                config.warmup_fraction,
                config.heuristic_full_hit_fraction,
                hit_rate_start=config.heuristic_hit_rate_start,
            )
            opponent_pool.set_heuristic_miss_rate(heuristic_miss_rate)

            if selfplay_enabled and snapshot_cooldown_remaining > 0:
                snapshot_cooldown_remaining -= 1

            if selfplay_enabled:
                pruned = opponent_pool.prune_snapshots(
                    current_iteration=iteration,
                    max_lifetime_iterations=config.snapshot_max_lifetime_iterations,
                    evict_performance_threshold=config.snapshot_evict_performance_threshold,
                )
                if pruned:
                    pruned_summary = ", ".join(f"#{snap_id}({reason})" for snap_id, reason in pruned)
                    print(f"  [Pool Prune] it={iteration}: loại bỏ [{pruned_summary}]")

            if selfplay_enabled and (
                iteration % max(1, int(config.static_snapshot_every_iterations)) == 0
                or opponent_pool.count == 0
            ):
                latest_static_snapshot = copy.deepcopy(model.actor).cpu()

            if selfplay_enabled and opponent_pool.count == 0:
                seed_snapshot = latest_static_snapshot if latest_static_snapshot is not None else model.actor
                opponent_pool.add_snapshot(seed_snapshot, force=True, current_iteration=iteration)
            elif (
                selfplay_enabled
                and snapshot_cooldown_remaining == 0
                and opponent_pool.count < int(config.max_snapshots)
                and (iteration % max(1, int(config.periodic_snapshot_every_iterations)) == 0)
            ):
                if opponent_pool.add_snapshot(model.actor, force=False, current_iteration=iteration):
                    print(
                        f"  [Pool Fill] it={iteration}: bổ sung định kỳ snapshot #{opponent_pool.count}/{config.max_snapshots}"
                    )

            # ---------------- PHA 1: THU THẬP ROLLOUT ----------------
            for _step in range(rollout_length):
                deterministic_tensor = torch.tensor(actor_deterministic_flags, dtype=torch.bool, device=DEVICE)
                obs_chw, state_fine_chw, state_coarse_chw, actions, log_probs, value_dict, _ = (
                    trainer.act_and_value(
                        batch.obs_red,
                        batch.state_fine,
                        batch.state_coarse,
                        deterministic=deterministic_tensor,
                    )
                )

                step_result = envs.step_batch(batch, actions, opponents)
                env_steps += num_envs

                for env_index, stats in step_result.finished_episodes:
                    episodes.append(stats)
                    opponent_pool.update_outcome(
                        opponents[env_index][0],
                        end_kills=stats["red_kills"],
                        end_deaths=stats["red_deaths"],
                        winner=stats["winner"],
                        team_size=stats["n_red"],
                    )
                    next_opponent, next_actor_deterministic = _sample_episode_matchup(
                        opponent_pool=opponent_pool,
                        warmup_only=not selfplay_enabled,
                        heuristic_miss_rate=heuristic_miss_rate,
                        actor_deterministic_probability=config.actor_deterministic_episode_probability,
                        episode_rng=episode_rng,
                        heuristic_opponent_ratio=config.heuristic_opponent_ratio,
                    )
                    opponents[env_index] = next_opponent
                    actor_deterministic_flags[env_index] = next_actor_deterministic

                truncation_values = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)
                if step_result.truncation_batch is not None:
                    (
                        truncation_indices,
                        truncation_obs,
                        truncation_alive,
                        truncation_state_fine,
                        truncation_state_coarse,
                    ) = step_result.truncation_batch
                    truncation_values[truncation_indices] = trainer.bootstrap_values(
                        truncation_obs,
                        truncation_alive,
                        truncation_state_fine,
                        truncation_state_coarse,
                    )

                scaled_rewards = (
                    reward_scaler.scale(step_result.rewards, step_result.dones, batch.alive_red)
                    if reward_scaler is not None
                    else (step_result.rewards * float(config.reward_scale))
                )

                buffer.add(
                    obs=obs_chw,
                    state=state_fine_chw,
                    state_coarse=state_coarse_chw,
                    actions=actions,
                    log_probs=log_probs,
                    rewards=scaled_rewards,
                    values=value_dict,
                    dones=step_result.dones,
                    masks=batch.alive_red,
                    truncations=step_result.truncations,
                    truncation_values=truncation_values,
                )
                batch = step_result.next_batch

            # ---------------- PHA 2: GAE CUỐI ROLLOUT ----------------
            last_values = trainer.bootstrap_values(
                batch.obs_red,
                batch.alive_red,
                batch.state_fine,
                batch.state_coarse,
            )
            buffer.compute_gae(last_values, config.gamma, config.gae_lambda)

            # ---------------- PHA 3: CẬP NHẬT MATRPO (CG + LINE SEARCH + Q-CRITIC) ----------------
            metrics = trainer.update(buffer, progress=progress, deadline=deadline)

            # Chụp snapshot khi vừa thực hiện bước trust-region đủ lớn (gần giới hạn KL hoặc phải backtrack)
            trust_region_tight = (
                bool(metrics["line_search_accepted"])
                and (
                    float(metrics["kl_after_step"]) >= 0.7 * float(config.max_kl)
                    or int(metrics["line_search_backtracks"]) > 0
                )
            )
            if selfplay_enabled and trust_region_tight:
                if snapshot_cooldown_remaining == 0:
                    snapshot_source = latest_static_snapshot if latest_static_snapshot is not None else model.actor
                    if opponent_pool.add_snapshot(snapshot_source, force=False, current_iteration=iteration):
                        snapshot_cooldown_remaining = int(config.snapshot_kl_cooldown_iterations)
                else:
                    snapshot_cooldown_remaining = int(config.snapshot_kl_cooldown_iterations)

            recent = episodes[-10:]
            snapshot_performances = {
                f"snap_{snap_id}": round(float(score), 3)
                for snap_id, score in sorted(opponent_pool.performance.items())
            }
            heuristic_performances = {
                f"heur_{name}": round(float(score), 3)
                for name, score in sorted(opponent_pool.heuristic_performance.items())
            }
            snapshot_mean_quality = (
                float(np.mean(list(opponent_pool.performance.values())))
                if opponent_pool.performance
                else float("nan")
            )
            entry = {
                "iter": iteration,
                "env_steps": env_steps,
                "minutes": round((time.monotonic() - start_time) / 60.0, 3),
                "episodes": len(episodes),
                "snapshots": opponent_pool.count,
                "snapshot_mean_quality": round(snapshot_mean_quality, 4),
                "heuristic_hit_rate": round(1.0 - heuristic_miss_rate, 3),
                "snapshot_performance": snapshot_performances,
                "heuristic_performance": heuristic_performances,
                "loss": round(float(metrics["loss"]), 4),
                "actor_loss": round(float(metrics["actor_loss"]), 4),
                "critic_loss": round(float(metrics["critic_loss"]), 4),
                "validity_loss": round(float(metrics["validity_loss"]), 4),
                "invalid_mass_loss": round(float(metrics["invalid_mass_loss"]), 4),
                "invalid_probability_mass": round(float(metrics["invalid_probability_mass"]), 4),
                "entropy": round(float(metrics["entropy"]), 3),
                "normalized_entropy": round(float(metrics["normalized_entropy"]), 4),
                "surrogate_improvement": round(float(metrics["surrogate_improvement"]), 6),
                "expected_improvement": round(float(metrics["expected_improvement"]), 6),
                "kl_after_step": round(float(metrics["kl_after_step"]), 5),
                "kl_median": round(float(metrics["kl_median"]), 5),
                "kl_p90": round(float(metrics["kl_p90"]), 5),
                "cg_iterations_used": int(metrics["cg_iterations_used"]),
                "cg_residual_norm": round(float(metrics["cg_residual_norm"]), 6),
                "line_search_backtracks": int(metrics["line_search_backtracks"]),
                "line_search_step_fraction": round(float(metrics["line_search_step_fraction"]), 4),
                "line_search_accepted": bool(metrics["line_search_accepted"]),
                "q_value_mean": round(float(metrics["q_value_mean"]), 4),
                "q_value_std": round(float(metrics["q_value_std"]), 4),
                "explained_variance": round(float(metrics["explained_variance"]), 4),
                "grad_norm_critic_pre_clip": round(float(metrics["grad_norm_critic_pre_clip"]), 4),
                "grad_norm_critic_post_clip": round(float(metrics["grad_norm_critic_post_clip"]), 4),
                "critic_learning_rate": float(metrics["critic_learning_rate"]),
                "entropy_coef": round(float(metrics["entropy_coef"]), 5),
                "move_pct": round(float(metrics["move_pct"]), 2),
                "stay_pct": round(float(metrics["stay_pct"]), 2),
                "attack_pct": round(float(metrics["attack_pct"]), 2),
                "target_return_mean": round(float(metrics["target_return_mean"]), 4),
                "target_return_std": round(float(metrics["target_return_std"]), 4),
                "target_return_min": round(float(metrics["target_return_min"]), 4),
                "target_return_max": round(float(metrics["target_return_max"]), 4),
                "gae_advantage_mean": round(float(metrics["gae_advantage_mean"]), 4),
                "gae_advantage_std": round(float(metrics["gae_advantage_std"]), 4),
                "gae_advantage_abs_mean": round(float(metrics["gae_advantage_abs_mean"]), 4),
                "value_calibration": metrics["value_calibration"],
                "win": float(np.mean([ep["winner"] == "red" for ep in recent])) if recent else float("nan"),
                "kill_pct": float(np.mean([100.0 * ep["red_kills"] / ep["n_blue"] for ep in recent])) if recent else float("nan"),
                "death_pct": float(np.mean([100.0 * ep["red_deaths"] / ep["n_red"] for ep in recent])) if recent else float("nan"),
                "kd": (
                    sum(ep["red_kills"] for ep in recent) / max(1, sum(ep["red_deaths"] for ep in recent))
                    if recent
                    else float("nan")
                ),
                "episode_length_mean": round(float(np.mean([ep["frames"] for ep in recent])), 1) if recent else float("nan"),
            }
            history.append(entry)
            if iteration % int(config.print_every) == 0:
                ls_tag = f"ACCEPT(s={entry['line_search_step_fraction']:.3f},bt={entry['line_search_backtracks']})" if entry["line_search_accepted"] else "REJECT"
                print(
                    f"[MATRPO {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d} | "
                    f"snaps={entry['snapshots']}(q={entry['snapshot_mean_quality']:.2f},hit={entry['heuristic_hit_rate']:.2f}) | "
                    f"win={entry['win'] * 100:5.1f}% kill={entry['kill_pct']:5.1f}% death={entry['death_pct']:5.1f}% len={entry['episode_length_mean']:5.1f}\n\t"
                    f"ls={ls_tag} cg=({entry['cg_iterations_used']}it,{entry['cg_residual_norm']:.1e}) | "
                    f"imp={entry['surrogate_improvement']:+.5f}/{entry['expected_improvement']:+.5f} | "
                    f"kl={entry['kl_after_step']:.4f}/{entry['kl_median']:.4f}/{entry['kl_p90']:.4f} | "
                    f"q={entry['q_value_mean']:+.3f}({entry['q_value_std']:.2f}) vf={entry['critic_loss']:.4f} ev={entry['explained_variance']:.3f}\n\t"
                    f"aux(val={entry['validity_loss']:.4f},invm={entry['invalid_mass_loss']:.4f},inv_p={entry['invalid_probability_mass']:.4f}) | "
                    f"gn_c={entry['grad_norm_critic_pre_clip']:.2f}->{entry['grad_norm_critic_post_clip']:.2f} | "
                    f"lr_c={entry['critic_learning_rate']:.1e} ent_n={entry['normalized_entropy']:.3f}"
                )

            now = time.monotonic()
            iter_elapsed = now - start_iteration
            estimated_iteration_seconds = (
                iter_elapsed if estimated_iteration_seconds == 0.0 else (estimated_iteration_seconds * 0.8 + iter_elapsed * 0.2)
            )
    finally:
        envs.close()

    elapsed_total = time.monotonic() - start_time
    print(
        f"Hoàn tất MATRPO [{setting}]: {elapsed_total:.1f}s | {env_steps} env_steps "
        f"({env_steps / max(1e-3, elapsed_total):.0f} steps/s)"
    )
    return model, history, episodes
