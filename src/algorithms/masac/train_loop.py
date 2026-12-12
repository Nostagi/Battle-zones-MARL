"""Vòng lặp huấn luyện Discrete MASAC (`train_one_setting`): thu thập nhanh -> DualStateReplayBuffer -> SAC update."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from src.algorithms.masac.config import MASACConfig, MASAC_CONFIG
from src.algorithms.masac.net import MASACModel, move_hwc_to_chw
from src.algorithms.masac.trainer import MASACTrainer, RunningRewardScaler
from src.common.buffers.replay_buffer import DualStateReplayBuffer
from src.common.multi_env import MultiEnv
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, Policy, TorchPolicy, seed_everything


def _sample_episode_matchup(
    opponent_pool: PFSPPool,
    warmup_only: bool,
    heuristic_miss_rate: float,
    actor_deterministic_probability: float,
    episode_rng: np.random.Generator,
    heuristic_opponent_ratio: float = 0.10,
) -> tuple[tuple[int | str | None, Policy], bool]:
    """Lấy mẫu cặp đấu `(opponent, actor_deterministic)` cho một episode mới; trạng thái tất định giữ cố định suốt episode."""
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
    config: MASACConfig = MASAC_CONFIG,
):
    """Huấn luyện Discrete MASAC cho một kịch bản (`easy` hoặc `hard`) trong ngân sách thời gian thực."""
    seed_everything(seed)
    num_envs = int(config.num_envs)
    rollout_length = int(config.rollout_length)

    envs = MultiEnv(setting, seed, config)
    model = MASACModel(config.network)
    trainer = MASACTrainer(model, config, device=DEVICE)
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
    buffer = DualStateReplayBuffer(
        capacity=config.replay_capacity,
        num_envs=num_envs,
        num_agents=envs.num_agents,
        obs_shape=(obs_channels, obs_height, obs_width),
        state_fine_shape=(state_fine_channels, state_fine_height, state_fine_width),
        state_coarse_shape=(state_coarse_channels, state_coarse_height, state_coarse_width),
        device=buffer_device,
        storage_dtype=config.replay_storage_dtype,
    )

    batch = envs.reset_all()

    start_time = time.monotonic()
    deadline = start_time + budget_seconds
    now = start_time
    estimated_iteration_seconds = 0.0
    latest_static_snapshot = None
    latest_static_snapshot_iteration = 0
    warmup_ended = config.warmup_fraction <= 0.0
    iteration = 0
    env_steps = 0
    vector_steps = 0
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

            progress = min(1.0, (start_iteration - start_time) / max(1e-3, budget_seconds))
            selfplay_enabled = progress >= config.warmup_fraction
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(
                    f"[MASAC {setting}] Kết thúc warmup tại it={iteration} "
                    f"(bật PFSP: {int(round(config.heuristic_opponent_ratio * 100))}% Heuristic + "
                    f"{int(round((1.0 - config.heuristic_opponent_ratio) * 100))}% Snapshots, tắt RandomPolicy)"
                )

            heuristic_miss_rate = PFSPPool.compute_heuristic_miss_rate(
                progress,
                config.warmup_fraction,
                config.heuristic_full_hit_fraction,
                hit_rate_start=config.heuristic_hit_rate_start,
            )
            opponent_pool.set_heuristic_miss_rate(heuristic_miss_rate)

            if iteration % int(config.static_snapshot_every_iterations) == 0:
                static_actor = copy.deepcopy(model.actor).to("cpu").eval()
                for parameter in static_actor.parameters():
                    parameter.requires_grad_(False)
                latest_static_snapshot = static_actor
                latest_static_snapshot_iteration = iteration

            # ---------------- PHA 1: THU THẬP ROLLOUT VÀ ĐẨY VÀO REPLAY BUFFER ----------------
            collected_transitions = 0
            for _step in range(rollout_length):
                deterministic_tensor = torch.tensor(actor_deterministic_flags, dtype=torch.bool, device=DEVICE)
                obs_chw, actions, _action_masks = trainer.act(
                    batch.obs_red,
                    deterministic=deterministic_tensor,
                )
                state_fine_chw = move_hwc_to_chw(batch.state_fine)
                state_coarse_chw = move_hwc_to_chw(batch.state_coarse)

                step_result = envs.step_batch(batch, actions, opponents)
                env_steps += num_envs
                vector_steps += 1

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

                next_batch = step_result.next_batch
                next_obs_chw = move_hwc_to_chw(next_batch.obs_red).clone()
                next_state_fine_chw = move_hwc_to_chw(next_batch.state_fine).clone()
                next_state_coarse_chw = move_hwc_to_chw(next_batch.state_coarse).clone()
                next_alive = next_batch.alive_red.clone()

                # Bảo toàn Truncation Bootstrapping: các env hết giờ giữ nguyên obs/state cuối trước reset
                if step_result.truncation_batch is not None:
                    (
                        trunc_indices,
                        trunc_obs,
                        trunc_alive,
                        trunc_state_fine,
                        trunc_state_coarse,
                    ) = step_result.truncation_batch
                    next_obs_chw[trunc_indices] = move_hwc_to_chw(trunc_obs)
                    next_alive[trunc_indices] = trunc_alive
                    next_state_fine_chw[trunc_indices] = move_hwc_to_chw(trunc_state_fine)
                    next_state_coarse_chw[trunc_indices] = move_hwc_to_chw(trunc_state_coarse)

                terminal_dones = step_result.dones * (1.0 - step_result.truncations)
                scaled_rewards = (
                    reward_scaler.scale(step_result.rewards, step_result.dones, batch.alive_red)
                    if reward_scaler is not None
                    else (step_result.rewards * float(config.reward_scale))
                )

                buffer.add_batch(
                    obs=obs_chw,
                    state_fine=state_fine_chw,
                    state_coarse=state_coarse_chw,
                    actions=actions,
                    rewards=scaled_rewards,
                    masks=batch.alive_red,
                    dones=terminal_dones,
                    next_obs=next_obs_chw,
                    next_state_fine=next_state_fine_chw,
                    next_state_coarse=next_state_coarse_chw,
                    next_masks=next_alive,
                )
                collected_transitions += num_envs
                batch = next_batch

            # ---------------- PHA 2: CẬP NHẬT OFF-POLICY MASAC (RLPD MIXED + FAST-THEN-SLOW) ----------------
            if len(buffer) < int(config.min_replay_steps):
                now = time.monotonic()
                continue

            metrics = trainer.update(
                buffer,
                recent_count=collected_transitions,
                progress=progress,
                deadline=deadline,
            )

            # ---------------- PHA 3: QUẢN LÝ KHO ĐỐI THỦ PFSP ----------------
            if selfplay_enabled:
                pruned_snapshots = opponent_pool.prune_snapshots(
                    iteration,
                    max_lifetime_iterations=config.snapshot_max_lifetime_iterations,
                    evict_performance_threshold=config.snapshot_evict_performance_threshold,
                )
                for pruned_id, pruned_reason in pruned_snapshots:
                    print(
                        f"[MASAC {setting}] Thay máu loại snapshot #{pruned_id} tại it={iteration} "
                        f"({pruned_reason}, còn {opponent_pool.count}/{config.max_snapshots})"
                    )

                if (
                    iteration % int(config.periodic_snapshot_every_iterations) == 0
                    and opponent_pool.can_accept_snapshot()
                ):
                    snapshot_to_promote = (
                        latest_static_snapshot if latest_static_snapshot is not None else model.actor
                    )
                    source_iteration = (
                        latest_static_snapshot_iteration if latest_static_snapshot is not None else iteration
                    )
                    if opponent_pool.add_snapshot(snapshot_to_promote, current_iteration=iteration):
                        latest_static_snapshot = None
                        print(
                            f"[MASAC {setting}] Thêm/cập nhật snapshot tại it={iteration} "
                            f"(pool={opponent_pool.count}/{config.max_snapshots}, từ it={source_iteration})"
                        )

            elapsed_seconds = max(1e-6, time.monotonic() - start_time)
            recent_episodes = episodes[-10:]
            snapshot_scores = list(opponent_pool.performance.values())
            snapshot_performance = {
                int(snapshot_id): round(float(score), 4)
                for snapshot_id, score in sorted(opponent_pool.performance.items())
            }
            heuristic_performance = {
                str(name): round(float(score), 4)
                for name, score in sorted(opponent_pool.heuristic_performance.items())
            }
            heuristic_hit_rates = {
                str(name): round(float(1.0 - opponent_pool.get_heuristic_miss_rate(name)), 4)
                for name in sorted(opponent_pool.heuristic_performance.keys())
            }
            entry = {
                "iter": iteration,
                "env_steps": env_steps,
                "vector_steps": vector_steps,
                "buffer_size": len(buffer),
                "aggregate_steps_per_second": round(env_steps / elapsed_seconds, 2),
                "vector_steps_per_second": round(vector_steps / elapsed_seconds, 2),
                "minutes": round(elapsed_seconds / 60.0, 3),
                "episodes": len(episodes),
                "snapshots": opponent_pool.count,
                "snapshot_performance": snapshot_performance,
                "snapshot_perf_mean": (round(float(np.mean(snapshot_scores)), 4) if snapshot_scores else float("nan")),
                "snapshot_perf_min": (round(float(np.min(snapshot_scores)), 4) if snapshot_scores else float("nan")),
                "snapshot_perf_max": (round(float(np.max(snapshot_scores)), 4) if snapshot_scores else float("nan")),
                "heuristic_performance": heuristic_performance,
                "heuristic_hit_rates": heuristic_hit_rates,
                "heuristic_progress_hit_rate": round(float(opponent_pool.heuristic_progress_hit_rate), 4),
                "loss": round(float(metrics["loss"]), 4),
                "actor_loss": round(float(metrics["actor_loss"]), 4),
                "critic_loss": round(float(metrics["critic_loss"]), 4),
                "alpha_loss": round(float(metrics["alpha_loss"]), 5),
                "alpha": round(float(metrics["alpha"]), 5),
                "entropy": round(float(metrics["entropy"]), 3),
                "normalized_entropy": round(float(metrics["normalized_entropy"]), 4),
                "target_entropy": round(float(metrics["target_entropy"]), 3),
                "q1_mean": round(float(metrics["q1_mean"]), 4),
                "q2_mean": round(float(metrics["q2_mean"]), 4),
                "td_error_abs": round(float(metrics["td_error_abs"]), 4),
                "validity_loss": round(float(metrics["validity_loss"]), 4),
                "invalid_mass_loss": round(float(metrics["invalid_mass_loss"]), 4),
                "invalid_probability_mass": round(float(metrics["invalid_probability_mass"]), 4),
                "grad_norm": round(float(metrics["grad_norm"]), 4),
                "grad_norm_pre_clip": round(float(metrics["grad_norm_pre_clip"]), 4),
                "grad_norm_post_clip": round(float(metrics["grad_norm_post_clip"]), 4),
                "grad_norm_actor": round(float(metrics["grad_norm_actor"]), 4),
                "grad_norm_critic": round(float(metrics["grad_norm_critic"]), 4),
                "epochs_run": int(metrics["epochs_run"]),
                "actor_epochs_run": int(metrics["actor_epochs_run"]),
                "critic_epochs_run": int(metrics["critic_epochs_run"]),
                "fast_slow_phase": str(metrics["fast_slow_phase"]),
                "update_to_weight_ratio": round(float(metrics["update_to_weight_ratio"]), 6),
                "update_to_weight_actor": round(float(metrics["update_to_weight_actor"]), 6),
                "update_to_weight_critic": round(float(metrics["update_to_weight_critic"]), 6),
                "move_percentage": round(float(metrics["move_percentage"]), 2),
                "stay_percentage": round(float(metrics["stay_percentage"]), 2),
                "attack_percentage": round(float(metrics["attack_percentage"]), 2),
                "learning_rate": float(metrics["learning_rate"]),
                "critic_learning_rate": float(metrics["critic_learning_rate"]),
                "target_entropy_ratio": round(float(metrics["target_entropy_ratio"]), 4),
                "win": (
                    float(np.mean([episode["winner"] == "red" for episode in recent_episodes]))
                    if recent_episodes
                    else float("nan")
                ),
                "kill_pct": (
                    float(np.mean([100.0 * episode["red_kills"] / episode["n_blue"] for episode in recent_episodes]))
                    if recent_episodes
                    else float("nan")
                ),
                "death_pct": (
                    float(np.mean([100.0 * episode["red_deaths"] / episode["n_red"] for episode in recent_episodes]))
                    if recent_episodes
                    else float("nan")
                ),
                "kd": (
                    sum(episode["red_kills"] for episode in recent_episodes)
                    / max(1, sum(episode["red_deaths"] for episode in recent_episodes))
                    if recent_episodes
                    else float("nan")
                ),
                "heal_total": (
                    round(float(np.mean([episode.get("red_heal_total", 0.0) for episode in recent_episodes])), 3)
                    if recent_episodes
                    else float("nan")
                ),
                "survival_hp": (
                    round(float(np.mean([episode.get("red_survival_hp", 0.0) for episode in recent_episodes])), 3)
                    if recent_episodes
                    else float("nan")
                ),
                "survival_hp_pct": (
                    round(float(np.mean([episode.get("red_survival_hp_pct", 0.0) for episode in recent_episodes])), 2)
                    if recent_episodes
                    else float("nan")
                ),
                "episode_length_mean": (
                    round(float(np.mean([episode["frames"] for episode in recent_episodes])), 1)
                    if recent_episodes
                    else float("nan")
                ),
            }
            history.append(entry)
            if iteration % config.print_every == 0:
                print(
                    f"[MASAC {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} ({entry['aggregate_steps_per_second']:.1f} step/s, "
                    f"buf={entry['buffer_size']}) | eps={len(episodes):4d} ep_len={entry['episode_length_mean']:.1f} | "
                    f"kill={entry['kill_pct']:5.1f}% | death={entry['death_pct']:5.1f}% | "
                    f"snaps={entry['snapshots']}(mean={entry['snapshot_perf_mean']:.2f})\n\t"
                    f"loss={entry['loss']:.4f} (actor={entry['actor_loss']:.4f}, "
                    f"critic={entry['critic_loss']:.4f}, td_err={entry['td_error_abs']:.3f}, "
                    f"Q={entry['q1_mean']:.2f}/{entry['q2_mean']:.2f}) | "
                    f"valid={entry['validity_loss']:.4f}, inv_mass={entry['invalid_mass_loss']:.4f}/{entry['invalid_probability_mass']:.3f}\n\t"
                    f"alpha={entry['alpha']:.4f} | H={entry['entropy']:.2f}/tgt={entry['target_entropy']:.2f} "
                    f"(norm={entry['normalized_entropy']:.3f}) | "
                    f"ep(a/c)={entry['actor_epochs_run']}/{entry['critic_epochs_run']}({entry['fast_slow_phase']}) | "
                    f"grad(a={entry['grad_norm_actor']:.2f}, c={entry['grad_norm_critic']:.2f}) | "
                    f"dW/W={entry['update_to_weight_ratio']:.2e}"
                )

            now = time.monotonic()
            iteration_elapsed = now - start_iteration
            estimated_iteration_seconds = (
                iteration_elapsed
                if estimated_iteration_seconds == 0.0
                else (estimated_iteration_seconds * 0.8 + iteration_elapsed * 0.2)
            )
    finally:
        envs.close()

    elapsed_total = max(1e-3, time.monotonic() - start_time)
    print(
        f"Hoàn tất MASAC [{setting}]: {elapsed_total:.1f}s | {env_steps} env_steps "
        f"({env_steps / elapsed_total:.1f} steps/s)"
    )
    return model, history, episodes
