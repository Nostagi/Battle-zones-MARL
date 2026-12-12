"""Vòng lặp huấn luyện MAPPO (`train_one_setting`): rollout thống nhất -> GAE -> PPO update."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from src.algorithms.mappo.config import MAPPOConfig, MAPPO_CONFIG
from src.algorithms.mappo.net import MAPPOModel
from src.algorithms.mappo.trainer import MAPPOTrainer, RunningRewardScaler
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
    """Lấy mẫu cặp đấu `(opponent, actor_deterministic)` cho một episode mới; trạng thái tất định giữ cố định suốt episode."""
    actor_deterministic = float(episode_rng.random()) < float(actor_deterministic_probability)
    opponent_id, opponent_policy = opponent_pool.sample_episode_opponent(
        warmup_only=warmup_only,
        heuristic_miss=heuristic_miss_rate,
        heuristic_ratio=heuristic_opponent_ratio,
    )

    # Tỉ lệ deterministic CHỈ áp dụng cho TorchPolicy (mạng neural / checkpoint);
    # đối thủ heuristic luôn giữ nguyên theo lịch trình `heuristic_miss_rate` của pool.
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
    config: MAPPOConfig = MAPPO_CONFIG,
):
    """Huấn luyện MAPPO cho một kịch bản (`easy` hoặc `hard`) trong ngân sách thời gian thực."""
    seed_everything(seed)
    num_envs = int(config.num_envs)
    rollout_length = int(config.rollout_length)

    envs = MultiEnv(setting, seed, config)
    model = MAPPOModel(config.network)
    trainer = MAPPOTrainer(model, config, device=DEVICE)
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
    # Bộ đệm chỉ lưu 2 tensor state đã nén (9, 15, 15) và (9, 9, 9) thay cho (7, 45, 45)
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
    latest_static_snapshot_iteration = 0
    snapshot_cooldown_remaining = 0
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
            buffer.reset()

            progress = min(1.0, (start_iteration - start_time) / max(1e-3, budget_seconds))
            selfplay_enabled = progress >= config.warmup_fraction
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(
                    f"[MAPPO {setting}] Kết thúc warmup tại it={iteration} "
                    f"(bật PFSP gộp Heuristic + Snapshots, tắt hoàn toàn RandomPolicy)"
                )

            heuristic_miss_rate = PFSPPool.compute_heuristic_miss_rate(
                progress,
                config.warmup_fraction,
                config.heuristic_full_hit_fraction,
                hit_rate_start=config.heuristic_hit_rate_start,
            )
            opponent_pool.set_heuristic_miss_rate(heuristic_miss_rate)

            # Lưu tĩnh bản sao Actor mỗi `static_snapshot_every_iterations` iter, chưa đưa vào pool làm opponent
            if iteration % int(config.static_snapshot_every_iterations) == 0:
                static_actor = copy.deepcopy(model.actor).to("cpu").eval()
                for parameter in static_actor.parameters():
                    parameter.requires_grad_(False)
                latest_static_snapshot = static_actor
                latest_static_snapshot_iteration = iteration

            # ---------------- PHA 1: THU THẬP ROLLOUT ----------------
            for _step in range(rollout_length):
                deterministic_tensor = torch.tensor(actor_deterministic_flags, dtype=torch.bool, device=DEVICE)
                (
                    obs_chw,
                    state_fine_chw,
                    state_coarse_chw,
                    actions,
                    log_probs,
                    value_outputs,
                    _action_masks,
                ) = trainer.act_and_value(
                    batch.obs_red,
                    batch.state_fine,
                    batch.state_coarse,
                    deterministic=deterministic_tensor,
                )

                # Mô phỏng toàn bộ E môi trường trước rồi tính 1 reward hợp nhất theo batch
                step_result = envs.step_batch(batch, actions, opponents)
                env_steps += num_envs
                vector_steps += 1

                for env_index, stats in step_result.finished_episodes:
                    episodes.append(stats)
                    # Chỉ cập nhật đánh giá Win_EMA mỗi khi đối thủ hoàn thành trọn vẹn 1 episode
                    opponent_pool.update_outcome(
                        opponents[env_index][0],
                        end_kills=stats["red_kills"],
                        end_deaths=stats["red_deaths"],
                        winner=stats["winner"],
                        team_size=stats["n_red"],
                    )
                    # Chỉ đổi chế độ deterministic và đối thủ khi episode hiện tại vừa kết thúc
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
                    values=value_outputs,
                    dones=step_result.dones,
                    masks=batch.alive_red,
                    truncations=step_result.truncations,
                    truncation_values=truncation_values,
                )
                batch = step_result.next_batch

            # ---------------- PHA 2: TÍNH GAE TRÊN GAIN CHUNG ----------------
            last_values = trainer.bootstrap_values(
                batch.obs_red,
                batch.alive_red,
                batch.state_fine,
                batch.state_coarse,
            )
            buffer.compute_gae(
                last_values=last_values,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            if buffer.step > 0 and float(config.return_clip_value) > 0.0:
                return_limit = float(config.return_clip_value)
                buffer.returns[: buffer.step].clamp_(-return_limit, return_limit)
                buffer.advantages[: buffer.step] = buffer.returns[: buffer.step] - buffer.values[: buffer.step]

            # ---------------- PHA 3: CẬP NHẬT PPO + AUXILIARY ----------------
            metrics = trainer.update(buffer, progress=progress, deadline=deadline)

            if selfplay_enabled:
                pruned_snapshots = opponent_pool.prune_snapshots(
                    iteration,
                    max_lifetime_iterations=config.snapshot_max_lifetime_iterations,
                    evict_performance_threshold=config.snapshot_evict_performance_threshold,
                )
                for pruned_id, pruned_reason in pruned_snapshots:
                    print(
                        f"[MAPPO {setting}] Thay máu loại snapshot #{pruned_id} tại it={iteration} "
                        f"({pruned_reason}, còn {opponent_pool.count}/{config.max_snapshots})"
                    )

            # Cập nhật snapshot pool:
            # - Nếu KL early stop: đưa/thay thế snapshot ở lần đầu, cấm thêm (kể cả định kỳ) trong 5 iter tới và reset nếu lặp lại.
            # - Nếu không trong thời gian bị ban và pool chưa đầy: thêm định kỳ mỗi `periodic_snapshot_every_iterations` iter.
            if selfplay_enabled and bool(metrics["kl_early_stopped"]):
                if snapshot_cooldown_remaining == 0:
                    if opponent_pool.can_accept_snapshot():
                        snapshot_to_promote = (
                            latest_static_snapshot if latest_static_snapshot is not None else model.actor
                        )
                        source_iteration = (
                            latest_static_snapshot_iteration if latest_static_snapshot is not None else iteration
                        )
                        if opponent_pool.add_snapshot(snapshot_to_promote, current_iteration=iteration):
                            latest_static_snapshot = None
                            snapshot_cooldown_remaining = int(config.snapshot_kl_cooldown_iterations)
                            print(
                                f"[MAPPO {setting}] KL early stop tại it={iteration} -> lưu/thay thế snapshot "
                                f"(pool={opponent_pool.count}, từ it={source_iteration}, "
                                f"cấm thêm snapshot trong {snapshot_cooldown_remaining} iter tới)"
                            )
                    else:
                        max_snapshot_performance = (
                            max(opponent_pool.performance.values()) if opponent_pool.performance else 0.0
                        )
                        print(
                            f"[MAPPO {setting}] KL early stop tại it={iteration} -> bỏ qua thay thế snapshot "
                            f"(pool đầy {opponent_pool.count}/{config.max_snapshots}, "
                            f"max_perf={max_snapshot_performance:.3f} < {config.snapshot_replace_performance_threshold:.2f})"
                        )
                else:
                    snapshot_cooldown_remaining = int(config.snapshot_kl_cooldown_iterations)
                    print(
                        f"[MAPPO {setting}] KL early stop lặp lại tại it={iteration} -> bỏ qua snapshot, "
                        f"reset cooldown về {snapshot_cooldown_remaining} iter"
                    )
            else:
                if snapshot_cooldown_remaining > 0:
                    snapshot_cooldown_remaining -= 1
                elif (
                    selfplay_enabled
                    and opponent_pool.count < int(config.max_snapshots)
                    and iteration % int(config.periodic_snapshot_every_iterations) == 0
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
                            f"[MAPPO {setting}] Thêm snapshot định kỳ tại it={iteration} "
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
                "entropy": round(float(metrics["entropy"]), 3),
                "normalized_entropy": round(float(metrics["normalized_entropy"]), 4),
                "validity_loss": round(float(metrics["validity_loss"]), 4),
                "invalid_mass_loss": round(float(metrics["invalid_mass_loss"]), 4),
                "invalid_probability_mass": round(float(metrics["invalid_probability_mass"]), 4),
                "approx_kl": round(float(metrics["approx_kl"]), 5),
                "approx_kl_median": round(float(metrics["approx_kl_median"]), 5),
                "approx_kl_p90": round(float(metrics["approx_kl_p90"]), 5),
                "clip_fraction": round(float(metrics["clip_fraction"]), 4),
                "ratio_mean": round(float(metrics["ratio_mean"]), 4),
                "ratio_std": round(float(metrics["ratio_std"]), 4),
                "ratio_max": round(float(metrics["ratio_max"]), 4),
                "grad_norm": round(float(metrics["grad_norm"]), 4),
                "grad_norm_pre_clip": round(float(metrics["grad_norm_pre_clip"]), 4),
                "grad_norm_post_clip": round(float(metrics["grad_norm_post_clip"]), 4),
                "grad_norm_actor": round(float(metrics["grad_norm_actor"]), 4),
                "grad_norm_critic": round(float(metrics["grad_norm_critic"]), 4),
                "epochs_run": int(metrics["epochs_run"]),
                "actor_epochs_run": int(metrics["actor_epochs_run"]),
                "critic_epochs_run": int(metrics["critic_epochs_run"]),
                "kl_early_stopped": bool(metrics["kl_early_stopped"]),
                "fast_slow_phase": str(metrics["fast_slow_phase"]),
                "explained_variance": round(float(metrics["explained_variance"]), 4),
                "target_return_mean": round(float(metrics["target_return_mean"]), 4),
                "target_return_std": round(float(metrics["target_return_std"]), 4),
                "target_return_min": round(float(metrics["target_return_min"]), 4),
                "target_return_max": round(float(metrics["target_return_max"]), 4),
                "gae_advantage_mean": round(float(metrics["gae_advantage_mean"]), 4),
                "gae_advantage_std": round(float(metrics["gae_advantage_std"]), 4),
                "gae_advantage_abs_mean": round(float(metrics["gae_advantage_abs_mean"]), 4),
                "gae_advantage_clip_fraction": round(float(metrics["gae_advantage_clip_fraction"]), 4),
                "value_calibration_bias": round(float(metrics["value_calibration_bias"]), 4),
                "value_calibration_mae": round(float(metrics["value_calibration_mae"]), 4),
                "value_calibration_slope": round(float(metrics["value_calibration_slope"]), 4),
                "value_calibration_intercept": round(float(metrics["value_calibration_intercept"]), 4),
                "value_calibration_bins": metrics["value_calibration_bins"],
                "update_to_weight_ratio": round(float(metrics["update_to_weight_ratio"]), 6),
                "update_to_weight_actor": round(float(metrics["update_to_weight_actor"]), 6),
                "update_to_weight_critic": round(float(metrics["update_to_weight_critic"]), 6),
                "epoch_approx_kl": [round(float(value), 6) for value in metrics["epoch_approx_kl"]],
                "epoch_approx_kl_median": [round(float(value), 6) for value in metrics["epoch_approx_kl_median"]],
                "epoch_approx_kl_p90": [round(float(value), 6) for value in metrics["epoch_approx_kl_p90"]],
                "epoch_clip_fraction": [round(float(value), 5) for value in metrics["epoch_clip_fraction"]],
                "epoch_ratio_mean": [round(float(value), 5) for value in metrics["epoch_ratio_mean"]],
                "epoch_ratio_max": [round(float(value), 5) for value in metrics["epoch_ratio_max"]],
                "epoch_grad_norm_pre_clip": [round(float(value), 5) for value in metrics["epoch_grad_norm_pre_clip"]],
                "epoch_grad_norm_post_clip": [round(float(value), 5) for value in metrics["epoch_grad_norm_post_clip"]],
                "move_percentage": round(float(metrics["move_percentage"]), 2),
                "stay_percentage": round(float(metrics["stay_percentage"]), 2),
                "attack_percentage": round(float(metrics["attack_percentage"]), 2),
                "learning_rate": float(metrics["learning_rate"]),
                "critic_learning_rate": float(metrics["critic_learning_rate"]),
                "entropy_coef": round(float(metrics["entropy_coef"]), 5),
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
                kl_tag = " [KL-STOP]" if entry["kl_early_stopped"] else ""
                print(
                    f"[MAPPO {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} ({entry['aggregate_steps_per_second']:.1f} step/s, "
                    f"vec={entry['vector_steps_per_second']:.1f}/s) | eps={len(episodes):4d} "
                    f"ep_len={entry['episode_length_mean']:.1f} | "
                    f"kill={entry['kill_pct']:5.1f}% | death={entry['death_pct']:5.1f}% | "
                    f"heal={entry['heal_total']:.2f} | surv_hp={entry['survival_hp']:.2f} ({entry['survival_hp_pct']:.1f}%) | "
                    f"snaps={entry['snapshots']}(mean={entry['snapshot_perf_mean']:.2f})\n\t"
                    f"loss={entry['loss']:.4f} (actor={entry['actor_loss']:.4f}, "
                    f"critic={entry['critic_loss']:.4f}, valid={entry['validity_loss']:.4f}, "
                    f"inv_mass={entry['invalid_mass_loss']:.4f}/{entry['invalid_probability_mass']:.3f}) | "
                    f"ev={entry['explained_variance']:.3f}\n\t"
                    f"entropy(raw/norm)={entry['entropy']:.2f}/{entry['normalized_entropy']:.3f} | "
                    f"kl(m/med/p90)={entry['approx_kl']:.4f}/{entry['approx_kl_median']:.4f}/"
                    f"{entry['approx_kl_p90']:.4f}{kl_tag} clip={entry['clip_fraction']:.3f} "
                    f"ratio(m/max)={entry['ratio_mean']:.3f}/{entry['ratio_max']:.2f} "
                    f"ep(a/c)={entry['actor_epochs_run']}/{entry['critic_epochs_run']}({entry['fast_slow_phase']}) | "
                    f"grad(pre/post)={entry['grad_norm_pre_clip']:.2f}/{entry['grad_norm_post_clip']:.2f} "
                    f"[a={entry['grad_norm_actor']:.2f}, c={entry['grad_norm_critic']:.2f}] | "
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
        f"Hoàn tất MAPPO [{setting}]: {elapsed_total:.1f}s | {env_steps} env_steps "
        f"({env_steps / elapsed_total:.1f} steps/s)"
    )
    return model, history, episodes
