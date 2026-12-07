"""Vòng lặp huấn luyện tối giản (`train_one_setting`): rollout -> Dual GAE -> PPO update."""

from __future__ import annotations

import time

import battle_zones as bz
import numpy as np
import torch

from src.algorithms.mappo.config import MAPPOConfig, MAPPO_CFG
from src.algorithms.mappo.net import MAPPOModel
from src.algorithms.mappo.trainer import MAPPOTrainer
from src.common.buffers.multi_env import MultiEnv
from src.common.buffers.rollout_buffer import DualRolloutBuffer
from src.common.pfsp_pool import PFSPPool
from src.common.utils import DEVICE, Policy, TorchPolicy, seed_everything, stack_obs, team_names


@torch.no_grad()
def _run_deterministic_eval(
    model: MAPPOModel,
    setting: str,
    seed: int,
    n_episodes: int,
    max_cycles: int,
    opponent_policy: Policy,
    deadline: float | None = None,
) -> dict[str, float]:
    """Đánh giá định kỳ bằng Actor tất định (`deterministic=True`), không cập nhật buffer."""
    was_training = model.training
    eval_policy = TorchPolicy(model.actor, device=DEVICE, deterministic=True)
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    red_names = team_names(env, "red")
    blue_names = team_names(env, "blue")
    stats_list: list[dict] = []
    try:
        for k in range(int(n_episodes)):
            if deadline is not None and time.monotonic() + 2.0 >= deadline:
                break
            obs, _ = env.reset(seed=seed + 50000 + k)
            while env.agents:
                live = set(env.agents)
                xr, mr = stack_obs(obs, red_names, live)
                xb, mb = stack_obs(obs, blue_names, live)
                ar = eval_policy.act(xr)
                ab = opponent_policy.act(xb)
                actions = {n: int(a) for n, a, m in zip(red_names, ar, mr) if m}
                actions.update({n: int(a) for n, a, m in zip(blue_names, ab, mb) if m})
                obs, *_ = env.step(actions)
            stats_list.append(env.get_stats())
    finally:
        env.close()
        model.train(was_training)

    if not stats_list:
        return {"eval_win": float("nan"), "eval_kd": float("nan")}
    kills = sum(s["red_kills"] for s in stats_list)
    deaths = sum(s["red_deaths"] for s in stats_list)
    return {
        "eval_win": float(np.mean([s["winner"] == "red" for s in stats_list])),
        "eval_kd": float(kills / max(1, deaths)),
    }


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: MAPPOConfig = MAPPO_CFG):
    seed_everything(seed)
    num_envs = cfg.num_envs
    rollout_len = cfg.rollout_len

    envs = MultiEnv(setting, seed, cfg)
    model = MAPPOModel(cfg.net)
    trainer = MAPPOTrainer(model, cfg, device=DEVICE)
    opponent_pool = PFSPPool(seed, max_snapshots=cfg.max_snapshots)

    buffer_device = cfg.buffer_device if cfg.buffer_device is not None else DEVICE
    obs_h, obs_w, obs_c = envs.obs_shape
    state_h, state_w, state_c = envs.state_shape
    buffer = DualRolloutBuffer(
        rollout_len=rollout_len,
        num_envs=num_envs,
        num_agents=envs.num_agents,
        obs_chw_shape=(obs_c, obs_h, obs_w),
        state_chw_shape=(state_c, state_h, state_w),
        device=buffer_device,
    )

    batch = envs.reset_all()

    start = time.monotonic()
    deadline = start + budget_seconds
    now = start
    estimate_elapse = 0.0
    last_snap_time = start
    last_snap_ep = 0
    warmup_ended = cfg.warmup_frac <= 0.0
    iteration = 0
    env_steps = 0
    history = []
    episodes = []

    # Khởi tạo đối thủ cho từng env; chỉ đổi đối thủ khi episode của env đó kết thúc
    heuristic_miss = PFSPPool.compute_heuristic_miss_rate(0.0, cfg.warmup_frac, cfg.heuristic_full_hit_frac)
    opponents = [
        opponent_pool.sample_episode_opponent(
            warmup_only=not warmup_ended,
            heuristic_prob=cfg.heuristic_prob,
            heuristic_miss=heuristic_miss,
        )
        for _ in range(num_envs)
    ]

    try:
        while now + max(2.5, estimate_elapse) < deadline:
            iteration += 1
            start_iteration = time.monotonic()
            buffer.reset()

            progress = min(1.0, (start_iteration - start) / max(1e-3, budget_seconds))
            selfplay_enabled = progress >= cfg.warmup_frac
            if selfplay_enabled and not warmup_ended:
                warmup_ended = True
                print(
                    f"[MAPPO {setting}] Kết thúc warmup tại it={iteration} "
                    f"(bật Heuristic + PFSP, tắt hoàn toàn RandomPolicy)"
                )

            # Cập nhật tỉ lệ đánh trượt của Heuristic tuyến tính theo thời gian (1.0 -> 0.0 tại heuristic_full_hit_frac)
            heuristic_miss = PFSPPool.compute_heuristic_miss_rate(
                progress, cfg.warmup_frac, cfg.heuristic_full_hit_frac
            )
            opponent_pool.set_heuristic_miss_rate(heuristic_miss)

            # Cập nhật lưu & đào thải snapshot theo thời gian thực, win-rate trigger (>=85%) hoặc pool broken
            recent_wins = (
                float(np.mean([ep["winner"] == "red" for ep in episodes[-cfg.win_trigger_window :]]))
                if len(episodes) >= cfg.win_trigger_min_episodes
                else 0.0
            )
            win_trigger = (
                selfplay_enabled
                and recent_wins >= cfg.win_trigger_threshold
                and (len(episodes) - last_snap_ep >= cfg.win_trigger_min_episodes)
            )
            if selfplay_enabled and (
                opponent_pool.count == 0
                or (start_iteration - last_snap_time >= cfg.snapshot_interval_sec)
                or win_trigger
                or opponent_pool.broken
            ):
                opponent_pool.add_snapshot(model.actor)
                last_snap_time = start_iteration
                last_snap_ep = len(episodes)
                print(
                    f"[MAPPO {setting}] Thêm snapshot #{opponent_pool.count} tại it={iteration} "
                    f"(t={(start_iteration - start):.0f}s, win={recent_wins * 100:.0f}%)"
                )

            opp_start_kd = envs.get_kill_deaths()

            # ---------------- PHA 1: THU THẬP ROLLOUT ----------------
            for _step in range(rollout_len):
                obs_chw, state_chw, actions, log_probs, v_self, v_team, action_masks = trainer.act_and_value(
                    batch.obs_red,
                    batch.state,
                )

                step_res = envs.step_batch_dual(batch, actions, opponents)
                env_steps += num_envs
                for env_idx, stats in step_res.finished_episodes:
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
                    # Chỉ đổi opponent khi episode của env_idx kết thúc
                    opponents[env_idx] = opponent_pool.sample_episode_opponent(
                        warmup_only=not selfplay_enabled,
                        heuristic_prob=cfg.heuristic_prob,
                        heuristic_miss=heuristic_miss,
                    )
                    opp_start_kd[env_idx] = (0, 0)

                trunc_self_v = torch.zeros((num_envs, envs.num_agents), dtype=torch.float32, device=DEVICE)
                trunc_team_v = torch.zeros((num_envs,), dtype=torch.float32, device=DEVICE)
                if step_res.trunc_batch is not None:
                    trunc_indices, obs_tr, alive_tr, state_tr = step_res.trunc_batch
                    v_s_tr, v_t_tr = trainer.bootstrap_values(obs_tr, alive_tr, state_tr)
                    trunc_self_v[trunc_indices] = v_s_tr
                    trunc_team_v[trunc_indices] = v_t_tr

                buffer.add(
                    obs_chw=obs_chw,
                    state_chw=state_chw,
                    actions=actions,
                    action_masks=action_masks,
                    log_probs=log_probs,
                    self_rewards=step_res.self_rewards,
                    team_rewards=step_res.team_rewards,
                    self_values=v_self,
                    team_values=v_team,
                    self_dones=step_res.self_dones,
                    self_truncations=step_res.self_truncations,
                    team_dones=step_res.team_dones,
                    team_truncations=step_res.team_truncations,
                    alive_masks=batch.alive_red,
                    trunc_self_values=trunc_self_v,
                    trunc_team_values=trunc_team_v,
                )
                batch = step_res.next_batch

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

            # ---------------- PHA 2: TÍNH DUAL GAE ----------------
            last_v_self, last_v_team = trainer.bootstrap_values(batch.obs_red, batch.alive_red, batch.state)
            buffer.compute_dual_gae(
                last_self_values=last_v_self,
                last_team_values=last_v_team,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                alpha=cfg.reward_alpha,
            )

            # ---------------- PHA 3: CẬP NHẬT PPO ----------------
            metrics = trainer.update(buffer, progress=progress, deadline=deadline)

            # ---------------- PHA 4: ĐÁNH GIÁ TẤT ĐỊNH ĐỊNH KỲ (B7) ----------------
            eval_win = float("nan")
            eval_kd = float("nan")
            if (
                cfg.eval_every_iters > 0
                and cfg.eval_episodes > 0
                and iteration % cfg.eval_every_iters == 0
                and time.monotonic() + 3.0 < deadline
            ):
                eval_opp = opponent_pool.heuristics.get(cfg.eval_opponent, opponent_pool.heuristics["random"])
                eval_res = _run_deterministic_eval(
                    model=model,
                    setting=setting,
                    seed=seed,
                    n_episodes=cfg.eval_episodes,
                    max_cycles=cfg.max_cycles,
                    opponent_policy=eval_opp,
                    deadline=deadline,
                )
                eval_win = eval_res["eval_win"]
                eval_kd = eval_res["eval_kd"]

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
                self_critic_loss=round(metrics["self_critic_loss"], 4),
                team_critic_loss=round(metrics["team_critic_loss"], 4),
                entropy=round(metrics["entropy"], 3),
                approx_kl=round(metrics["approx_kl"], 5),
                clip_fraction=round(metrics["clip_fraction"], 4),
                grad_norm=round(metrics["grad_norm"], 4),
                grad_norm_shared=round(metrics["grad_norm_shared"], 4),
                grad_norm_actor=round(metrics["grad_norm_actor"], 4),
                grad_norm_critic=round(metrics["grad_norm_critic"], 4),
                epochs_run=int(metrics["epochs_run"]),
                self_explained_var=round(metrics["self_explained_var"], 4),
                team_explained_var=round(metrics["team_explained_var"], 4),
                move_pct=round(metrics["move_pct"], 2),
                stay_pct=round(metrics["stay_pct"], 2),
                attack_pct=round(metrics["attack_pct"], 2),
                lr=float(metrics["lr"]),
                shared_lr=float(metrics["shared_lr"]),
                ent_coef=round(metrics["ent_coef"], 5),
                eval_win=eval_win,
                eval_kd=eval_kd,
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
            if iteration % cfg.print_every == 0 or not np.isnan(eval_win):
                eval_str = (
                    f" | eval({cfg.eval_opponent}): win={eval_win * 100:5.1f}% K/D={eval_kd:.2f}"
                    if not np.isnan(eval_win)
                    else ""
                )
                print(
                    f"[MAPPO {setting}] {entry['minutes']:5.1f}min ({progress * 100:5.1f}%) | "
                    f"it={iteration:4d} | steps={env_steps:7d} | eps={len(episodes):4d} | "
                    f"win={entry['win'] * 100:5.1f}% | kill={entry['kill_pct']:5.1f}% | "
                    f"death={entry['death_pct']:5.1f}% | K/D={entry['kd']:.2f}{eval_str}\n\t"
                    f"loss={entry['loss']:.4f} (actor={entry['actor_loss']:.4f}, "
                    f"v_self={entry['self_critic_loss']:.4f}, v_team={entry['team_critic_loss']:.4f}) | "
                    f"ent={entry['entropy']:.2f} | lr={entry['lr']:.1e}/{entry['shared_lr']:.1e} "
                    f"kl={entry['approx_kl']:.4f} ep={entry['epochs_run']} | "
                    f"gn(s/a/c)={entry['grad_norm_shared']:.2f}/{entry['grad_norm_actor']:.2f}/{entry['grad_norm_critic']:.2f}"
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
