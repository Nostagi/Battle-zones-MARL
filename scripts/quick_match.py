#!/usr/bin/env python3
"""Chạy nhanh một trận đấu, xuất GIF, thống kê 4 loại reward (CSV) và vẽ biểu đồ 2x2 cho mỗi phe.

Command:
    python scripts/quick_match.py --setting easy --seed 123 --v1 path/to/model1.pt --v2 path/to/model2.pt
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import battle_zones as bz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.common.reward_shaper import (
    PostActionContext,
    PreActionContext,
    RewardShaper,
    RewardShaperConfig,
)
from src.common.utils import RandomPolicy, load_policy, stack_obs, team_names

REWARD_TYPES = ("outcome", "contact", "healing", "crowding")


def _model_folder_name(model_path: Path | None) -> str:
    """Tạo tên thư mục dạng `<tên_model>_<version>` từ đường dẫn file `.pt` (hoặc `random` nếu None).

    Ví dụ: `models/mappo/v1.1/mappo_hard.pt` -> `mappo_hard_v1.1`.
    """
    if model_path is None:
        return "random"
    stem = model_path.stem
    parent = model_path.parent.name
    if parent and re.match(r"^v\d+", parent, flags=re.IGNORECASE) and not stem.endswith(f"_{parent}"):
        return f"{stem}_{parent}"
    return stem


def _build_reward_shapers() -> tuple[RewardShaper, dict[str, RewardShaper]]:
    """Khởi tạo shaper nền (chỉ env reward) và 4 shaper cho từng thành phần O / C / L / W."""
    base = RewardShaper(
        RewardShaperConfig(
            outcome_reward=0.0,
            contact_potential_reward=0.0,
            healing_reward=0.0,
            crowding_penalty=0.0,
        )
    )
    components = {
        "outcome": RewardShaper(
            RewardShaperConfig(
                contact_potential_reward=0.0,
                healing_reward=0.0,
                crowding_penalty=0.0,
            )
        ),
        "contact": RewardShaper(
            RewardShaperConfig(
                outcome_reward=0.0,
                healing_reward=0.0,
                crowding_penalty=0.0,
            )
        ),
        "healing": RewardShaper(
            RewardShaperConfig(
                outcome_reward=0.0,
                contact_potential_reward=0.0,
                crowding_penalty=0.0,
            )
        ),
        "crowding": RewardShaper(
            RewardShaperConfig(
                outcome_reward=0.0,
                contact_potential_reward=0.0,
                healing_reward=0.0,
            )
        ),
    }
    return base, components


def _save_rewards_csv(csv_path: Path, series: dict[str, np.ndarray]) -> None:
    """Lưu 4 chuỗi phần thưởng theo từng bước thời gian ra file CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    n_steps = len(series[REWARD_TYPES[0]])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *REWARD_TYPES])
        for step in range(n_steps):
            writer.writerow([step, *(f"{float(series[k][step]):.6f}" for k in REWARD_TYPES)])


def _save_rewards_plot(
    plot_path: Path,
    series: dict[str, np.ndarray],
    team_label: str,
    model_name: str,
    agent_name: str,
    alive_steps: int,
) -> None:
    """Vẽ lưới biểu đồ 2x2 thể hiện 4 loại reward theo thời gian cho tác tử đại diện."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(series[REWARD_TYPES[0]]))
    titles = {
        "outcome": "O — Outcome Reward",
        "contact": "C — Contact Potential (PBRS)",
        "healing": "L — Healing HP Gain",
        "crowding": "W — Crowding Penalty",
    }
    colors = {
        "outcome": "#1f77b4",
        "contact": "#ff7f0e",
        "healing": "#2ca02c",
        "crowding": "#d62728",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"{team_label} ({model_name}) — Representative: {agent_name} (alive {alive_steps}/{len(steps)} steps)",
        fontsize=12,
        fontweight="bold",
    )
    for ax, key in zip(axes.flat, REWARD_TYPES):
        vals = series[key]
        ax.plot(steps, vals, color=colors[key], linewidth=1.2)
        ax.set_title(f"{titles[key]} (sum={float(vals.sum()):.2f}, mean={float(vals.mean()):.4f})")
        ax.set_ylabel("Reward")
        ax.grid(True, alpha=0.3)

    axes[1, 0].set_xlabel("Step")
    axes[1, 1].set_xlabel("Step")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_match_and_export(
    red_policy,
    blue_policy,
    setting: str,
    seed: int,
    out_dir: Path,
    red_name: str,
    blue_name: str,
    max_cycles: int = 500,
    cell: int = 6,
    duration_ms: int = 60,
) -> tuple[dict, dict[str, Path]]:
    """Chạy 1 trận đấu, lưu GIF, 2 file CSV và 2 file biểu đồ 2x2 cho 2 phe."""
    base_shaper, shapers = _build_reward_shapers()
    env = bz.parallel_env(setting, max_cycles=max_cycles, **base_shaper.env_reward_args)
    obs, _ = env.reset(seed=seed)
    red_agents = team_names(env, "red")
    blue_agents = team_names(env, "blue")
    n_red, n_blue = len(red_agents), len(blue_agents)

    frames = [Image.fromarray(bz.render_state(env.state(), cell=cell))]
    alive_steps_red = np.zeros(n_red, dtype=np.int32)
    alive_steps_blue = np.zeros(n_blue, dtype=np.int32)
    red_history: dict[str, list[np.ndarray]] = {k: [] for k in REWARD_TYPES}
    blue_history: dict[str, list[np.ndarray]] = {k: [] for k in REWARD_TYPES}

    while env.agents:
        live = set(env.agents)
        xr, mr = stack_obs(obs, red_agents, live)
        xb, mb = stack_obs(obs, blue_agents, live)
        alive_steps_red += (mr > 0.5).astype(np.int32)
        alive_steps_blue += (mb > 0.5).astype(np.int32)

        ar = red_policy.act(xr)
        ab = blue_policy.act(xb)

        pre_red = PreActionContext(obs=xr, actions=ar)
        pre_blue = PreActionContext(obs=xb, actions=ab)

        actions = {n: int(a) for n, a, m in zip(red_agents, ar, mr) if m}
        actions.update({n: int(a) for n, a, m in zip(blue_agents, ab, mb) if m})
        next_obs, rewards, _terminated, _truncated, _info = env.step(actions)
        episode_done = len(env.agents) == 0

        live_post = next_obs.keys() if episode_done else set(env.agents)
        post_obs_r, _ = stack_obs(next_obs, red_agents, live_post)
        post_obs_b, _ = stack_obs(next_obs, blue_agents, live_post)

        state_r = env.state(team="red")
        state_b = env.state(team="blue")
        raw_rew_r = RewardShaper.rewards_to_array(rewards, red_agents)
        raw_rew_b = RewardShaper.rewards_to_array(rewards, blue_agents)

        post_red = PostActionContext(obs=post_obs_r, state=state_r, raw_rewards=raw_rew_r, done=episode_done)
        post_blue = PostActionContext(obs=post_obs_b, state=state_b, raw_rewards=raw_rew_b, done=episode_done)

        base_r = base_shaper.compute(pre_red, post_red)
        base_b = base_shaper.compute(pre_blue, post_blue)
        for key, shaper in shapers.items():
            red_history[key].append((shaper.compute(pre_red, post_red) - base_r).detach().cpu().numpy())
            blue_history[key].append((shaper.compute(pre_blue, post_blue) - base_b).detach().cpu().numpy())

        frames.append(Image.fromarray(bz.render_state(state_r, cell=cell)))
        obs = next_obs

    stats = env.get_stats()
    env.close()

    # Chọn 1 tác tử đại diện sống lâu nhất cho mỗi phe
    rep_red_idx = int(np.argmax(alive_steps_red))
    rep_blue_idx = int(np.argmax(alive_steps_blue))
    red_series = {k: np.stack(red_history[k], axis=0)[:, rep_red_idx] for k in REWARD_TYPES}
    blue_series = {k: np.stack(blue_history[k], axis=0)[:, rep_blue_idx] for k in REWARD_TYPES}

    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{setting}_seed{seed}"
    gif_path = out_dir / f"{prefix}.gif"
    red_csv_path = out_dir / f"{prefix}_red_rewards.csv"
    blue_csv_path = out_dir / f"{prefix}_blue_rewards.csv"
    red_plot_path = out_dir / f"{prefix}_red_rewards.png"
    blue_plot_path = out_dir / f"{prefix}_blue_rewards.png"

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    _save_rewards_csv(red_csv_path, red_series)
    _save_rewards_csv(blue_csv_path, blue_series)
    _save_rewards_plot(
        red_plot_path,
        red_series,
        team_label="Red Team",
        model_name=red_name,
        agent_name=red_agents[rep_red_idx],
        alive_steps=int(alive_steps_red[rep_red_idx]),
    )
    _save_rewards_plot(
        blue_plot_path,
        blue_series,
        team_label="Blue Team",
        model_name=blue_name,
        agent_name=blue_agents[rep_blue_idx],
        alive_steps=int(alive_steps_blue[rep_blue_idx]),
    )

    outputs = {
        "gif": gif_path,
        "red_csv": red_csv_path,
        "blue_csv": blue_csv_path,
        "red_plot": red_plot_path,
        "blue_plot": blue_plot_path,
    }
    return stats, outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy nhanh trận đấu, xuất GIF, CSV reward và biểu đồ 2x2.")
    parser.add_argument("--setting", choices=["easy", "hard"], default="easy", help="Bản đồ (mặc định: easy).")
    parser.add_argument("--seed", type=int, default=123, help="Seed trận đấu (mặc định: 123).")
    parser.add_argument("--max-cycles", type=int, default=500, help="Số bước tối đa của trận (mặc định: 500).")
    parser.add_argument("--v1", type=Path, default=None, help="Đường dẫn mô hình TorchScript đội đỏ (mặc định: RandomPolicy).")
    parser.add_argument("--v2", type=Path, default=None, help="Đường dẫn mô hình TorchScript đội xanh (mặc định: RandomPolicy).")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/quick_test"), help="Thư mục gốc lưu kết quả.")
    args = parser.parse_args()

    policy1 = load_policy(str(args.v1)) if args.v1 else RandomPolicy(seed=928)
    policy2 = load_policy(str(args.v2)) if args.v2 else RandomPolicy(seed=929)

    model1_tag = _model_folder_name(args.v1)
    model2_tag = _model_folder_name(args.v2)
    match_dir = args.out_dir / model1_tag / model2_tag

    stats, outputs = run_match_and_export(
        red_policy=policy1,
        blue_policy=policy2,
        setting=args.setting,
        seed=args.seed,
        out_dir=match_dir,
        red_name=model1_tag,
        blue_name=model2_tag,
        max_cycles=args.max_cycles,
    )
    print(f"Thư mục kết quả: {match_dir}")
    for key, path in outputs.items():
        print(f"  - {key}: {path}")
    print(f"Kết quả trận đấu: {stats}")


if __name__ == "__main__":
    main()
