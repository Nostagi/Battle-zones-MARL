#!/usr/bin/env python3
"""Chạy trận đấu nhanh, xuất GIF, thống kê 5 chuỗi reward (env + O/C/L/W) ra CSV và vẽ biểu đồ cho mỗi phe.

Ví dụ:
    python scripts/quick_match.py --setting easy --seed 123 --v1 models/mappo/v1.1/mappo_hard.pt
    python scripts/quick_match.py --setting easy --seed 123 --v1 models/mappo/v1.1/mappo_hard.pt --v2 models/qmix/v1/qmix_hard.pt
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
from battle_zones.env import ATTACK_OFFSETS as BZ_ATTACK_OFFSETS
from battle_zones.env import MOVE_OFFSETS as BZ_MOVE_OFFSETS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from PIL import Image

from src.common.pfsp_pool import PFSPPool
from src.common.reward_shaper import (
    PostActionContext,
    PreActionContext,
    RewardShaper,
    RewardShaperConfig,
)
from src.common.utils import Policy, TorchPolicy, load_policy, stack_obs, team_names

REWARD_TYPES = ("env", "outcome", "contact", "healing", "crowding")
HEURISTIC_KEYWORD = "heuristic"

BZ_N_MOVE = len(BZ_MOVE_OFFSETS)
BZ_MOV_R = np.array([6 + dy for _dx, dy in BZ_MOVE_OFFSETS], dtype=np.int64)
BZ_MOV_C = np.array([6 + dx for dx, _dy in BZ_MOVE_OFFSETS], dtype=np.int64)
BZ_ATT_R = np.array([6 + dy for _dx, dy in BZ_ATTACK_OFFSETS], dtype=np.int64)
BZ_ATT_C = np.array([6 + dx for dx, _dy in BZ_ATTACK_OFFSETS], dtype=np.int64)


def _compute_valid_action_mask(obs: np.ndarray) -> np.ndarray:
    """Tính mặt nạ hành động hợp lệ `(N, 21)` từ quan sát `(N, 13, 13, 7)` theo luật C++."""
    num_agents = len(obs)
    valid = np.zeros((num_agents, bz.N_ACTIONS), dtype=bool)
    if num_agents == 0:
        return valid
    mov_cells = obs[:, BZ_MOV_R, BZ_MOV_C, :]
    valid[:, :BZ_N_MOVE] = (mov_cells[..., 0] + mov_cells[..., 1] + mov_cells[..., 3]) < 0.5
    valid[:, 6] = True
    valid[:, BZ_N_MOVE:] = obs[:, BZ_ATT_R, BZ_ATT_C, 3] > 0.5
    return valid


def _init_action_stats() -> dict[str, float | int]:
    return {
        "total_decisions": 0,
        "chosen_move_valid": 0,
        "chosen_move_invalid": 0,
        "chosen_attack_valid": 0,
        "chosen_attack_invalid": 0,
        "prob_move_invalid_sum": 0.0,
        "prob_attack_invalid_sum": 0.0,
    }


@torch.no_grad()
def _accumulate_action_stats(
    stats: dict[str, float | int],
    policy: Policy,
    obs_all: np.ndarray,
    alive_mask: np.ndarray,
    actions_all: np.ndarray,
) -> None:
    """Cộng dồn số lượng Move/Attack hợp lệ/không hợp lệ và Prob Mass không hợp lệ (nếu là TorchPolicy)."""
    alive_idx = alive_mask > 0.5
    if not np.any(alive_idx):
        return
    obs_alive = obs_all[alive_idx]
    actions_alive = actions_all[alive_idx]
    num_alive = int(obs_alive.shape[0])

    valid_mask = _compute_valid_action_mask(obs_alive)
    chosen_valid = valid_mask[np.arange(num_alive), actions_alive]
    is_move = actions_alive < BZ_N_MOVE

    stats["total_decisions"] += num_alive
    stats["chosen_move_valid"] += int(np.sum(is_move & chosen_valid))
    stats["chosen_move_invalid"] += int(np.sum(is_move & (~chosen_valid)))
    stats["chosen_attack_valid"] += int(np.sum((~is_move) & chosen_valid))
    stats["chosen_attack_invalid"] += int(np.sum((~is_move) & (~chosen_valid)))

    if hasattr(policy, "m") and hasattr(policy, "device"):
        logits = policy.m(torch.as_tensor(obs_alive, dtype=torch.float32, device=policy.device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs_np = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        mov_valid = valid_mask[:, :BZ_N_MOVE]
        att_valid = valid_mask[:, BZ_N_MOVE:]
        stats["prob_move_invalid_sum"] += float((probs_np[:, :BZ_N_MOVE] * (~mov_valid)).sum())
        stats["prob_attack_invalid_sum"] += float((probs_np[:, BZ_N_MOVE:] * (~att_valid)).sum())


def _finalize_action_stats(stats: dict[str, float | int]) -> dict[str, float]:
    total = max(1, int(stats["total_decisions"]))
    move_total = int(stats["chosen_move_valid"]) + int(stats["chosen_move_invalid"])
    attack_total = int(stats["chosen_attack_valid"]) + int(stats["chosen_attack_invalid"])
    return {
        "move_pct": 100.0 * move_total / total,
        "attack_pct": 100.0 * attack_total / total,
        "move_invalid_pct": 100.0 * int(stats["chosen_move_invalid"]) / total,
        "attack_invalid_pct": 100.0 * int(stats["chosen_attack_invalid"]) / total,
        "prob_move_invalid_pct": 100.0 * float(stats["prob_move_invalid_sum"]) / total,
        "prob_attack_invalid_pct": 100.0 * float(stats["prob_attack_invalid_sum"]) / total,
    }


def _save_action_validity_plot(
    plot_path: Path,
    team_rows: list[tuple[str, dict[str, float]]],
    setting: str,
    seed: int,
) -> None:
    """Vẽ biểu đồ 100% Move/Attack, Invalid đã chọn (gạch chéo) và Invalid Prob Mass (tô nhạt đè)."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    y_labels = [label for label, _ in team_rows]
    mv_tot = np.array([row["move_pct"] for _, row in team_rows], dtype=np.float64)
    at_tot = np.array([row["attack_pct"] for _, row in team_rows], dtype=np.float64)
    mv_inv = np.array([row["move_invalid_pct"] for _, row in team_rows], dtype=np.float64)
    at_inv = np.array([row["attack_invalid_pct"] for _, row in team_rows], dtype=np.float64)
    pmv_inv = np.array([row["prob_move_invalid_pct"] for _, row in team_rows], dtype=np.float64)
    pat_inv = np.array([row["prob_attack_invalid_pct"] for _, row in team_rows], dtype=np.float64)

    n_rows = len(team_rows)
    y = np.arange(n_rows, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(14.0, max(3.8, 1.15 * n_rows + 1.8)))
    c_mv_valid, c_mv_inv, c_mv_prob = "#2563eb", "#1d4ed8", "#bfdbfe"
    c_at_valid, c_at_inv, c_at_prob = "#ea580c", "#c2410c", "#fed7aa"
    bar_h = 0.48

    ax.barh(y, mv_tot, height=bar_h, color=c_mv_valid, edgecolor="none", zorder=2)
    ax.barh(y, at_tot, left=mv_tot, height=bar_h, color=c_at_valid, edgecolor="none", zorder=2)
    for yi, x_split in zip(y, mv_tot):
        ax.plot([x_split, x_split], [yi - bar_h / 2.0, yi + bar_h / 2.0], color="white", linewidth=1.8, zorder=4)

    ax.barh(y, mv_inv, left=0.0, height=bar_h, color=c_mv_inv, hatch="////", edgecolor="#eff6ff", linewidth=0.0, zorder=3)
    ax.barh(y, at_inv, left=100.0 - at_inv, height=bar_h, color=c_at_inv, hatch="////", edgecolor="#fff7ed", linewidth=0.0, zorder=3)
    ax.barh(y, pmv_inv, left=0.0, height=bar_h, color=c_mv_prob, alpha=0.55, edgecolor="#60a5fa", linewidth=0.7, zorder=4)
    ax.barh(y, pat_inv, left=100.0 - pat_inv, height=bar_h, color=c_at_prob, alpha=0.55, edgecolor="#fb923c", linewidth=0.7, zorder=4)
    ax.barh(y, np.full(n_rows, 100.0), height=bar_h, color="none", edgecolor="#334155", linewidth=0.8, zorder=6)

    for idx, yi in enumerate(y):
        ax.text(
            0.0,
            yi - bar_h / 2.0 - 0.08,
            f"Move {mv_tot[idx]:.1f}%  |  Inv: {mv_inv[idx]:.2f}%  |  P(Inv): {pmv_inv[idx]:.2f}%",
            ha="left",
            va="bottom",
            fontsize=8.8,
            color="#1e3a8a",
            fontweight="bold",
        )
        ax.text(
            100.0,
            yi - bar_h / 2.0 - 0.08,
            f"Attack {at_tot[idx]:.1f}%  |  Inv: {at_inv[idx]:.2f}%  |  P(Inv): {pat_inv[idx]:.2f}%",
            ha="right",
            va="bottom",
            fontsize=8.8,
            color="#9a3412",
            fontweight="bold",
        )

    ax.set_xlim(0.0, 100.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.65, y[-1] + 0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)
    ax.set_xlabel("Tỉ lệ trên tổng số hành động đã thực hiện (100%)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"[{setting}, seed={seed}] Phân bố Move vs Attack, Hành động Không hợp lệ & Invalid Prob Mass",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    legend_handles = [
        Patch(facecolor=c_mv_valid, label="Move (Valid)"),
        Patch(facecolor=c_mv_inv, hatch="////", edgecolor="#eff6ff", label="Move Invalid (Chosen — từ mép trái)"),
        Patch(facecolor=c_mv_prob, alpha=0.82, edgecolor="#60a5fa", label="Move Invalid Prob Mass (tô nhạt đè)"),
        Patch(facecolor=c_at_valid, label="Attack (Valid)"),
        Patch(facecolor=c_at_inv, hatch="////", edgecolor="#fff7ed", label="Attack Invalid (Chosen — từ mép phải)"),
        Patch(facecolor=c_at_prob, alpha=0.82, edgecolor="#fb923c", label="Attack Invalid Prob Mass (tô nhạt đè)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _model_folder_name(model_path: Path) -> str:
    """Tạo tên thư mục dạng `<tên_model>_<version>` từ đường dẫn file `.pt`."""
    stem = model_path.stem
    parent = model_path.parent.name
    if parent and re.match(r"^v\d+", parent, flags=re.IGNORECASE) and not stem.endswith(f"_{parent}"):
        return f"{stem}_{parent}"
    return stem


def _load_policy_compatible(model_path: Path) -> Policy:
    """Nạp TorchScript `.pt`; tự hạ về CPU nếu file cũ bị `torch.jit.trace` hardcode `device("cpu")`."""
    policy = load_policy(str(model_path))
    probe_obs = np.zeros((1, 13, 13, 7), dtype=np.float32)
    try:
        policy.act(probe_obs)
        return policy
    except RuntimeError as error:
        message = str(error)
        if "same device" in message or ("cpu" in message and "cuda" in message):
            print(
                f"[WARN] '{model_path}' bị hardcode device('cpu') khi trace TorchScript; "
                "tự động chuyển sang chạy trên CPU để tương thích."
            )
            cpu_device = torch.device("cpu")
            cpu_policy = TorchPolicy(torch.jit.load(str(model_path), map_location=cpu_device), device=cpu_device)
            cpu_policy.act(probe_obs)
            return cpu_policy
        raise


def _resolve_opponents(spec: str, seed: int) -> list[tuple[str, Path, Policy]]:
    """Phân giải đối số `--v1` / `--v2` thành danh sách `(display_name, relative_folder, Policy)`."""
    pool = PFSPPool(seed=seed, heuristic_miss_rate=0.0)
    pool.set_heuristic_miss_rate(0.0)
    key = spec.strip()
    if key.lower() == HEURISTIC_KEYWORD:
        return [(name, Path(HEURISTIC_KEYWORD) / name, pol) for name, pol in pool.heuristics.items()]
    if key in pool.heuristics:
        return [(key, Path(HEURISTIC_KEYWORD) / key, pool.heuristics[key])]

    model_path = Path(key)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình '{spec}' và cũng không phải '{HEURISTIC_KEYWORD}' hay tên chiến thuật {list(pool.heuristics)}."
        )
    tag = _model_folder_name(model_path)
    return [(tag, Path(tag), _load_policy_compatible(model_path))]


def _build_reward_shapers() -> tuple[RewardShaper, dict[str, RewardShaper]]:
    """Khởi tạo shaper nền (chỉ env reward trần) và 4 shaper cho từng thành phần O / C / L / W."""
    base = RewardShaper(
        RewardShaperConfig(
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
                healing_reward=0.0,
                crowding_penalty=0.0,
            )
        ),
        "healing": RewardShaper(
            RewardShaperConfig(
                contact_potential_reward=0.0,
                crowding_penalty=0.0,
            )
        ),
        "crowding": RewardShaper(
            RewardShaperConfig(
                contact_potential_reward=0.0,
                healing_reward=0.0,
            )
        ),
    }
    return base, components


def _save_rewards_csv(csv_path: Path, series: dict[str, np.ndarray]) -> None:
    """Lưu 5 chuỗi phần thưởng (env + O/C/L/W) theo từng bước thời gian ra file CSV."""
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
    """Vẽ lưới biểu đồ 2x3 thể hiện reward trần từ env và 4 thành phần O/C/L/W theo thời gian."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(series[REWARD_TYPES[0]]))
    titles = {
        "env": "Env Raw Reward",
        "outcome": "O — Outcome Reward",
        "contact": "C — Contact Potential (PBRS)",
        "healing": "L — Healing HP Gain",
        "crowding": "W — Crowding Penalty",
    }
    colors = {
        "env": "#9467bd",
        "outcome": "#1f77b4",
        "contact": "#ff7f0e",
        "healing": "#2ca02c",
        "crowding": "#d62728",
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    fig.suptitle(
        f"{team_label} ({model_name}) — Representative: {agent_name} (alive {alive_steps}/{len(steps)} steps)",
        fontsize=12,
        fontweight="bold",
    )
    flat_axes = list(axes.flat)
    for ax, key in zip(flat_axes, REWARD_TYPES):
        vals = series[key]
        ax.plot(steps, vals, color=colors[key], linewidth=1.2)
        ax.set_title(f"{titles[key]} (sum={float(vals.sum()):.2f}, mean={float(vals.mean()):.4f})")
        ax.set_ylabel("Reward")
        ax.grid(True, alpha=0.3)

    flat_axes[5].set_visible(False)
    for ax in axes[1, :2]:
        ax.set_xlabel("Step")
    axes[0, 2].set_xlabel("Step")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_match_and_export(
    red_policy: Policy,
    blue_policy: Policy,
    setting: str,
    seed: int,
    out_dir: Path,
    red_name: str,
    blue_name: str,
    max_cycles: int = 500,
    cell: int = 6,
    duration_ms: int = 60,
) -> tuple[dict, dict[str, Path]]:
    """Chạy 1 trận đấu, lưu 5 file (GIF, 2 CSV, 2 biểu đồ) vào thư mục `out_dir`."""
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
    red_action_stats = _init_action_stats()
    blue_action_stats = _init_action_stats()

    while env.agents:
        live = set(env.agents)
        xr, mr = stack_obs(obs, red_agents, live)
        xb, mb = stack_obs(obs, blue_agents, live)
        alive_steps_red += (mr > 0.5).astype(np.int32)
        alive_steps_blue += (mb > 0.5).astype(np.int32)

        ar = red_policy.act(xr)
        ab = blue_policy.act(xb)
        _accumulate_action_stats(red_action_stats, red_policy, xr, mr, ar)
        _accumulate_action_stats(blue_action_stats, blue_policy, xb, mb, ab)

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
        red_history["env"].append(base_r.detach().cpu().numpy())
        blue_history["env"].append(base_b.detach().cpu().numpy())
        for key, shaper in shapers.items():
            red_history[key].append((shaper.compute(pre_red, post_red) - base_r).detach().cpu().numpy())
            blue_history[key].append((shaper.compute(pre_blue, post_blue) - base_b).detach().cpu().numpy())

        frames.append(Image.fromarray(bz.render_state(state_r, cell=cell)))
        obs = next_obs

    stats = env.get_stats()
    env.close()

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
    action_validity_path = out_dir / f"{prefix}_action_validity.png"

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
    _save_action_validity_plot(
        action_validity_path,
        [
            (f"Red Team ({red_name})", _finalize_action_stats(red_action_stats)),
            (f"Blue Team ({blue_name})", _finalize_action_stats(blue_action_stats)),
        ],
        setting=setting,
        seed=seed,
    )

    outputs = {
        "gif": gif_path,
        "red_csv": red_csv_path,
        "blue_csv": blue_csv_path,
        "red_plot": red_plot_path,
        "blue_plot": blue_plot_path,
        "action_validity_plot": action_validity_path,
    }
    return stats, outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy trận đấu nhanh, xuất GIF, CSV 5 loại reward và biểu đồ cho mỗi phe."
    )
    parser.add_argument("--setting", choices=["easy", "hard"], default="easy", help="Bản đồ (mặc định: easy).")
    parser.add_argument("--seed", type=int, default=123, help="Seed trận đấu (mặc định: 123).")
    parser.add_argument("--max-cycles", type=int, default=500, help="Số bước tối đa của trận (mặc định: 500).")
    parser.add_argument(
        "--v1",
        type=str,
        default=HEURISTIC_KEYWORD,
        help="Đội đỏ: đường dẫn .pt, tên chiến thuật, hoặc 'heuristic' để đấu toàn bộ tập heuristic (mặc định: heuristic).",
    )
    parser.add_argument(
        "--v2",
        type=str,
        default=HEURISTIC_KEYWORD,
        help="Đội xanh: đường dẫn .pt, tên chiến thuật, hoặc 'heuristic' để đấu toàn bộ tập heuristic (mặc định: heuristic).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/quick_test"), help="Thư mục gốc lưu kết quả.")
    args = parser.parse_args()

    v1_list = _resolve_opponents(args.v1, seed=args.seed)
    v2_list = _resolve_opponents(args.v2, seed=args.seed + 1000)
    match_folder = f"{args.setting}_seed{args.seed}"

    for name1, rel1, pol1 in v1_list:
        for name2, rel2, pol2 in v2_list:
            match_dir = args.out_dir / rel1 / rel2 / match_folder
            stats, outputs = run_match_and_export(
                red_policy=pol1,
                blue_policy=pol2,
                setting=args.setting,
                seed=args.seed,
                out_dir=match_dir,
                red_name=name1,
                blue_name=name2,
                max_cycles=args.max_cycles,
            )
            kd = stats["red_kills"] / max(1, stats["red_deaths"])
            print(
                f"[{name1} vs {name2}] winner={stats['winner']} | "
                f"K/D={stats['red_kills']}/{stats['red_deaths']} ({kd:.2f}) | "
                f"frames={stats['frames']} | dir={match_dir}"
            )
            if len(v1_list) == 1 and len(v2_list) == 1:
                for key, path in outputs.items():
                    print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
