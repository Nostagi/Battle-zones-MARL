#!/usr/bin/env python3
"""Chạy nhanh `train_one_setting` (MAPPO hoặc QMIX), xuất TorchScript và render GIF đấu với RandomPolicy.

Command:
    scripts/quick_train_and_render.py --algo qmix --setting easy --seed 123 --minutes 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import battle_zones as bz
from PIL import Image

from src.common.utils import RandomPolicy, load_policy, stack_obs, team_names


def render_match_gif(
    red_policy,
    blue_policy,
    setting: str,
    seed: int,
    gif_path: Path,
    max_cycles: int = 500,
    cell: int = 6,
    duration_ms: int = 60,
) -> dict:
    """Chạy 1 trận đấu và lưu toàn bộ khung hình thành ảnh động GIF."""
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    obs, _ = env.reset(seed=seed)
    red_names = team_names(env, "red")
    blue_names = team_names(env, "blue")
    frames = [Image.fromarray(bz.render_state(env.state(), cell=cell))]

    while env.agents:
        live = set(env.agents)
        xr, mr = stack_obs(obs, red_names, live)
        xb, mb = stack_obs(obs, blue_names, live)
        ar = red_policy.act(xr)
        ab = blue_policy.act(xb)
        actions = {n: int(a) for n, a, m in zip(red_names, ar, mr) if m}
        actions.update({n: int(a) for n, a, m in zip(blue_names, ab, mb) if m})
        obs, *_ = env.step(actions)
        frames.append(Image.fromarray(bz.render_state(env.state(), cell=cell)))

    stats = env.get_stats()
    env.close()

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Test nhanh train_one_setting và render GIF đấu với RandomPolicy.")
    parser.add_argument("--algo", choices=["mappo", "qmix"], default="mappo", help="Thuật toán (mặc định: mappo).")
    parser.add_argument("--setting", choices=["easy", "hard"], default="easy", help="Bản đồ (mặc định: easy).")
    parser.add_argument("--seed", type=int, default=123, help="Seed huấn luyện (mặc định: 123).")
    parser.add_argument("--minutes", type=float, default=5.0, help="Ngân sách phút train (mặc định: 10.0).")
    parser.add_argument("--eval-seed", type=int, default=2026_12_16, help="Seed trận render (mặc định: 20261216).")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/quick_test"), help="Thư mục lưu .pt và .gif.")
    args = parser.parse_args()

    if args.algo == "mappo":
        from src.algorithms.mappo.net import save_policy
        from src.algorithms.mappo.train_loop import train_one_setting
    else:
        from src.algorithms.qmix.net import save_policy
        from src.algorithms.qmix.train_loop import train_one_setting

    budget_seconds = args.minutes * 60.0
    model, _history, _episodes = train_one_setting(args.setting, args.seed, budget_seconds=budget_seconds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = args.out_dir / f"{args.algo}_{args.setting}.pt"
    save_policy(model, str(pt_path))
    print(f"Đã lưu mô hình TorchScript: {pt_path}")

    policy = load_policy(str(pt_path))
    gif_path = args.out_dir / f"{args.algo}_{args.setting}_vs_random.gif"
    stats = render_match_gif(
        red_policy=policy,
        blue_policy=RandomPolicy(seed=928),
        setting=args.setting,
        seed=args.eval_seed,
        gif_path=gif_path,
    )
    print(f"Đã render GIF: {gif_path}")
    print(f"Kết quả trận đấu: {stats}")


if __name__ == "__main__":
    main()
