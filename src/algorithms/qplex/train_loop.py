"""Môi trường song song 4 tiến trình, Thu thập Quỹ đạo Đối xứng Kép (`Symmetric Dual-Team Replay`),
Chia sẻ Công trạng Tổ đội `7x7`, `AlphaStarPFSPPool` và Giải đấu Vô địch Cuối kỳ cho `CC-QPLEX` (`qplex.v4` — `ADR-007`).
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time

import battle_zones as bz
import numpy as np
import torch
import torch.nn as nn

from src.algorithms.qplex.config import QPLEXConfig, QPLEX_CFG
from src.algorithms.qplex.net import QPLEXModel, QToLogits
from src.algorithms.qplex.trainer import QPLEXTrainer
from src.common.buffers.replay_buffer import NStepAccumulator, NStepGPUReplayBuffer
from src.common.utils import DEVICE, Policy, RandomPolicy, seed_everything, team_names

_ATK_OFFSETS = list(bz.env.ATTACK_OFFSETS)
_ATT_RC_NP = np.array([[6 + dy, 6 + dx] for dx, dy in _ATK_OFFSETS], dtype=np.int64)
_BLUE_STATE_PERM = [0, 3, 4, 1, 2, 5, 6]


def mirror_state_for_blue(st_red: np.ndarray) -> np.ndarray:
    """Chuyển trạng thái toàn cục `(45, 45, 7)` sang góc nhìn đối xứng của đội Xanh (khớp 100% `env.state(team='blue')`)."""
    return np.ascontiguousarray(st_red[:, ::-1, _BLUE_STATE_PERM])


class FastQPolicy(Policy):
    """Wrapper suy luận nhanh hỗ trợ AMP FP16 dành cho các snapshot đối thủ PFSP và giải đấu cuối kỳ."""

    def __init__(self, module, device=DEVICE, deterministic: bool = True, use_amp: bool = True):
        self.m = module.to(device).eval()
        self.device = device
        self.det = deterministic
        self.use_amp = bool(use_amp and device.type == "cuda")

    @torch.inference_mode()
    def act(self, obs: np.ndarray) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            logits = self.m(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logits = logits.float()
        a = logits.argmax(-1) if self.det else torch.distributions.Categorical(logits=logits).sample()
        return a.cpu().numpy()


class BoltzmannQWrapper(nn.Module):
    """Lấy mẫu mềm Boltzmann trực tiếp trên Q-values đã che mặt nạ hợp lệ `-1e8`."""

    def __init__(self, q_network: nn.Module, temp: float = 0.15):
        super().__init__()
        self.q = q_network
        self.inv_temp = 1.0 / max(1e-3, float(temp))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q_vals = self.q(obs).float()
        valid = (q_vals > -1e6).float()
        q_safe = torch.where(valid > 0.5, q_vals, torch.zeros_like(q_vals))
        q_centered = (q_safe - q_safe.max(dim=-1, keepdim=True).values) * self.inv_temp
        return q_centered * valid + (1.0 - valid) * (-1.0e8)


class AlphaStarPFSPPool:
    """Kho đối thủ PFSP Phương sai chuẩn AlphaStar (`w(p) = p*(1 - p) + 0.06`, Vinyals et al., Nature 2019):
    - Tập trung tối đa vào đối thủ ngang cơ (`p ~ 0.50`), tránh kẹt chết ở các snapshot quá mạnh (`p = 0.0`).
    - Bảo toàn mốc đầu tiên + 2 nhà vô địch lịch sử có `win_ema` thấp nhất (kèm `cpu_state_dict` để xét giải đấu cuối kỳ),
      thay thế FIFO phần còn lại để không xóa sạch đối thủ vừa tầm.
    """

    def __init__(self, seed: int = 0, max_pfsp: int = 12, live_prob: float = 0.40, rand_prob: float = 0.10):
        self.rng = random.Random(seed + 900)
        self.rand_opp = RandomPolicy(seed=seed + 101)
        self.win_vs_rand = 0.25
        self.win_vs_live = 0.50
        self.pfsp_pool: list[dict] = []
        self.max_pfsp = max_pfsp
        self.live_prob = float(live_prob)
        self.rand_prob = float(rand_prob)
        self._next_snap_id = 1
        self.total_snaps_added = 0

    def add_pfsp_pair(self, det_pol: Policy, stoch_pol: Policy, cpu_state_dict: dict) -> None:
        self.total_snaps_added += 1
        sid_det, sid_stoch = self._next_snap_id, self._next_snap_id + 1
        self._next_snap_id += 2
        self.pfsp_pool.append(
            {
                "snap_id": sid_det,
                "policy": det_pol,
                "win_ema": 0.5,
                "games": 0,
                "tag": "det",
                "state_dict": cpu_state_dict,
            }
        )
        self.pfsp_pool.append(
            {
                "snap_id": sid_stoch,
                "policy": stoch_pol,
                "win_ema": 0.5,
                "games": 0,
                "tag": "stoch",
                "state_dict": None,
            }
        )
        while len(self.pfsp_pool) > self.max_pfsp:
            det_indices = [i for i, it in enumerate(self.pfsp_pool) if it["tag"] == "det" and it["games"] >= 2]
            det_sorted = sorted(det_indices, key=lambda i: self.pfsp_pool[i]["win_ema"])
            protected = {0, 1}
            for champ_i in det_sorted[:2]:
                protected.add(champ_i)
            candidates = [i for i in range(len(self.pfsp_pool)) if i not in protected]
            pop_idx = candidates[0] if candidates else 2
            self.pfsp_pool.pop(pop_idx)

    def record_outcome(self, opp_tag, won_score: float) -> None:
        if opp_tag == "rand":
            self.win_vs_rand = 0.85 * self.win_vs_rand + 0.15 * float(won_score)
        elif opp_tag == "live_self":
            self.win_vs_live = 0.85 * self.win_vs_live + 0.15 * float(won_score)
        elif isinstance(opp_tag, tuple) and len(opp_tag) == 2 and opp_tag[0] == "pfsp":
            target_sid = opp_tag[1]
            for item in self.pfsp_pool:
                if item["snap_id"] == target_sid:
                    item["win_ema"] = 0.85 * item["win_ema"] + 0.15 * float(won_score)
                    item["games"] += 1
                    break

    def sample(self, warmup_rand_only: bool = False):
        if warmup_rand_only:
            return self.rand_opp, "rand"

        u = self.rng.random()
        if u < self.rand_prob:
            return self.rand_opp, "rand"
        if (not self.pfsp_pool) or (u < self.rand_prob + self.live_prob):
            return None, "live_self"

        weights = []
        for item in self.pfsp_pool:
            p = min(1.0, max(0.0, float(item["win_ema"])))
            w = (p * (1.0 - p) + 0.06) * (1.15 if item.get("tag") == "stoch" else 1.0)
            weights.append(w)
        chosen = self.rng.choices(self.pfsp_pool, weights=weights, k=1)[0]
        return chosen["policy"], ("pfsp", chosen["snap_id"])

    def top_champion_states(self, k: int = 3) -> list[tuple[str, dict]]:
        det_items = [
            it for it in self.pfsp_pool if it.get("tag") == "det" and it.get("state_dict") is not None and it.get("games", 0) >= 2
        ]
        det_items.sort(key=lambda it: it["win_ema"])
        return [(f"snap_{it['snap_id']}(w={it['win_ema']:.2f})", it["state_dict"]) for it in det_items[:k]]

    def summary_dict(self) -> dict:
        return {
            "pfsp_size": len(self.pfsp_pool),
            "total_snaps_added": self.total_snaps_added,
            "win_vs_rand": round(self.win_vs_rand, 3),
            "win_vs_live": round(self.win_vs_live, 3),
            "pfsp_win_ema": [round(item["win_ema"], 3) for item in self.pfsp_pool],
        }


_QPLEX_WORKER_CODE = """import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import battle_zones as bz

def qplex_env_worker(conn, setting, seed, reward_args):
    env = bz.parallel_env(setting, max_cycles=500, seed=seed, **reward_args)
    R = [a for a in env.possible_agents if a.startswith("red")]
    B = [a for a in env.possible_agents if a.startswith("blue")]
    r_idx = {a: i for i, a in enumerate(R)}
    b_idx = {a: i for i, a in enumerate(B)}
    N = len(R)

    def pack_obs(obs_dict, live_filter=None):
        xr = np.zeros((N, 13, 13, 7), dtype=np.float32)
        mr = np.zeros(N, dtype=np.float32)
        xb = np.zeros((N, 13, 13, 7), dtype=np.float32)
        mb = np.zeros(N, dtype=np.float32)
        for a, o in obs_dict.items():
            if live_filter is not None and a not in live_filter:
                continue
            i = r_idx.get(a)
            if i is not None:
                xr[i] = o; mr[i] = 1.0
            else:
                j = b_idx.get(a)
                if j is not None:
                    xb[j] = o; mb[j] = 1.0
        return xr, mr, xb, mb

    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            obs, _ = env.reset(seed=payload)
            xr, mr, xb, mb = pack_obs(obs)
            st = env.state().astype(np.float32)
            conn.send((xr, mr, xb, mb, st))
        elif cmd == "step":
            ar, ab, mr_prev, mb_prev = payload
            actions = {n: int(a) for n, a, on in zip(R, ar, mr_prev) if on}
            actions.update({n: int(a) for n, a, on in zip(B, ab, mb_prev) if on})
            nxt, rewards, terms, truncs, _ = env.step(actions)
            raw_r = np.array([rewards.get(n, 0.0) for n in R], dtype=np.float32)
            term_r = np.array([float(terms.get(n, False)) for n in R], dtype=np.float32)
            raw_b = np.array([rewards.get(n, 0.0) for n in B], dtype=np.float32)
            term_b = np.array([float(terms.get(n, False)) for n in B], dtype=np.float32)
            finished = not env.agents
            hit_limit = bool(
                finished
                and (
                    any(truncs.get(n, False) and not terms.get(n, False) for n in R)
                    or any(truncs.get(n, False) and not terms.get(n, False) for n in B)
                )
            )
            stats = env.get_stats() if finished else None
            surviving = {n for n in nxt if not terms.get(n, False)}
            xr, mr, xb, mb = pack_obs(nxt, live_filter=surviving if finished else None)
            st = env.state().astype(np.float32)
            conn.send((xr, mr, xb, mb, st, raw_r, term_r, raw_b, term_b, finished, hit_limit, stats))
        elif cmd == "close":
            env.close()
            conn.close()
            break
"""


class FastSubprocVecEnv:
    """Chạy song song E tiến trình môi trường thực sự trên 4 nhân CPU của Kaggle, trả về đủ dữ liệu cả 2 phe Đỏ & Xanh."""

    def __init__(self, n_envs: int, setting: str, seed: int, reward_args: dict):
        self.n_envs = int(n_envs)
        self.use_mp = False
        if self.n_envs > 1 and os.name == "posix":
            try:
                tmp_dir = tempfile.gettempdir()
                worker_path = os.path.join(tmp_dir, "bz_qplex_v4_worker.py")
                with open(worker_path, "w", encoding="utf-8") as fh:
                    fh.write(_QPLEX_WORKER_CODE)
                if tmp_dir not in sys.path:
                    sys.path.insert(0, tmp_dir)
                import bz_qplex_v4_worker as _wmod

                ctx = mp.get_context("spawn")
                self.conns, self.procs = [], []
                for e in range(self.n_envs):
                    p_conn, c_conn = ctx.Pipe()
                    proc = ctx.Process(
                        target=_wmod.qplex_env_worker,
                        args=(c_conn, setting, seed + e * 1000, reward_args),
                        daemon=True,
                    )
                    proc.start()
                    c_conn.close()
                    self.conns.append(p_conn)
                    self.procs.append(proc)
                self.use_mp = True
            except Exception as exc:
                print("Chuyển về chế độ môi trường tuần tự do không khởi tạo được worker:", exc)
                self.use_mp = False

        if not self.use_mp:
            self.envs = [
                bz.parallel_env(setting, max_cycles=500, seed=seed + e * 1000, **reward_args)
                for e in range(self.n_envs)
            ]
            self.R = team_names(self.envs[0], "red")
            self.B = team_names(self.envs[0], "blue")
            self.r_idx = {a: i for i, a in enumerate(self.R)}
            self.b_idx = {a: i for i, a in enumerate(self.B)}

    def _pack_serial(self, obs_dict: dict, live_filter=None):
        n = len(self.R)
        xr = np.zeros((n, 13, 13, 7), dtype=np.float32)
        mr = np.zeros(n, dtype=np.float32)
        xb = np.zeros((n, 13, 13, 7), dtype=np.float32)
        mb = np.zeros(n, dtype=np.float32)
        for a, o in obs_dict.items():
            if live_filter is not None and a not in live_filter:
                continue
            i = self.r_idx.get(a)
            if i is not None:
                xr[i] = o
                mr[i] = 1.0
            else:
                j = self.b_idx.get(a)
                if j is not None:
                    xb[j] = o
                    mb[j] = 1.0
        return xr, mr, xb, mb

    def reset_all(self, seeds: list[int]):
        if self.use_mp:
            for c, s in zip(self.conns, seeds):
                c.send(("reset", s))
            return [c.recv() for c in self.conns]
        out = []
        for env, s in zip(self.envs, seeds):
            obs, _ = env.reset(seed=s)
            out.append(self._pack_serial(obs) + (env.state().astype(np.float32),))
        return out

    def reset_one(self, idx: int, seed: int | None = None):
        if self.use_mp:
            self.conns[idx].send(("reset", seed))
            return self.conns[idx].recv()
        obs, _ = self.envs[idx].reset(seed=seed)
        return self._pack_serial(obs) + (self.envs[idx].state().astype(np.float32),)

    def step_all(self, ar_list, ab_list, mr_list, mb_list):
        if self.use_mp:
            for c, ar, ab, mr, mb in zip(self.conns, ar_list, ab_list, mr_list, mb_list):
                c.send(("step", (ar, ab, mr, mb)))
            return [c.recv() for c in self.conns]
        out = []
        for env, ar, ab, mr, mb in zip(self.envs, ar_list, ab_list, mr_list, mb_list):
            actions = {n: int(a) for n, a, on in zip(self.R, ar, mr) if on}
            actions.update({n: int(a) for n, a, on in zip(self.B, ab, mb) if on})
            nxt, rewards, terms, truncs, _ = env.step(actions)
            raw_r = np.array([rewards.get(n, 0.0) for n in self.R], dtype=np.float32)
            term_r = np.array([float(terms.get(n, False)) for n in self.R], dtype=np.float32)
            raw_b = np.array([rewards.get(n, 0.0) for n in self.B], dtype=np.float32)
            term_b = np.array([float(terms.get(n, False)) for n in self.B], dtype=np.float32)
            finished = not env.agents
            hit_limit = bool(
                finished
                and (
                    any(truncs.get(n, False) and not terms.get(n, False) for n in self.R)
                    or any(truncs.get(n, False) and not terms.get(n, False) for n in self.B)
                )
            )
            stats = env.get_stats() if finished else None
            surviving = {n for n in nxt if not terms.get(n, False)}
            out.append(
                self._pack_serial(nxt, live_filter=surviving if finished else None)
                + (env.state().astype(np.float32), raw_r, term_r, raw_b, term_b, finished, hit_limit, stats)
            )
        return out

    def close(self) -> None:
        if self.use_mp:
            for c in self.conns:
                try:
                    c.send(("close", None))
                except Exception:
                    pass
            for p in self.procs:
                p.join(timeout=2.0)
        else:
            for env in self.envs:
                env.close()


def _compute_zone_hp_potential(obs_arr: np.ndarray, app_coef: float, zone_coef: float) -> np.ndarray:
    """Thế năng Zone-HP PBRS bất biến chính sách (Ng et al., 1999) có nhận thức tránh đứng dẫm vùng Đỏ ngoài giao tranh."""
    hp = obs_arr[:, 6, 6, 2]
    on_red = obs_arr[:, 6, 6, 5]
    on_green = obs_arr[:, 6, 6, 6]
    in_melee = (obs_arr[:, _ATT_RC_NP[:, 0], _ATT_RC_NP[:, 1], 3].sum(axis=1) > 0.5).astype(np.float32)
    vis_e = np.minimum(obs_arr[..., 3].sum(axis=(1, 2)), 5.0)

    phi_app = app_coef * (0.30 + 0.70 * hp) * (vis_e + 1.5 * in_melee)
    non_melee = 1.0 - in_melee
    free_wounded = np.clip(1.0 - hp, 0.0, 1.0) * non_melee
    red_hazard = 0.25 * non_melee * on_red
    phi_surv = zone_coef * (hp + free_wounded * (on_green - 1.0 * on_red) - red_hazard)
    return (phi_app + phi_surv).astype(np.float32)


def shape_team_and_ind_rewards(
    raw_r: np.ndarray,
    prev_x: np.ndarray,
    next_x: np.ndarray,
    term_arr: np.ndarray,
    mask: np.ndarray,
    cfg: QPLEXConfig,
    app_coef: float,
) -> tuple[np.ndarray, float]:
    """Định hình phần thưởng bảo toàn tổng 100%: chia sẻ `squad_alpha = 20%` công trạng hạ gục cho đồng đội yểm trợ `7x7`."""
    surviving = 1.0 - term_arr
    phi_prev = _compute_zone_hp_potential(prev_x, app_coef, cfg.pbrs_zone_coef)
    phi_next = _compute_zone_hp_potential(next_x, app_coef, cfg.pbrs_zone_coef) * surviving
    r_pbrs = (raw_r + cfg.gamma * phi_next - phi_prev) * mask

    alive_cnt = max(1.0, float(mask.sum()))
    r_team = float(r_pbrs.sum()) / alive_cnt

    engaged = (prev_x[:, 3:10, 3:10, 3].sum(axis=(1, 2)) > 0.5).astype(np.float32) * mask
    eng_sum = float(engaged.sum())
    if eng_sum > 0.5 and cfg.squad_alpha > 0.0:
        pos_combat = np.maximum(raw_r, 0.0) * mask
        r_squad = (float(pos_combat.sum()) / eng_sum) * engaged
        r_ind_adj = (r_pbrs - pos_combat) + (1.0 - cfg.squad_alpha) * pos_combat + cfg.squad_alpha * r_squad
    else:
        r_ind_adj = r_pbrs

    r_mixed = ((1.0 - cfg.team_alpha) * r_ind_adj + cfg.team_alpha * r_team) * mask
    return r_mixed.astype(np.float32), r_team


def _select_league_champion(
    candidates: list[tuple[str, dict]],
    q_cls: type[nn.Module],
    setting: str,
    seed: int,
    use_amp: bool,
    hard_Stop_time: float,
) -> tuple[str, dict, dict]:
    """Giải đấu vòng tròn đối xứng cuối kỳ (~10-12s, 0 trọng số ngoài) giữa `[online, ema, top-3 pfsp champions]`."""
    if len(candidates) <= 1:
        return candidates[0][0], candidates[0][1], {candidates[0][0]: 0.5}

    env = bz.parallel_env(setting, max_cycles=500)
    R, B = team_names(env, "red"), team_names(env, "blue")
    r_idx = {a: i for i, a in enumerate(R)}
    b_idx = {a: i for i, a in enumerate(B)}
    n = len(R)
    xr = np.zeros((n, 13, 13, 7), dtype=np.float32)
    xb = np.zeros((n, 13, 13, 7), dtype=np.float32)
    mr = np.zeros(n, dtype=np.int8)
    mb = np.zeros(n, dtype=np.int8)
    ar = np.zeros(n, dtype=np.int64)
    ab = np.zeros(n, dtype=np.int64)

    def _play_fast(red_p: Policy, blue_p: Policy, ep_seed: int, max_steps: int = 500) -> dict:
        obs, _ = env.reset(seed=ep_seed)
        steps = 0
        while env.agents and steps < max_steps:
            xr.fill(0.0)
            xb.fill(0.0)
            mr.fill(0)
            mb.fill(0)
            for a, o in obs.items():
                i = r_idx.get(a)
                if i is not None:
                    xr[i] = o
                    mr[i] = 1
                else:
                    j = b_idx.get(a)
                    if j is not None:
                        xb[j] = o
                        mb[j] = 1
            rm, bm = mr.astype(bool), mb.astype(bool)
            if rm.any():
                ar[rm] = red_p.act(xr[rm])
            if bm.any():
                ab[bm] = blue_p.act(xb[bm])
            acts = {name: int(act) for name, act, on in zip(R, ar, mr) if on}
            acts.update({name: int(act) for name, act, on in zip(B, ab, mb) if on})
            obs, *_ = env.step(acts)
            steps += 1
        return env.get_stats()

    built: list[tuple[str, dict, FastQPolicy]] = []
    rand_gate = RandomPolicy(seed=seed + 4444)
    for g_i, (tag, sd) in enumerate(candidates):
        if time.monotonic() + 2.5 >= hard_Stop_time:
            break
        q_mod = q_cls()
        q_mod.load_state_dict(sd)
        pol = FastQPolicy(QToLogits(q_mod, greedy_logit=25.0), device=DEVICE, deterministic=True, use_amp=use_amp)
        st_r = _play_fast(pol, rand_gate, seed + 51000 + g_i, max_steps=350)
        if st_r["winner"] == "red" or g_i == 0:
            built.append((tag, sd, pol))

    if len(built) <= 1:
        env.close()
        return candidates[0][0], candidates[0][1], {candidates[0][0]: 0.5}

    pts = [0.0 for _ in built]
    gms = [0 for _ in built]
    pair_id = 0
    for i in range(len(built)):
        for j in range(i + 1, len(built)):
            if time.monotonic() + 2.2 >= hard_Stop_time:
                break
            for red_i, blue_i in ((i, j), (j, i)):
                if time.monotonic() + 1.8 >= hard_Stop_time:
                    break
                pair_id += 1
                st = _play_fast(built[red_i][2], built[blue_i][2], seed + 60000 + pair_id)
                w_sc = 1.0 if st["winner"] == "red" else (0.5 if st["winner"] == "draw" else 0.0)
                kd_sc = ((st["red_kills"] - st["red_deaths"]) / float(max(1, st["n_red"])) + 1.0) * 0.5
                sb_red = 0.8 * w_sc + 0.2 * kd_sc
                pts[red_i] += sb_red
                gms[red_i] += 1
                pts[blue_i] += 1.0 - sb_red
                gms[blue_i] += 1

    env.close()
    scores = {built[i][0]: round(pts[i] / max(1, gms[i]), 4) for i in range(len(built))}
    best_i = max(range(len(built)), key=lambda i: pts[i] / max(1, gms[i]))
    return built[best_i][0], built[best_i][1], scores


def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: QPLEXConfig = QPLEX_CFG):
    """Huấn luyện `Central-Critic QPLEX` (`qplex.v4`) kèm Dual-Team Replay & Giải đấu Vô địch Cuối kỳ."""
    seed_everything(seed)
    rng = np.random.default_rng(seed + 777)
    is_smoke = budget_seconds < 60.0
    num_envs = 2 if is_smoke else (min(cfg.num_envs, max(2, os.cpu_count() or 2)))
    n_agents = 81

    vec = FastSubprocVecEnv(num_envs, setting, seed, cfg.env_reward_args())
    pool = AlphaStarPFSPPool(
        seed=seed,
        max_pfsp=cfg.max_pfsp_snapshots,
        live_prob=cfg.live_selfplay_prob,
        rand_prob=cfg.rand_anchor_prob,
    )

    model = QPLEXModel()
    trainer = QPLEXTrainer(model, cfg, device=DEVICE)

    cap = 400 if is_smoke else cfg.buffer_capacity
    warmup = 48 if is_smoke else cfg.warmup_steps
    buf = NStepGPUReplayBuffer(capacity=cap, n_agents=n_agents)
    red_accs = [NStepAccumulator(cfg.n_step, cfg.gamma) for _ in range(num_envs)]
    blue_accs = [NStepAccumulator(cfg.n_step, cfg.gamma) for _ in range(num_envs)]

    selfplay_unlocked = False
    opponents, opp_tags = [], []
    for _ in range(num_envs):
        op, tg = pool.sample(warmup_rand_only=True)
        opponents.append(op)
        opp_tags.append(tg)

    init_pack = vec.reset_all([seed + e * 1000 for e in range(num_envs)])
    x_list = [d[0] for d in init_pack]
    m_list = [d[1] for d in init_pack]
    xb_list = [d[2] for d in init_pack]
    mb_list = [d[3] for d in init_pack]
    st_list = [d[4] for d in init_pack]
    ep_returns = [np.zeros(n_agents, dtype=np.float32) for _ in range(num_envs)]

    history, episodes = [], []
    env_steps = reset_cnt = 0
    last_loss = last_qplex_l = last_crit_l = last_ind_l = float("nan")

    start = time.monotonic()
    hard_stop = start + budget_seconds
    deadline = hard_stop - (2.0 if is_smoke else 18.0)
    ref_steps = cfg.ref_steps_easy if setting == "easy" else cfg.ref_steps_hard

    def _clone_cpu_sd(mod: nn.Module) -> dict:
        return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    def _push_current_snapshot() -> None:
        cpu_sd = _clone_cpu_sd(trainer.online.agent_q)
        q_det = QToLogits(copy.deepcopy(trainer.online.agent_q).to(DEVICE).eval(), greedy_logit=25.0).eval()
        q_soft = BoltzmannQWrapper(copy.deepcopy(trainer.online.agent_q).to(DEVICE).eval(), temp=0.15).eval()
        pool.add_pfsp_pair(
            FastQPolicy(q_det, device=DEVICE, deterministic=True, use_amp=trainer.use_amp),
            FastQPolicy(q_soft, device=DEVICE, deterministic=False, use_amp=trainer.use_amp),
            cpu_sd,
        )

    chosen_export = "online"
    league_scores: dict = {}
    try:
        while time.monotonic() < deadline:
            time_frac = min(1.0, (time.monotonic() - start) / max(1.0, budget_seconds - 18.0))
            step_frac = min(1.0, float(env_steps) / float(max(1, ref_steps)))
            frac = max(time_frac, step_frac)
            trainer.set_schedule(frac)
            app_coef = cfg.pbrs_app_start + frac * (cfg.pbrs_app_end - cfg.pbrs_app_start)

            if (not selfplay_unlocked) and (
                (len(episodes) >= 8 and pool.win_vs_rand >= cfg.warmup_rand_win_gate and frac >= cfg.warmup_min_frac)
                or (frac >= cfg.warmup_selfplay_frac)
            ):
                selfplay_unlocked = True
                _push_current_snapshot()
                print(
                    f"[QPLEX | {setting}] Mở khóa Dual-Team Self-Play + AlphaStar PFSP tại step={env_steps} "
                    f"(win_vs_rand={pool.win_vs_rand:.2f}, eps={trainer.cur_eps:.2f})"
                )

            ar_list = trainer.select_actions(x_list)
            live_indices = [e for e in range(num_envs) if opp_tags[e] == "live_self"]
            ab_list: list[np.ndarray] = [None] * num_envs  # type: ignore[list-item]
            if live_indices:
                blue_eps = max(0.02, trainer.cur_eps * 0.75)
                live_acts = trainer.select_actions([xb_list[e] for e in live_indices], eps_override=blue_eps)
                for idx_pos, env_i in enumerate(live_indices):
                    ab_list[env_i] = live_acts[idx_pos]
            for e in range(num_envs):
                if opp_tags[e] != "live_self":
                    ab_list[e] = opponents[e].act(xb_list[e])

            step_outs = vec.step_all(ar_list, ab_list, m_list, mb_list)
            env_steps += num_envs

            for e in range(num_envs):
                nx, nm, nxb, nmb, nst, raw_r, term_r, raw_b, term_b, finished, hit_limit, stats = step_outs[e]
                ep_returns[e] += raw_r * m_list[e]

                r_ind, r_team = shape_team_and_ind_rewards(
                    raw_r,
                    x_list[e],
                    nx,
                    term_r,
                    m_list[e],
                    cfg,
                    app_coef,
                )
                true_ep_terminal = bool(finished and not hit_limit)

                red_accs[e].push_and_flush(
                    {
                        "x": x_list[e],
                        "st": st_list[e],
                        "act": ar_list[e],
                        "r_ind": r_ind,
                        "r_tot": r_team,
                        "nx": nx,
                        "nst": nst,
                        "m": m_list[e],
                        "nm": nm,
                        "term": term_r,
                        "ep_over": finished,
                        "true_terminal": true_ep_terminal,
                    },
                    buf,
                    episode_finished=finished,
                )

                # Thu thập Quỹ đạo Đối xứng Kép: đẩy thêm trải nghiệm đội Xanh ở trận tự đấu để khóa cân bằng 50/50 thắng-thua
                if opp_tags[e] == "live_self":
                    rb_ind, rb_team = shape_team_and_ind_rewards(
                        raw_b,
                        xb_list[e],
                        nxb,
                        term_b,
                        mb_list[e],
                        cfg,
                        app_coef,
                    )
                    blue_accs[e].push_and_flush(
                        {
                            "x": xb_list[e],
                            "st": mirror_state_for_blue(st_list[e]),
                            "act": ab_list[e],
                            "r_ind": rb_ind,
                            "r_tot": rb_team,
                            "nx": nxb,
                            "nst": mirror_state_for_blue(nst),
                            "m": mb_list[e],
                            "nm": nmb,
                            "term": term_b,
                            "ep_over": finished,
                            "true_terminal": true_ep_terminal,
                        },
                        buf,
                        episode_finished=finished,
                    )

                if finished:
                    assert stats is not None
                    stats["return"] = float(ep_returns[e].mean())
                    episodes.append(stats)
                    won = 1.0 if stats["winner"] == "red" else (0.5 if stats["winner"] == "draw" else 0.0)
                    pool.record_outcome(opp_tags[e], won)

                    if selfplay_unlocked and (len(episodes) % cfg.snap_every_episodes == 0):
                        _push_current_snapshot()

                    ep_returns[e].fill(0.0)
                    blue_accs[e].clear()
                    reset_cnt += 1
                    nx, nm, nxb, nmb, nst = vec.reset_one(e, seed=seed + 10000 + reset_cnt)
                    opponents[e], opp_tags[e] = pool.sample(warmup_rand_only=not selfplay_unlocked)

                x_list[e], m_list[e], xb_list[e], mb_list[e], st_list[e] = nx, nm, nxb, nmb, nst

            if buf.size >= warmup and (env_steps % cfg.train_every == 0):
                n_upd = 1 if is_smoke else cfg.updates_per_train
                for _ in range(n_upd):
                    if time.monotonic() >= deadline:
                        break
                    m_loss = trainer.update_step(buf, rng)
                    last_loss = m_loss["loss"]
                    last_qplex_l = m_loss["qplex_loss"]
                    last_crit_l = m_loss["critic_loss"]
                    last_ind_l = m_loss["ind_loss"]

            log_interval = 40 if is_smoke else cfg.print_every_steps
            if env_steps % log_interval == 0:
                recent = episodes[-10:]
                h = dict(
                    iter=trainer.updates,
                    env_steps=env_steps,
                    minutes=round((time.monotonic() - start) / 60.0, 3),
                    episodes=len(episodes),
                    epsilon=round(trainer.cur_eps, 3),
                    snapshots=len(pool.pfsp_pool),
                    ema_steps=trainer.ema_updates,
                    updates=trainer.updates,
                    loss=round(last_loss, 4) if not np.isnan(last_loss) else float("nan"),
                    qplex_loss=round(last_qplex_l, 4) if not np.isnan(last_qplex_l) else float("nan"),
                    critic_loss=round(last_crit_l, 4) if not np.isnan(last_crit_l) else float("nan"),
                    ind_loss=round(last_ind_l, 4) if not np.isnan(last_ind_l) else float("nan"),
                    win=float(np.mean([ep["winner"] == "red" for ep in recent])) if recent else float("nan"),
                    death_pct=float(np.mean([100.0 * ep["red_deaths"] / ep["n_red"] for ep in recent])) if recent else float("nan"),
                )
                history.append(h)
                print(
                    f"[QPLEX | {setting}] {h['minutes']:5.1f}m | steps={env_steps:6d} | buf={buf.size:4d} | upd={trainer.updates:5d} | "
                    f"eps={h['epsilon']:.2f} | games={len(episodes):3d} | snaps={h['snapshots']} | "
                    f"win10={h['win']:.2f} | death10={h['death_pct']:5.1f}% | loss={h['loss']:.4f}"
                )

        if (not is_smoke) and (time.monotonic() + 4.0 < hard_stop):
            cands: list[tuple[str, dict]] = [("online", _clone_cpu_sd(trainer.online.agent_q))]
            if trainer.ema_updates >= 50:
                cands.append(("ema", _clone_cpu_sd(trainer.ema_q)))
            cands.extend(pool.top_champion_states(k=3))
            chosen_export, best_sd, league_scores = _select_league_champion(
                cands,
                type(trainer.online.agent_q),
                setting,
                seed,
                trainer.use_amp,
                hard_stop,
            )
            trainer.online.agent_q.load_state_dict(best_sd)
            trainer.online.agent_q.to(DEVICE)
    finally:
        vec.close()
        del buf

    elapsed_sec = time.monotonic() - start
    summary = pool.summary_dict()
    summary["exported_weights"] = chosen_export
    summary["champion_league_sb"] = league_scores
    trainer.online.pfsp_summary = summary
    print(
        f"Hoàn tất QPLEX [{setting}]: {elapsed_sec:.1f}s | {env_steps} env_steps "
        f"({env_steps / max(1e-3, elapsed_sec):.1f} steps/s) | export={chosen_export} | league={league_scores}"
    )
    return trainer.online, history, episodes
