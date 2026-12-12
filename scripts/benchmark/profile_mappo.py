#!/usr/bin/env python3
"""Phân tích hiệu năng (hierarchical + inclusive/exclusive + cProfile) cho `src/algorithms/mappo/train_loop.py`.

Đặc điểm thiết kế:
- Không chỉnh sửa `train_loop.py` hay mã nguồn trong `src/`; toàn bộ đo đạc thực hiện qua monkey-patch an toàn
  có hoàn tác trong `try...finally`.
- Chống gãy khi `train_loop.py` thay đổi: tự động kiểm tra chữ ký `train_one_setting`, bỏ qua nhẹ nhàng các hook
  không tồn tại, theo dõi cây gọi thực tế lúc chạy (nếu hàm bị dời chỗ/đổi thứ tự vẫn đo đúng), và kết hợp
  tùy chọn `cProfile` để phát hiện điểm nóng mới chưa được gắn hook.

Ví dụ chạy:
    .venv/bin/python scripts/benchmark/profile_mappo.py --setting hard --seconds 20 --cprofile
    .venv/bin/python scripts/benchmark/profile_mappo.py --setting easy --seconds 30 --no-cuda-sync --json outputs/profile_easy.json
"""

from __future__ import annotations

import argparse
import cProfile
import functools
import inspect
import json
import pstats
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class ActiveFrame:
    """Khung ngăn xếp cho một lời gọi hàm đang đo."""

    tree_path: str
    label: str
    start_time: float
    children_seconds: float = 0.0


@dataclass
class MetricStats:
    """Thống kê tích lũy thời gian inclusive / exclusive cho một nút hoặc nhãn."""

    calls: int = 0
    inclusive_seconds: float = 0.0
    exclusive_seconds: float = 0.0


class HierarchicalProfiler:
    """Bộ đo phân cấp dùng stack thực thi, đảm bảo tổng thời gian exclusive = 100% root."""

    def __init__(self, cuda_sync: bool = True):
        self.cuda_sync = bool(cuda_sync and torch.cuda.is_available())
        self.stack: list[ActiveFrame] = []
        self.tree_stats: dict[str, MetricStats] = {}
        self.label_stats: dict[str, MetricStats] = {}
        self.installed_hooks: list[tuple[Any, str, Any]] = []
        self.active_hook_labels: list[str] = []
        self.skipped_hook_labels: list[str] = []

    def _now(self) -> float:
        if self.cuda_sync:
            torch.cuda.synchronize()
        return time.perf_counter()

    def is_inside(self, label: str) -> bool:
        return any(frame.label == label for frame in self.stack)

    def enter(self, label: str) -> ActiveFrame:
        now = self._now()
        parent_path = self.stack[-1].tree_path if self.stack else ""
        tree_path = f"{parent_path} > {label}" if parent_path else label
        frame = ActiveFrame(tree_path=tree_path, label=label, start_time=now)
        self.stack.append(frame)
        return frame

    def exit(self, frame: ActiveFrame) -> None:
        now = self._now()
        elapsed = max(0.0, now - frame.start_time)
        exclusive = max(0.0, elapsed - frame.children_seconds)

        if self.stack and self.stack[-1] is frame:
            self.stack.pop()
        if self.stack:
            self.stack[-1].children_seconds += elapsed

        tree_entry = self.tree_stats.setdefault(frame.tree_path, MetricStats())
        tree_entry.calls += 1
        tree_entry.inclusive_seconds += elapsed
        tree_entry.exclusive_seconds += exclusive

        label_entry = self.label_stats.setdefault(frame.label, MetricStats())
        label_entry.calls += 1
        # Chỉ cộng inclusive ở lần xuất hiện ngoài cùng trên stack để tránh cộng đúp khi đệ quy
        if not any(active.label == frame.label for active in self.stack):
            label_entry.inclusive_seconds += elapsed
        label_entry.exclusive_seconds += exclusive

    def wrap(
        self,
        target: Any,
        attr_name: str,
        label: str,
        only_inside: str | None = None,
    ) -> bool:
        """Gắn hook an toàn lên `target.attr_name`; trả `False` nếu không tồn tại."""
        if target is None or not hasattr(target, attr_name):
            self.skipped_hook_labels.append(label)
            return False

        raw_attr = inspect.getattr_static(target, attr_name) if isinstance(target, type) else getattr(target, attr_name)
        is_staticmethod = isinstance(raw_attr, staticmethod)
        is_classmethod = isinstance(raw_attr, classmethod)
        original_func = raw_attr.__func__ if (is_staticmethod or is_classmethod) else getattr(target, attr_name)
        if not callable(original_func):
            self.skipped_hook_labels.append(label)
            return False

        profiler = self

        @functools.wraps(original_func)
        def wrapped(*args, **kwargs):
            if only_inside is not None and not profiler.is_inside(only_inside):
                return original_func(*args, **kwargs)
            frame = profiler.enter(label)
            try:
                return original_func(*args, **kwargs)
            finally:
                profiler.exit(frame)

        replacement: Any = wrapped
        if is_staticmethod:
            replacement = staticmethod(wrapped)
        elif is_classmethod:
            replacement = classmethod(wrapped)

        # Lưu lại attribute gốc (ưu tiên __dict__ cho class để hoàn tác chuẩn staticmethod/classmethod)
        if isinstance(target, type) and attr_name in target.__dict__:
            self.installed_hooks.append((target, attr_name, target.__dict__[attr_name]))
        else:
            self.installed_hooks.append((target, attr_name, getattr(target, attr_name)))

        setattr(target, attr_name, replacement)
        self.active_hook_labels.append(label)

        # Nếu là hàm module-level (không phải method của class), cập nhật luôn các module `src.*` đã `from ... import func`
        if inspect.ismodule(target):
            for module_name, module_obj in list(sys.modules.items()):
                if not module_name.startswith("src.") or module_obj is None or module_obj is target:
                    continue
                try:
                    if getattr(module_obj, attr_name, None) is original_func:
                        self.installed_hooks.append((module_obj, attr_name, original_func))
                        setattr(module_obj, attr_name, replacement)
                except Exception:
                    pass
        return True

    def wrap_module_path(
        self,
        module_obj: Any,
        dotted_attr: str,
        label: str,
        only_inside: str | None = None,
    ) -> bool:
        """Gắn hook theo đường dẫn dạng `ClassName.method_name` hoặc `func_name`."""
        parts = dotted_attr.split(".")
        target = module_obj
        for part in parts[:-1]:
            if target is None or not hasattr(target, part):
                self.skipped_hook_labels.append(label)
                return False
            target = getattr(target, part)
        return self.wrap(target, parts[-1], label, only_inside=only_inside)

    def restore_all(self) -> None:
        """Hoàn tác toàn bộ hook theo thứ tự ngược lại."""
        for target, attr_name, original in reversed(self.installed_hooks):
            try:
                setattr(target, attr_name, original)
            except Exception:
                pass
        self.installed_hooks.clear()


def _safe_import(module_path: str) -> Any | None:
    try:
        return __import__(module_path, fromlist=["*"])
    except Exception:
        return None


def install_mappo_hooks(profiler: HierarchicalProfiler) -> None:
    """Đăng ký hệ thống hook phân rã chi tiết quy trình MAPPO (an toàn khi refactor)."""
    import battle_zones as bz
    import torch.nn.utils as nn_utils

    train_loop_mod = _safe_import("src.algorithms.mappo.train_loop")
    net_mod = _safe_import("src.algorithms.mappo.net")
    trainer_mod = _safe_import("src.algorithms.mappo.trainer")
    multi_env_mod = _safe_import("src.common.multi_env")
    reward_shaper_mod = _safe_import("src.common.reward_shaper")
    rollout_buf_mod = _safe_import("src.common.buffers.rollout_buffer")
    mixed_buf_mod = _safe_import("src.common.buffers.mixed_buffer")
    replay_buf_mod = _safe_import("src.common.buffers.replay_buffer")
    pfsp_mod = _safe_import("src.common.pfsp_pool")
    custom_utils_mod = _safe_import("src.common.custom_utils")
    base_utils_mod = _safe_import("src.common.utils")

    # 1. Cấp gốc của train_loop
    profiler.wrap_module_path(train_loop_mod, "train_one_setting", "train_one_setting")
    profiler.wrap_module_path(train_loop_mod, "_run_deterministic_evaluation", "eval.deterministic_eval")

    # 2. Khởi tạo các thành phần trong vòng lặp
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.__init__", "init.multi_env")
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.reset_all", "init.reset_all")
    profiler.wrap_module_path(net_mod, "MAPPOModel.__init__", "init.model")
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer.__init__", "init.trainer")
    profiler.wrap_module_path(pfsp_mod, "PFSPPool.__init__", "init.pfsp_pool")
    profiler.wrap_module_path(rollout_buf_mod, "RolloutBuffer.__init__", "init.buffer")
    profiler.wrap_module_path(mixed_buf_mod, "MixedBuffer.__init__", "init.buffer")

    # 3. Suy luận rollout + bootstrap (Actor + Dual Critic)
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer.act_and_value", "rollout.trainer_act_and_value")
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer.bootstrap_values", "rollout.trainer_bootstrap_values")
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer.combine_values", "critic.combine_values")
    profiler.wrap_module_path(net_mod, "MAPPOModel.act_and_value", "model.act_and_value")
    profiler.wrap_module_path(net_mod, "MAPPOModel.get_values", "model.get_values")

    # 4. Mô phỏng môi trường, đối thủ, chuyển đổi obs/state và RewardShaper
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.step_batch", "sim.step_batch")
    profiler.wrap_module_path(multi_env_mod, "MultiEnv._compute_opponent_actions", "sim.opponent_actions")
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.reset_env", "sim.env_reset")
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.current_batch", "sim.pack_current_batch")
    profiler.wrap_module_path(multi_env_mod, "MultiEnv.get_kill_deaths", "sim.get_kill_deaths")

    profiler.wrap_module_path(custom_utils_mod, "act_policy_batch", "sim.opp_torch_batch")
    profiler.wrap_module_path(custom_utils_mod, "stack_obs_into", "sim.stack_obs_into")
    profiler.wrap_module_path(custom_utils_mod, "preprocess_dual_state", "sim.preprocess_dual_state")
    profiler.wrap_module_path(custom_utils_mod, "downsample_state", "sim.downsample_state")
    profiler.wrap_module_path(base_utils_mod, "RandomPolicy.act", "sim.opp_random_act")
    profiler.wrap_module_path(base_utils_mod, "TorchPolicy.act", "sim.opp_torch_act")
    profiler.wrap_module_path(base_utils_mod, "stack_obs", "eval.stack_obs")
    profiler.wrap_module_path(pfsp_mod, "ScriptedTacticalPolicy.act", "sim.opp_heuristic_act")

    # Hook trực tiếp BattleZones engine (bắt được lớp engine qua một instance thăm dò không tốn chi phí)
    try:
        probe_env = bz.parallel_env("easy", max_cycles=10)
        env_class = type(probe_env)
        probe_env.close()
        profiler.wrap(env_class, "step", "sim.bz_engine_step")
        profiler.wrap(env_class, "state", "sim.bz_engine_state")
        profiler.wrap(env_class, "reset", "sim.bz_engine_reset")
    except Exception:
        profiler.skipped_hook_labels.extend(["sim.bz_engine_step", "sim.bz_engine_state", "sim.bz_engine_reset"])

    profiler.wrap_module_path(reward_shaper_mod, "RewardShaper.compute_batch", "reward_shaping.compute_batch")
    profiler.wrap_module_path(reward_shaper_mod, "RewardShaper.compute", "reward_shaping.compute")
    profiler.wrap_module_path(reward_shaper_mod, "RewardShaper._contact_potential", "reward_shaping.contact_potential")
    profiler.wrap_module_path(reward_shaper_mod, "RewardShaper.rewards_to_array", "reward_shaping.rewards_to_array")

    # 5. Buffer, GAE và PFSP Pool
    profiler.wrap_module_path(rollout_buf_mod, "RolloutBuffer.add", "buffer.add")
    profiler.wrap_module_path(rollout_buf_mod, "RolloutBuffer.compute_gae", "gae.compute_gae")
    profiler.wrap_module_path(rollout_buf_mod, "RolloutBuffer.iter_ppo_minibatches", "ppo.iter_minibatches")
    profiler.wrap_module_path(mixed_buf_mod, "MixedBuffer.add", "buffer.add")
    profiler.wrap_module_path(mixed_buf_mod, "MixedBuffer.iter_transition_minibatches", "ppo.iter_minibatches")
    profiler.wrap_module_path(replay_buf_mod, "ReplayBuffer.add_batch", "buffer.replay_add")
    profiler.wrap_module_path(pfsp_mod, "PFSPPool.sample_episode_opponent", "pfsp.sample_opponent")
    profiler.wrap_module_path(pfsp_mod, "PFSPPool.update_outcome", "pfsp.update_outcome")
    profiler.wrap_module_path(pfsp_mod, "PFSPPool.add_snapshot", "pfsp.add_snapshot")

    # 6. Tối ưu PPO: phân rã Forward / Augment / Aux Loss / Backward / Optimizer
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer.update", "ppo.update")
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer._apply_schedule", "ppo.apply_schedule")
    profiler.wrap_module_path(trainer_mod, "MAPPOTrainer._augment_minibatch", "ppo.augment_minibatch")
    profiler.wrap_module_path(net_mod, "MAPPOModel.evaluate_actions", "ppo.forward_evaluate_actions")
    profiler.wrap_module_path(trainer_mod, "compute_balanced_validity_loss", "ppo.loss_validity")
    profiler.wrap_module_path(trainer_mod, "compute_invalid_mass_loss", "ppo.loss_invalid_mass")

    # Phân rã chi tiết mạng nơ-ron (áp dụng chung cho cả rollout forward và PPO forward)
    profiler.wrap_module_path(net_mod, "MAPPOActor.forward_components", "net.actor_forward")
    profiler.wrap_module_path(net_mod, "NearbyEncoder.forward", "net.nearby_encoder")
    profiler.wrap_module_path(net_mod, "InsightEncoder.forward", "net.insight_encoder")
    profiler.wrap_module_path(net_mod, "ValidityPredictor.forward", "net.validity_predictor")
    profiler.wrap_module_path(net_mod, "ActionEffectivenessMask.compute_effectiveness_mask", "net.action_masker")
    profiler.wrap_module_path(net_mod, "StateCritic.forward", "net.state_critic")
    profiler.wrap_module_path(net_mod, "ObservationCritic.forward", "net.obs_critic")
    profiler.wrap_module_path(trainer_mod, "RunningValueNorm.normalize", "ppo.value_norm_normalize")
    profiler.wrap_module_path(trainer_mod, "RunningValueNorm.denormalize", "critic.value_norm_denormalize")
    profiler.wrap_module_path(trainer_mod, "RunningValueNorm.update", "ppo.value_norm_update")

    # Hook backward, clip_grad_norm và optimizer.step CHỈ khi đang chạy bên trong `ppo.update`
    profiler.wrap(torch.Tensor, "backward", "ppo.backward", only_inside="ppo.update")
    profiler.wrap(nn_utils, "clip_grad_norm_", "ppo.grad_clip", only_inside="ppo.update")
    profiler.wrap(torch.optim.Adam, "step", "ppo.optimizer_step", only_inside="ppo.update")


def _summarize_categories(profiler: HierarchicalProfiler, total_seconds: float) -> list[dict[str, Any]]:
    """Tổng hợp thành các nhóm giai đoạn cấp cao không chồng lấn (cộng lại = ~100%)."""
    root = profiler.tree_stats.get("train_one_setting")
    denom = max(1e-9, total_seconds)

    def inc_sum(exact_label: str) -> float:
        entry = profiler.label_stats.get(exact_label)
        return entry.inclusive_seconds if entry else 0.0

    def tree_prefix_exc(labels: set[str]) -> float:
        return sum(
            stat.exclusive_seconds
            for path, stat in profiler.tree_stats.items()
            if path.split(" > ")[-1] in labels
        )

    # Tính theo các nhánh rời nhau của cây gọi gốc `train_one_setting`
    init_sec = (
        inc_sum("init.multi_env")
        + inc_sum("init.reset_all")
        + inc_sum("init.model")
        + inc_sum("init.trainer")
        + inc_sum("init.pfsp_pool")
        + inc_sum("init.buffer")
    )
    rollout_forward_sec = inc_sum("rollout.trainer_act_and_value") + inc_sum("rollout.trainer_bootstrap_values")
    sim_total_sec = inc_sum("sim.step_batch")
    reward_shaping_sec = inc_sum("reward_shaping.compute_batch")
    sim_without_reward_sec = max(0.0, sim_total_sec - reward_shaping_sec)
    buffer_add_sec = inc_sum("buffer.add")
    gae_sec = inc_sum("gae.compute_gae")
    pfsp_sec = inc_sum("pfsp.sample_opponent") + inc_sum("pfsp.update_outcome") + inc_sum("pfsp.add_snapshot")
    ppo_update_sec = inc_sum("ppo.update")
    eval_sec = inc_sum("eval.deterministic_eval")

    # Phân rã chi tiết bên trong `ppo.update`
    ppo_iter_mb_sec = inc_sum("ppo.iter_minibatches")
    ppo_augment_sec = inc_sum("ppo.augment_minibatch")
    ppo_forward_sec = inc_sum("ppo.forward_evaluate_actions")
    ppo_aux_sec = inc_sum("ppo.loss_validity") + inc_sum("ppo.loss_invalid_mass")
    ppo_backward_sec = inc_sum("ppo.backward")
    ppo_grad_clip_sec = inc_sum("ppo.grad_clip")
    ppo_optim_sec = inc_sum("ppo.optimizer_step")
    ppo_other_sec = max(
        0.0,
        ppo_update_sec
        - (ppo_iter_mb_sec + ppo_augment_sec + ppo_forward_sec + ppo_aux_sec + ppo_backward_sec + ppo_grad_clip_sec + ppo_optim_sec),
    )

    # Phân rã chi tiết bên trong `sim.step_batch`
    sim_opp_sec = inc_sum("sim.opponent_actions")
    sim_bz_step_sec = sum(
        stat.inclusive_seconds
        for path, stat in profiler.tree_stats.items()
        if "sim.step_batch" in path and path.endswith(" > sim.bz_engine_step")
    )
    sim_bz_state_sec = sum(
        stat.inclusive_seconds
        for path, stat in profiler.tree_stats.items()
        if "sim.step_batch" in path and path.endswith(" > sim.bz_engine_state")
    )
    sim_stack_obs_sec = sum(
        stat.inclusive_seconds
        for path, stat in profiler.tree_stats.items()
        if "sim.step_batch" in path and path.endswith(" > sim.stack_obs_into")
    )
    sim_preprocess_state_sec = sum(
        stat.inclusive_seconds
        for path, stat in profiler.tree_stats.items()
        if "sim.step_batch" in path and path.endswith(" > sim.preprocess_dual_state")
    )
    sim_reset_sec = sum(
        stat.inclusive_seconds
        for path, stat in profiler.tree_stats.items()
        if "sim.step_batch" in path and path.endswith(" > sim.env_reset")
    )
    sim_other_sec = max(
        0.0,
        sim_without_reward_sec
        - (sim_opp_sec + sim_bz_step_sec + sim_bz_state_sec + sim_stack_obs_sec + sim_preprocess_state_sec + sim_reset_sec),
    )

    accounted_top = (
        init_sec
        + rollout_forward_sec
        + sim_without_reward_sec
        + reward_shaping_sec
        + buffer_add_sec
        + gae_sec
        + pfsp_sec
        + ppo_update_sec
        + eval_sec
    )
    loop_self_sec = max(0.0, (root.inclusive_seconds if root else total_seconds) - accounted_top)

    def make_row(name: str, seconds: float, children: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "name": name,
            "seconds": round(seconds, 6),
            "percent": round(100.0 * seconds / denom, 2),
            "children": children or [],
        }

    return [
        make_row("Khởi tạo (MultiEnv, Model, Buffer, Reset)", init_sec),
        make_row(
            "Rollout Inference (act_and_value + bootstrap)",
            rollout_forward_sec,
            [
                make_row("act_and_value (thu thập)", inc_sum("rollout.trainer_act_and_value")),
                make_row("bootstrap_values (trunc/last)", inc_sum("rollout.trainer_bootstrap_values")),
            ],
        ),
        make_row(
            "Mô phỏng môi trường (Simulation - trừ reward shaping)",
            sim_without_reward_sec,
            [
                make_row("bz_engine.step() (C++ sim)", sim_bz_step_sec),
                make_row("bz_engine.state() (đọc global state)", sim_bz_state_sec),
                make_row("Opponent inference (_compute_opponent_actions)", sim_opp_sec),
                make_row("preprocess_dual_state (nén 15x15 + 9x9)", sim_preprocess_state_sec),
                make_row("stack_obs_into (đóng gói obs)", sim_stack_obs_sec),
                make_row("env_reset (reset env khi xong episode)", sim_reset_sec),
                make_row("Khác trong step_batch (torch/numpy copy, dicts)", sim_other_sec),
            ],
        ),
        make_row("Reward Shaping (compute_batch)", reward_shaping_sec),
        make_row("Ghi Buffer (RolloutBuffer.add)", buffer_add_sec),
        make_row("Tính GAE (compute_gae)", gae_sec),
        make_row(
            "PPO Update (Forward / Loss / Backward / Optim)",
            ppo_update_sec,
            [
                make_row("Forward (evaluate_actions: Actor + Dual Critic)", ppo_forward_sec),
                make_row("Backward (loss.backward)", ppo_backward_sec),
                make_row("Optimizer step (Adam.step)", ppo_optim_sec),
                make_row("Grad clip (clip_grad_norm_)", ppo_grad_clip_sec),
                make_row("Augmentation (_augment_minibatch)", ppo_augment_sec),
                make_row("Lấy minibatch (iter_ppo_minibatches)", ppo_iter_mb_sec),
                make_row("Auxiliary losses (validity + invalid_mass)", ppo_aux_sec),
                make_row("PPO clip / value loss / metrics / khác", ppo_other_sec),
            ],
        ),
        make_row("Quản lý PFSP Pool (sample / update_outcome / snapshot)", pfsp_sec),
        make_row("Đánh giá định kỳ (_run_deterministic_evaluation)", eval_sec),
        make_row("Điều phối vòng lặp & log (train_loop exclusive)", loop_self_sec),
    ]


def _print_report(
    profiler: HierarchicalProfiler,
    summary_rows: list[dict[str, Any]],
    total_seconds: float,
    setting: str,
    history: list[dict[str, Any]],
    cprofile_stats: pstats.Stats | None,
    top_k: int,
) -> None:
    print("\n" + "=" * 84)
    print(f"BÁO CÁO PHÂN TÍCH THỜI GIAN MAPPO `train_one_setting` ({setting})")
    print(
        f"Tổng thời gian wall-clock: {total_seconds:.3f}s | Số iterations: {len(history)} | "
        f"CUDA sync: {'BẬT' if profiler.cuda_sync else 'TẮT'}"
    )
    if profiler.skipped_hook_labels:
        print(f"Hook bỏ qua an toàn (không tồn tại trong bản hiện tại): {', '.join(sorted(set(profiler.skipped_hook_labels)))}")
    print("=" * 84)

    print(f"\n{'Giai đoạn / Bước chi tiết':<56} {'Thời gian (s)':>13} {'Tỉ lệ (%)':>11}")
    print("-" * 84)
    for row in summary_rows:
        print(f"{row['name']:<56} {row['seconds']:>13.4f} {row['percent']:>10.2f}%")
        for child in row["children"]:
            if child["seconds"] >= 1e-5 or child["percent"] >= 0.05:
                print(f"  ├─ {child['name']:<51} {child['seconds']:>13.4f} {child['percent']:>10.2f}%")

    # Bảng phân rã kiến trúc mạng + thao tác con (đo cộng dồn toàn bộ các pha)
    net_labels = [
        ("net.actor_forward", "Actor forward_components (tổng)"),
        ("net.nearby_encoder", "  ├─ NearbyEncoder (5x5)"),
        ("net.insight_encoder", "  ├─ InsightEncoder (13x13 + diffusion)"),
        ("net.validity_predictor", "  ├─ ValidityPredictor (3 kênh 5x5)"),
        ("net.action_masker", "  └─ ActionEffectivenessMask"),
        ("net.state_critic", "StateCritic forward (15x15 + 9x9)"),
        ("net.obs_critic", "ObservationCritic forward"),
        ("sim.opp_torch_batch", "Opponent TorchPolicy batch (act_policy_batch)"),
        ("sim.opp_heuristic_act", "Opponent ScriptedTacticalPolicy.act"),
        ("sim.opp_random_act", "Opponent RandomPolicy.act"),
    ]
    denom = max(1e-9, total_seconds)
    print("\n" + "-" * 84)
    print(f"{'Phân rã chi tiết Mạng & Đối thủ (Inclusive toàn chạy)':<56} {'Lần gọi':>7} {'(s)':>9} {'(%)':>8}")
    print("-" * 84)
    for key, display_name in net_labels:
        entry = profiler.label_stats.get(key)
        if entry and entry.calls > 0:
            pct = 100.0 * entry.inclusive_seconds / denom
            print(f"{display_name:<56} {entry.calls:>7d} {entry.inclusive_seconds:>9.4f} {pct:>7.2f}%")

    # In thêm cây gọi tự động phát hiện (top đường dẫn chiếm > 0.3%) để luôn thấy thay đổi nếu train_loop refactor
    print("\n" + "-" * 84)
    print(f"{'Cây gọi thực tế (Exclusive self-time >= 0.2%)':<56} {'Lần gọi':>7} {'Exc(s)':>9} {'Exc(%)':>8}")
    print("-" * 84)
    sorted_tree = sorted(
        profiler.tree_stats.items(),
        key=lambda item: item[1].exclusive_seconds,
        reverse=True,
    )
    for path, stat in sorted_tree:
        pct_exc = 100.0 * stat.exclusive_seconds / denom
        if pct_exc < 0.2:
            continue
        short_path = path if len(path) <= 55 else "..." + path[-52:]
        print(f"{short_path:<56} {stat.calls:>7d} {stat.exclusive_seconds:>9.4f} {pct_exc:>7.2f}%")

    if cprofile_stats is not None:
        print("\n" + "-" * 84)
        print(f"TOP {top_k} HÀM NÓNG NHẤT THEO `cProfile` (sắp xếp theo cumtime):")
        print("-" * 84)
        cprofile_stats.sort_stats("cumtime")
        cprofile_stats.print_stats(top_k)


def _invoke_train_one_setting(
    train_fn: Callable,
    setting: str,
    seed: int,
    budget_seconds: float,
    config: Any | None,
):
    """Gọi `train_one_setting` thích nghi với sự thay đổi chữ ký tham số trong tương lai."""
    sig = inspect.signature(train_fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    positional: list[Any] = []

    if "setting" in params:
        kwargs["setting"] = setting
    else:
        positional.append(setting)

    if "seed" in params:
        kwargs["seed"] = seed
    else:
        positional.append(seed)

    if "budget_seconds" in params:
        kwargs["budget_seconds"] = budget_seconds
    elif "budget" in params:
        kwargs["budget"] = budget_seconds
    else:
        positional.append(budget_seconds)

    if config is not None:
        for cfg_name in ("config", "cfg", "mappo_config"):
            if cfg_name in params:
                kwargs[cfg_name] = config
                break

    return train_fn(*positional, **kwargs)


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
    from src.algorithms.mappo.config import MAPPOConfig
    from src.algorithms.mappo.train_loop import train_one_setting

    config = MAPPOConfig()
    if args.num_envs is not None and hasattr(config, "num_envs"):
        config.num_envs = int(args.num_envs)
    if args.rollout_length is not None and hasattr(config, "rollout_length"):
        config.rollout_length = int(args.rollout_length)
    if args.eval_every is not None and hasattr(config, "eval_every_iterations"):
        config.eval_every_iterations = int(args.eval_every)

    profiler = HierarchicalProfiler(cuda_sync=not args.no_cuda_sync)
    install_mappo_hooks(profiler)

    cp = cProfile.Profile() if args.cprofile else None
    history: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    start_wall = time.perf_counter()

    try:
        if cp is not None:
            cp.enable()
        result = _invoke_train_one_setting(
            train_one_setting,
            setting=args.setting,
            seed=args.seed,
            budget_seconds=float(args.seconds),
            config=config,
        )
        if cp is not None:
            cp.disable()
        if isinstance(result, tuple):
            if len(result) >= 2 and isinstance(result[1], list):
                history = result[1]
            if len(result) >= 3 and isinstance(result[2], list):
                episodes = result[2]
    finally:
        if cp is not None:
            try:
                cp.disable()
            except Exception:
                pass
        if profiler.cuda_sync:
            torch.cuda.synchronize()
        total_seconds = max(1e-9, time.perf_counter() - start_wall)
        profiler.restore_all()

    summary_rows = _summarize_categories(profiler, total_seconds)
    cprofile_stats = pstats.Stats(cp, stream=sys.stdout) if cp is not None else None
    _print_report(profiler, summary_rows, total_seconds, args.setting, history, cprofile_stats, args.top_k)

    payload = {
        "setting": args.setting,
        "seed": args.seed,
        "budget_seconds": float(args.seconds),
        "wall_seconds": round(total_seconds, 6),
        "cuda_sync": profiler.cuda_sync,
        "iterations": len(history),
        "episodes_finished": len(episodes),
        "skipped_hooks": sorted(set(profiler.skipped_hook_labels)),
        "summary": summary_rows,
        "label_stats": {
            label: {
                "calls": stat.calls,
                "inclusive_seconds": round(stat.inclusive_seconds, 6),
                "exclusive_seconds": round(stat.exclusive_seconds, 6),
                "inclusive_percent": round(100.0 * stat.inclusive_seconds / total_seconds, 2),
                "exclusive_percent": round(100.0 * stat.exclusive_seconds / total_seconds, 2),
            }
            for label, stat in sorted(profiler.label_stats.items(), key=lambda kv: kv[1].inclusive_seconds, reverse=True)
        },
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu báo cáo JSON tại: {args.json}")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phân tích chi tiết thời gian các bước trong `src/algorithms/mappo/train_loop.py`."
    )
    parser.add_argument("--setting", choices=["easy", "hard"], default="hard", help="Chế độ bàn chơi (mặc định: hard).")
    parser.add_argument("--seed", type=int, default=42, help="Seed huấn luyện (mặc định: 42).")
    parser.add_argument("--seconds", type=float, default=20.0, help="Ngân sách thời gian đo tính bằng giây (mặc định: 20.0).")
    parser.add_argument("--num-envs", type=int, default=None, help="Ghi đè `config.num_envs` nếu cần.")
    parser.add_argument("--rollout-length", type=int, default=None, help="Ghi đè `config.rollout_length` nếu cần.")
    parser.add_argument("--eval-every", type=int, default=None, help="Ghi đè `config.eval_every_iterations` nếu cần.")
    parser.add_argument("--no-cuda-sync", action="store_true", help="Tắt `torch.cuda.synchronize()` giữa các hook.")
    parser.add_argument("--cprofile", action="store_true", help="Bật thêm `cProfile` in top hàm nóng nhất.")
    parser.add_argument("--top-k", type=int, default=20, help="Số hàm top in từ `cProfile` (mặc định: 20).")
    parser.add_argument("--json", type=Path, default=None, help="Đường dẫn lưu kết quả JSON (tùy chọn).")
    args = parser.parse_args()
    run_profile(args)


if __name__ == "__main__":
    main()
