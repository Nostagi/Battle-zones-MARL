"""`RunningRewardScaler`, auxiliary losses và `MASACTrainer` (Discrete SAC + Twin Q-Critics + Auto-Alpha + Fast-then-Slow)."""

from __future__ import annotations

import math
import time

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.masac.config import MASACConfig
from src.algorithms.masac.net import ACTION_MASK_VALUE, MASACModel, move_hwc_to_chw
from src.common.buffers.replay_buffer import DualStateReplayBuffer
from src.common.utils import DEVICE


def _build_horizontal_flip_action_map(device: torch.device) -> torch.Tensor:
    """Bảng ánh xạ chỉ số action khi lật ngang đối xứng (`x -> W - 1 - x`, `dx -> -dx`)."""
    move_offsets = list(bz.env.MOVE_OFFSETS)
    attack_offsets = list(bz.env.ATTACK_OFFSETS)
    all_offsets = move_offsets + attack_offsets
    mapping = [
        (move_offsets if index < len(move_offsets) else attack_offsets).index((-dx, dy))
        + (0 if index < len(move_offsets) else len(move_offsets))
        for index, (dx, dy) in enumerate(all_offsets)
    ]
    return torch.tensor(mapping, dtype=torch.long, device=device)


def _build_vertical_flip_action_map(device: torch.device) -> torch.Tensor:
    """Bảng ánh xạ chỉ số action khi lật dọc đối xứng (`y -> H - 1 - y`, `dy -> -dy`)."""
    move_offsets = list(bz.env.MOVE_OFFSETS)
    attack_offsets = list(bz.env.ATTACK_OFFSETS)
    all_offsets = move_offsets + attack_offsets
    mapping = [
        (move_offsets if index < len(move_offsets) else attack_offsets).index((dx, -dy))
        + (0 if index < len(move_offsets) else len(move_offsets))
        for index, (dx, dy) in enumerate(all_offsets)
    ]
    return torch.tensor(mapping, dtype=torch.long, device=device)


class RunningMeanStd:
    """Theo dõi mean và variance trực tuyến (Welford parallel update) trên GPU/CPU."""

    def __init__(self, epsilon: float = 1e-4, device: torch.device = DEVICE):
        self.device = torch.device(device)
        self.mean = torch.zeros((), dtype=torch.float32, device=self.device)
        self.variance = torch.ones((), dtype=torch.float32, device=self.device)
        self.count = float(epsilon)

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        if batch.numel() == 0:
            return
        flat = batch.detach().float().reshape(-1)
        batch_count = float(flat.numel())
        batch_mean = flat.mean()
        batch_variance = flat.var(unbiased=False)
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.variance * self.count
        m_b = batch_variance * batch_count
        m_two = m_a + m_b + delta.square() * (self.count * batch_count / total_count)
        self.mean = new_mean
        self.variance = (m_two / total_count).clamp(min=1e-6)
        self.count = total_count


class RunningRewardScaler:
    """Chuẩn hóa Reward ngay khi thu thập bằng RunningMeanStd trên discounted return + scale 0.4."""

    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        gamma: float = 0.99,
        reward_scale: float = 0.4,
        clip_value: float = 5.0,
        device: torch.device = DEVICE,
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.reward_scale = float(reward_scale)
        self.clip_value = float(clip_value)
        self.running_mean_std = RunningMeanStd(device=self.device)
        self.discounted_returns = torch.zeros((num_envs, num_agents), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def scale(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        alive_masks: torch.Tensor,
    ) -> torch.Tensor:
        scaled_raw = torch.as_tensor(rewards, device=self.device, dtype=torch.float32) * self.reward_scale
        dones_tensor = torch.as_tensor(dones, device=self.device, dtype=torch.float32)
        alive_tensor = torch.as_tensor(alive_masks, device=self.device, dtype=torch.float32)

        self.discounted_returns = self.gamma * self.discounted_returns * (1.0 - dones_tensor) + scaled_raw
        active = alive_tensor > 0.5
        if bool(active.any()):
            self.running_mean_std.update(self.discounted_returns[active])
        self.discounted_returns = self.discounted_returns * (1.0 - dones_tensor)

        denominator = self.running_mean_std.variance.sqrt() + 1e-8
        return (scaled_raw / denominator).clamp(-self.clip_value, self.clip_value)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _group_gradient_norm(parameters: list[nn.Parameter]) -> float:
    gradients = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.0
    total_squared = sum(float(gradient.square().sum().item()) for gradient in gradients)
    return float(total_squared ** 0.5)


def _parameters_gradients_finite(parameters: list[nn.Parameter]) -> bool:
    """Kiểm tra mọi gradient khác None đều hữu hạn (tránh inf*0=NaN khi clip)."""
    for parameter in parameters:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return False
    return True


def _cosine_warm_restart_factor(
    progress: float,
    initial_fraction: float,
    multiplier: float,
    num_cycles: int = 3,
) -> float:
    """Hệ số Cosine Annealing có Warm Restarts (giới hạn `num_cycles` chu kỳ theo progress)."""
    elapsed = min(1.0, max(0.0, float(progress)))
    period = max(1e-6, float(initial_fraction))
    step_multiplier = max(1.0, float(multiplier))
    cycles = max(1, int(num_cycles))

    for _cycle_index in range(cycles):
        if elapsed < period - 1e-12:
            cycle_progress = min(1.0, max(0.0, elapsed / max(1e-8, period)))
            return 0.5 * (1.0 + math.cos(math.pi * cycle_progress))
        elapsed -= period
        period *= step_multiplier

    return 0.0


def _compute_update_to_weight_ratio(
    initial_snapshots: list[torch.Tensor],
    current_parameters: list[nn.Parameter],
) -> float:
    """Tính tỉ lệ `||delta_theta||_2 / ||theta_before||_2` của một nhóm tham số sau iteration."""
    if not initial_snapshots:
        return 0.0
    delta_squared = 0.0
    weight_squared = 0.0
    for snapshot, parameter in zip(initial_snapshots, current_parameters):
        current = parameter.detach()
        delta_squared += float((current - snapshot).square().sum().item())
        weight_squared += float(snapshot.square().sum().item())
    return float((delta_squared ** 0.5) / ((weight_squared ** 0.5) + 1e-8))


def compute_balanced_validity_loss(
    validity_logits: torch.Tensor,
    action_masks: torch.Tensor,
    alive_masks: torch.Tensor,
) -> torch.Tensor:
    """Multi-label balanced BCE per-sample trên toàn bộ 21 candidate actions."""
    targets = action_masks.to(dtype=torch.float32)
    elementwise_bce = F.binary_cross_entropy_with_logits(validity_logits, targets, reduction="none")
    positive_mask = targets > 0.5
    negative_mask = ~positive_mask

    positive_sum = positive_mask.sum(dim=-1).to(dtype=torch.float32)
    negative_sum = negative_mask.sum(dim=-1).to(dtype=torch.float32)
    has_positive = (positive_sum > 0.0).to(dtype=torch.float32)
    has_negative = (negative_sum > 0.0).to(dtype=torch.float32)

    positive_loss = (elementwise_bce * positive_mask.to(dtype=torch.float32)).sum(dim=-1) / positive_sum.clamp(min=1.0)
    negative_loss = (elementwise_bce * negative_mask.to(dtype=torch.float32)).sum(dim=-1) / negative_sum.clamp(min=1.0)
    class_count = (has_positive + has_negative).clamp(min=1.0)
    per_sample_loss = (positive_loss * has_positive + negative_loss * has_negative) / class_count
    return _masked_mean(per_sample_loss, alive_masks)


def compute_invalid_mass_loss(
    raw_logits: torch.Tensor,
    action_masks: torch.Tensor,
    alive_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`-log(P_valid + epsilon)` ổn định bằng log-sum-exp trên `raw_logits`."""
    valid_bool = action_masks.to(dtype=torch.bool)
    total_logsumexp = torch.logsumexp(raw_logits, dim=-1)
    masked_raw = raw_logits.masked_fill(~valid_bool, ACTION_MASK_VALUE)
    valid_logsumexp = torch.logsumexp(masked_raw, dim=-1)
    per_sample_loss = (total_logsumexp - valid_logsumexp).clamp(min=0.0)

    with torch.no_grad():
        raw_probabilities = torch.softmax(raw_logits, dim=-1)
        invalid_mass = (raw_probabilities * (~valid_bool).to(dtype=torch.float32)).sum(dim=-1)
        mean_invalid_mass = _masked_mean(invalid_mass, alive_masks)

    return _masked_mean(per_sample_loss, alive_masks), mean_invalid_mass


class MASACTrainer:
    """Quản lý hành động thu thập và tối ưu Off-Policy Discrete MASAC (Twin Q-Critics + Auto-Alpha + Fast-then-Slow)."""

    def __init__(self, model: MASACModel, config: MASACConfig, device: torch.device = DEVICE):
        self.config = config
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            self.model.optimize_for_training()

        self.current_learning_rate = float(config.actor_learning_rate_start)
        self.current_critic_learning_rate = float(config.critic_learning_rate_start)
        self.current_target_entropy_ratio = float(config.target_entropy_ratio_start)
        self._fast_slow_step = 0

        self._horizontal_flip_action_map = _build_horizontal_flip_action_map(self.device)
        self._vertical_flip_action_map = _build_vertical_flip_action_map(self.device)

        parameter_groups_map = self.model.parameter_groups()
        self._actor_parameters = list(parameter_groups_map["actor"])
        self._critic_parameters = list(parameter_groups_map["critic_1"]) + list(parameter_groups_map["critic_2"])
        all_trainable = [p for p in self.model.parameters() if p.requires_grad]
        grouped = self._actor_parameters + self._critic_parameters
        if len(grouped) != len(all_trainable) or len({p.data_ptr() for p in grouped}) != len(all_trainable):
            raise AssertionError("Phát hiện tham số trùng lặp hoặc bỏ sót khi chia nhóm optimizer.")

        self.actor_optimizer = torch.optim.Adam(
            [{"params": self._actor_parameters, "lr": self.current_learning_rate, "group_name": "actor"}],
            eps=1e-5,
        )
        self.critic_optimizer = torch.optim.Adam(
            [
                {"params": parameter_groups_map["critic_1"], "lr": self.current_critic_learning_rate, "group_name": "critic_1"},
                {"params": parameter_groups_map["critic_2"], "lr": self.current_critic_learning_rate, "group_name": "critic_2"},
            ],
            eps=1e-5,
        )

        self._log_alpha_min = math.log(float(config.alpha_min))
        self._log_alpha_max = math.log(float(config.alpha_max))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(float(config.init_alpha)), dtype=torch.float32, device=self.device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=float(config.alpha_learning_rate), eps=1e-5)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(min=float(self.config.alpha_min), max=float(self.config.alpha_max))

    def _apply_schedule(self, progress: float) -> None:
        cosine_factor = _cosine_warm_restart_factor(
            progress,
            initial_fraction=self.config.lr_restart_initial_fraction,
            multiplier=self.config.lr_restart_multiplier,
            num_cycles=self.config.lr_restart_cycles,
        )
        actor_start = float(self.config.actor_learning_rate_start)
        actor_end = float(self.config.actor_learning_rate_end)
        critic_start = float(self.config.critic_learning_rate_start)
        critic_end = float(self.config.critic_learning_rate_end)

        self.current_learning_rate = actor_end + (actor_start - actor_end) * cosine_factor
        self.current_critic_learning_rate = critic_end + (critic_start - critic_end) * cosine_factor

        entropy_ratio = min(1.0, max(0.0, float(progress)) / max(1e-8, float(self.config.schedule_fraction)))
        self.current_target_entropy_ratio = float(self.config.target_entropy_ratio_start) + (
            float(self.config.target_entropy_ratio_end) - float(self.config.target_entropy_ratio_start)
        ) * entropy_ratio

        for group in self.actor_optimizer.param_groups:
            group["lr"] = self.current_learning_rate
        for group in self.critic_optimizer.param_groups:
            group["lr"] = self.current_critic_learning_rate

    def _augment_transition_minibatch(
        self,
        obs: torch.Tensor,
        state_fine: torch.Tensor,
        state_coarse: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        masks: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_state_fine: torch.Tensor,
        next_state_coarse: torch.Tensor,
        next_masks: torch.Tensor,
        apply_augmentation: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Tăng cường tích lũy HFlip/VFlip cho transition Off-Policy (giữ 100% gốc + nhánh lật đồng bộ obs/state/next)."""
        use_hflip = bool(self.config.use_horizontal_flip_augmentation)
        use_vflip = bool(self.config.use_vertical_flip_augmentation)
        sample_ratio = float(self.config.flip_augmentation_sample_ratio)
        if not apply_augmentation or (not use_hflip and not use_vflip) or sample_ratio <= 0.0:
            return (
                obs,
                state_fine,
                state_coarse,
                actions,
                rewards,
                masks,
                dones,
                next_obs,
                next_state_fine,
                next_state_coarse,
                next_masks,
            )

        batch_steps = obs.shape[0]
        sample_count = min(batch_steps, max(0, int(round(sample_ratio * batch_steps))))
        if sample_count == 0:
            return (
                obs,
                state_fine,
                state_coarse,
                actions,
                rewards,
                masks,
                dones,
                next_obs,
                next_state_fine,
                next_state_coarse,
                next_masks,
            )

        permutation = torch.randperm(batch_steps, device=self.device)
        first_indices = permutation[:sample_count]
        flip_specs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if use_hflip and use_vflip:
            second_indices = (
                permutation[sample_count : 2 * sample_count]
                if 2 * sample_count <= batch_steps
                else torch.randperm(batch_steps, device=self.device)[:sample_count]
            )
            flip_specs.append((-1, self._horizontal_flip_action_map, first_indices))
            flip_specs.append((-2, self._vertical_flip_action_map, second_indices))
        elif use_hflip:
            flip_specs.append((-1, self._horizontal_flip_action_map, first_indices))
        else:
            flip_specs.append((-2, self._vertical_flip_action_map, first_indices))

        obs_parts = [obs]
        sf_parts = [state_fine]
        sc_parts = [state_coarse]
        act_parts = [actions]
        rew_parts = [rewards]
        mask_parts = [masks]
        done_parts = [dones]
        nobs_parts = [next_obs]
        nsf_parts = [next_state_fine]
        nsc_parts = [next_state_coarse]
        nmask_parts = [next_masks]

        for flip_dim, action_map, idx in flip_specs:
            if idx.numel() == 0:
                continue
            obs_parts.append(obs[idx].flip(flip_dim))
            sf_parts.append(state_fine[idx].flip(flip_dim))
            sc_parts.append(state_coarse[idx].flip(flip_dim))
            act_parts.append(action_map[actions[idx]])
            rew_parts.append(rewards[idx])
            mask_parts.append(masks[idx])
            done_parts.append(dones[idx])
            nobs_parts.append(next_obs[idx].flip(flip_dim))
            nsf_parts.append(next_state_fine[idx].flip(flip_dim))
            nsc_parts.append(next_state_coarse[idx].flip(flip_dim))
            nmask_parts.append(next_masks[idx])

        return (
            torch.cat(obs_parts, dim=0),
            torch.cat(sf_parts, dim=0),
            torch.cat(sc_parts, dim=0),
            torch.cat(act_parts, dim=0),
            torch.cat(rew_parts, dim=0),
            torch.cat(mask_parts, dim=0),
            torch.cat(done_parts, dim=0),
            torch.cat(nobs_parts, dim=0),
            torch.cat(nsf_parts, dim=0),
            torch.cat(nsc_parts, dim=0),
            torch.cat(nmask_parts, dim=0),
        )

    @torch.no_grad()
    def act(
        self,
        obs_hwc_batch,
        deterministic: bool | torch.Tensor = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chuyển sang CHW và suy luận Actor nhanh trong pha thu thập (không cần chạy Critic)."""
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))
        actions, action_masks = self.model.act(obs_chw, deterministic=deterministic)
        return obs_chw, actions, action_masks

    def update(
        self,
        buffer: DualStateReplayBuffer,
        recent_count: int = 0,
        progress: float = 0.0,
        deadline: float | None = None,
    ) -> dict[str, object]:
        """Cập nhật Twin Q-Critics, Actor (Fast-then-Slow) + ActionMask Aux và Auto-Alpha."""
        self._apply_schedule(progress)
        self.model.train()

        total_critic_loss = 0.0
        total_actor_loss = 0.0
        total_sac_policy_loss = 0.0
        total_alpha_loss = 0.0
        total_q1_mean = 0.0
        total_q2_mean = 0.0
        total_td_error_abs = 0.0
        total_entropy = 0.0
        total_normalized_entropy = 0.0
        total_target_entropy = 0.0
        total_validity_loss = 0.0
        total_invalid_mass_loss = 0.0
        total_invalid_probability_mass = 0.0
        total_actor_grad_norm = 0.0
        total_critic_grad_norm = 0.0
        total_grad_norm_pre_clip = 0.0
        total_grad_norm_post_clip = 0.0
        total_move_pct = 0.0
        total_stay_pct = 0.0
        total_attack_pct = 0.0

        actor_updates = 0
        critic_updates = 0
        alpha_updates = 0
        combined_updates = 0
        actor_epochs_run = 0
        critic_epochs_run = 0
        epochs_run = 0

        # Lịch Fast-then-Slow thuần tuần hoàn: 5 iter x 1.5 epochs fast, 5 iter x 0.5 epochs slow; Critic giữ nguyên sac_epochs
        cycle_iterations = max(1, int(self.config.actor_fast_slow_cycle_iterations))
        is_fast_phase = ((self._fast_slow_step // cycle_iterations) % 2) == 0
        actor_multiplier = float(
            self.config.actor_fast_epoch_multiplier if is_fast_phase else self.config.actor_slow_epoch_multiplier
        )
        fast_slow_phase = "fast" if is_fast_phase else "slow"
        actor_epochs = max(1, int(round(self.config.sac_epochs * actor_multiplier)))
        critic_epochs = max(1, int(self.config.sac_epochs))
        max_epochs = max(actor_epochs, critic_epochs)

        initial_actor_weights = [parameter.detach().clone() for parameter in self._actor_parameters]
        initial_critic_weights = [parameter.detach().clone() for parameter in self._critic_parameters]

        flip_prob = float(self.config.flip_augmentation_iteration_probability)
        apply_flipping_this_iteration = (
            (bool(self.config.use_horizontal_flip_augmentation) or bool(self.config.use_vertical_flip_augmentation))
            and float(self.config.flip_augmentation_sample_ratio) > 0.0
            and flip_prob > 0.0
            and (flip_prob >= 1.0 or torch.rand(1).item() < flip_prob)
        )

        stay_index = int(self.model.action_masker.stay_action_index)
        num_move_actions = int(self.model.action_masker.num_move_actions)
        gamma = float(self.config.gamma)
        huber_beta = float(self.config.huber_beta)
        q_clip = float(self.config.q_target_clip)

        for epoch_index in range(max_epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            train_actor = epoch_index < actor_epochs
            train_critic = epoch_index < critic_epochs
            if not train_actor and not train_critic:
                break

            epochs_run += 1
            if train_actor:
                actor_epochs_run += 1
            if train_critic:
                critic_epochs_run += 1

            for (
                mb_obs,
                mb_sf,
                mb_sc,
                mb_actions,
                mb_rewards,
                mb_masks,
                mb_dones,
                mb_next_obs,
                mb_next_sf,
                mb_next_sc,
                mb_next_masks,
            ) in buffer.iter_mixed_minibatches(
                batch_steps=self.config.batch_steps,
                minibatch_steps=self.config.minibatch_steps,
                fresh_ratio=self.config.fresh_sample_ratio,
                recent_count=recent_count,
                target_device=self.device,
            ):
                if deadline is not None and time.monotonic() + 0.8 >= deadline:
                    break

                (
                    mb_obs,
                    mb_sf,
                    mb_sc,
                    mb_actions,
                    mb_rewards,
                    mb_masks,
                    mb_dones,
                    mb_next_obs,
                    mb_next_sf,
                    mb_next_sc,
                    mb_next_masks,
                ) = self._augment_transition_minibatch(
                    mb_obs,
                    mb_sf,
                    mb_sc,
                    mb_actions,
                    mb_rewards,
                    mb_masks,
                    mb_dones,
                    mb_next_obs,
                    mb_next_sf,
                    mb_next_sc,
                    mb_next_masks,
                    apply_augmentation=apply_flipping_this_iteration,
                )

                if not (
                    bool(torch.isfinite(mb_obs).all().item())
                    and bool(torch.isfinite(mb_rewards).all().item())
                    and bool(torch.isfinite(mb_next_obs).all().item())
                ):
                    continue

                batch_size, num_agents = mb_obs.shape[:2]
                step_pre_squared = 0.0
                step_post_squared = 0.0
                alpha_detached = self.alpha.detach()

                with torch.no_grad():
                    valid_action_mask = mb_masks > 0.5
                    if bool(valid_action_mask.any()):
                        valid_act = mb_actions[valid_action_mask]
                        is_stay = valid_act == stay_index
                        is_attack = valid_act >= num_move_actions
                        is_move = (~is_stay) & (~is_attack)
                        total_stay_pct += float(is_stay.float().mean().item() * 100.0)
                        total_attack_pct += float(is_attack.float().mean().item() * 100.0)
                        total_move_pct += float(is_move.float().mean().item() * 100.0)

                # ---------------- NHÁNH 1: TWIN Q-CRITICS (SOFT BELLMAN BACKUP) ----------------
                if train_critic:
                    with torch.no_grad():
                        next_obs_flat = mb_next_obs.reshape(batch_size * num_agents, *mb_next_obs.shape[2:])
                        next_probs_flat, next_log_probs_flat, _, _, _, next_eff_mask_flat = (
                            self.model.actor.get_action_distribution(next_obs_flat)
                        )
                        next_probs = next_probs_flat.reshape(batch_size, num_agents, -1)
                        next_safe_log_probs = next_log_probs_flat.reshape(batch_size, num_agents, -1)
                        next_eff_mask = next_eff_mask_flat.reshape(batch_size, num_agents, -1)

                        tgt_q1, tgt_q2 = self.model.target_q_values(
                            mb_next_obs, mb_next_sf, mb_next_sc, effective_mask=next_eff_mask
                        )
                        min_tgt_q = torch.minimum(tgt_q1, tgt_q2)
                        soft_v_next = (next_probs * (min_tgt_q - alpha_detached * next_safe_log_probs)).sum(dim=-1)
                        td_target = (mb_rewards + (1.0 - mb_dones) * gamma * mb_next_masks * soft_v_next).clamp(
                            -q_clip, q_clip
                        )

                        obs_flat_no_grad = mb_obs.reshape(batch_size * num_agents, *mb_obs.shape[2:])
                        curr_eff_mask = self.model.action_masker.compute_effectiveness_mask(obs_flat_no_grad).reshape(
                            batch_size, num_agents, -1
                        )

                    q1_all, q2_all = self.model.q_values(mb_obs, mb_sf, mb_sc, effective_mask=curr_eff_mask)
                    gather_idx = mb_actions.unsqueeze(-1)
                    q1_taken = q1_all.gather(-1, gather_idx).squeeze(-1)
                    q2_taken = q2_all.gather(-1, gather_idx).squeeze(-1)

                    q1_loss = _masked_mean(
                        F.smooth_l1_loss(q1_taken, td_target, beta=huber_beta, reduction="none"), mb_masks
                    )
                    q2_loss = _masked_mean(
                        F.smooth_l1_loss(q2_taken, td_target, beta=huber_beta, reduction="none"), mb_masks
                    )
                    critic_loss = 0.5 * (q1_loss + q2_loss)

                    self.critic_optimizer.zero_grad(set_to_none=True)
                    critic_loss.backward()
                    critic_valid = bool(torch.isfinite(critic_loss).item()) and _parameters_gradients_finite(
                        self._critic_parameters
                    )
                    if not critic_valid:
                        self.critic_optimizer.zero_grad(set_to_none=True)
                    else:
                        critic_grad_pre = float(
                            nn.utils.clip_grad_norm_(self._critic_parameters, self.config.critic_max_grad_norm).item()
                        )
                        critic_grad_post = _group_gradient_norm(self._critic_parameters)
                        if (
                            math.isfinite(critic_grad_pre)
                            and math.isfinite(critic_grad_post)
                            and _parameters_gradients_finite(self._critic_parameters)
                        ):
                            self.critic_optimizer.step()
                            self.model.soft_update_targets(self.config.tau)

                            with torch.no_grad():
                                td_err = _masked_mean(
                                    0.5 * ((q1_taken - td_target).abs() + (q2_taken - td_target).abs()), mb_masks
                                )
                                q1_avg = _masked_mean(q1_taken, mb_masks)
                                q2_avg = _masked_mean(q2_taken, mb_masks)

                            total_critic_loss += float(critic_loss.item())
                            total_q1_mean += float(q1_avg.item())
                            total_q2_mean += float(q2_avg.item())
                            total_td_error_abs += float(td_err.item())
                            total_critic_grad_norm += critic_grad_pre
                            step_pre_squared += critic_grad_pre ** 2
                            step_post_squared += critic_grad_post ** 2
                            critic_updates += 1
                        else:
                            self.critic_optimizer.zero_grad(set_to_none=True)

                # ---------------- NHÁNH 2: ACTOR (MAX-ENTROPY + AUXILIARY) & AUTO-ALPHA ----------------
                if train_actor:
                    obs_flat = mb_obs.reshape(batch_size * num_agents, *mb_obs.shape[2:])
                    probs_flat, safe_log_probs_flat, masked_logits_flat, raw_logits_flat, validity_logits_flat, eff_mask_flat = (
                        self.model.actor.get_action_distribution(obs_flat)
                    )
                    if not bool(torch.isfinite(masked_logits_flat).all().item()):
                        self.actor_optimizer.zero_grad(set_to_none=True)
                    else:
                        probs = probs_flat.reshape(batch_size, num_agents, -1)
                        safe_log_probs = safe_log_probs_flat.reshape(batch_size, num_agents, -1)
                        raw_logits = raw_logits_flat.reshape(batch_size, num_agents, -1)
                        validity_logits = validity_logits_flat.reshape(batch_size, num_agents, -1)
                        eff_mask = eff_mask_flat.reshape(batch_size, num_agents, -1)

                        with torch.no_grad():
                            q1_curr, q2_curr = self.model.q_values(mb_obs, mb_sf, mb_sc, effective_mask=eff_mask)
                            min_q_curr = torch.minimum(q1_curr, q2_curr)

                        sac_policy_loss = _masked_mean(
                            (probs * (alpha_detached * safe_log_probs - min_q_curr)).sum(dim=-1), mb_masks
                        )
                        validity_loss = (
                            compute_balanced_validity_loss(validity_logits, eff_mask, mb_masks)
                            if self.config.validity_loss_coef > 0.0
                            else torch.zeros((), dtype=torch.float32, device=self.device)
                        )
                        if self.config.invalid_mass_loss_coef > 0.0:
                            invalid_mass_loss, invalid_prob_mass = compute_invalid_mass_loss(
                                raw_logits, eff_mask, mb_masks
                            )
                        else:
                            invalid_mass_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                            with torch.no_grad():
                                raw_probs = torch.softmax(raw_logits, dim=-1)
                                invalid_mass = (raw_probs * (~eff_mask).to(dtype=torch.float32)).sum(dim=-1)
                                invalid_prob_mass = _masked_mean(invalid_mass, mb_masks)

                        actor_objective = (
                            sac_policy_loss
                            + float(self.config.validity_loss_coef) * validity_loss
                            + float(self.config.invalid_mass_loss_coef) * invalid_mass_loss
                        )
                        self.actor_optimizer.zero_grad(set_to_none=True)
                        actor_objective.backward()
                        actor_valid = bool(torch.isfinite(actor_objective).item()) and _parameters_gradients_finite(
                            self._actor_parameters
                        )
                        if not actor_valid:
                            self.actor_optimizer.zero_grad(set_to_none=True)
                        else:
                            actor_grad_pre = float(
                                nn.utils.clip_grad_norm_(self._actor_parameters, self.config.actor_max_grad_norm).item()
                            )
                            actor_grad_post = _group_gradient_norm(self._actor_parameters)
                            if (
                                math.isfinite(actor_grad_pre)
                                and math.isfinite(actor_grad_post)
                                and _parameters_gradients_finite(self._actor_parameters)
                            ):
                                self.actor_optimizer.step()

                                with torch.no_grad():
                                    entropy = -(probs.detach() * safe_log_probs.detach()).sum(dim=-1)
                                    valid_counts = eff_mask.sum(dim=-1).to(dtype=torch.float32)
                                    target_ent_map = self.current_target_entropy_ratio * torch.log(
                                        valid_counts.clamp(min=1.0)
                                    )
                                    entropy_eligible = ((mb_masks > 0.5) & (valid_counts >= 2.0)).to(dtype=torch.float32)
                                    mean_entropy = float(_masked_mean(entropy, mb_masks).item())
                                    mean_norm_entropy = float(
                                        _masked_mean(entropy / valid_counts.clamp(min=2.0).log(), entropy_eligible).item()
                                    )
                                    mean_target_entropy = float(_masked_mean(target_ent_map, mb_masks).item())

                                if self.config.auto_alpha:
                                    alpha_loss = _masked_mean(
                                        self.log_alpha * (entropy - target_ent_map).detach(), mb_masks
                                    )
                                    self.alpha_optimizer.zero_grad(set_to_none=True)
                                    alpha_loss.backward()
                                    if bool(torch.isfinite(alpha_loss).item()) and bool(
                                        torch.isfinite(self.log_alpha.grad).all().item()
                                    ):
                                        self.alpha_optimizer.step()
                                        with torch.no_grad():
                                            self.log_alpha.data.clamp_(self._log_alpha_min, self._log_alpha_max)
                                        total_alpha_loss += float(alpha_loss.item())
                                        alpha_updates += 1
                                    else:
                                        self.alpha_optimizer.zero_grad(set_to_none=True)

                                total_actor_loss += float(actor_objective.item())
                                total_sac_policy_loss += float(sac_policy_loss.item())
                                total_entropy += mean_entropy
                                total_normalized_entropy += mean_norm_entropy
                                total_target_entropy += mean_target_entropy
                                total_validity_loss += float(validity_loss.item())
                                total_invalid_mass_loss += float(invalid_mass_loss.item())
                                total_invalid_probability_mass += float(invalid_prob_mass.item())
                                total_actor_grad_norm += actor_grad_pre
                                step_pre_squared += actor_grad_pre ** 2
                                step_post_squared += actor_grad_post ** 2
                                actor_updates += 1
                            else:
                                self.actor_optimizer.zero_grad(set_to_none=True)

                total_grad_norm_pre_clip += step_pre_squared ** 0.5
                total_grad_norm_post_clip += step_post_squared ** 0.5
                combined_updates += 1

        if epochs_run > 0:
            self._fast_slow_step += 1

        with torch.no_grad():
            update_to_weight_actor = _compute_update_to_weight_ratio(initial_actor_weights, self._actor_parameters)
            update_to_weight_critic = _compute_update_to_weight_ratio(initial_critic_weights, self._critic_parameters)
            update_to_weight_ratio = _compute_update_to_weight_ratio(
                initial_actor_weights + initial_critic_weights,
                self._actor_parameters + self._critic_parameters,
            )

        actor_denom = max(1, actor_updates)
        critic_denom = max(1, critic_updates)
        combined_denom = max(1, combined_updates)
        mean_actor_obj = total_actor_loss / actor_denom
        mean_critic_loss = total_critic_loss / critic_denom
        mean_total_loss = (mean_actor_obj + mean_critic_loss) if combined_updates > 0 else 0.0

        return {
            "loss": mean_total_loss,
            "actor_loss": total_sac_policy_loss / actor_denom,
            "critic_loss": mean_critic_loss,
            "alpha_loss": total_alpha_loss / max(1, alpha_updates),
            "alpha": float(self.alpha.item()),
            "entropy": total_entropy / actor_denom,
            "normalized_entropy": total_normalized_entropy / actor_denom,
            "target_entropy": total_target_entropy / actor_denom,
            "q1_mean": total_q1_mean / critic_denom,
            "q2_mean": total_q2_mean / critic_denom,
            "td_error_abs": total_td_error_abs / critic_denom,
            "validity_loss": total_validity_loss / actor_denom,
            "invalid_mass_loss": total_invalid_mass_loss / actor_denom,
            "invalid_probability_mass": total_invalid_probability_mass / actor_denom,
            "grad_norm": total_grad_norm_pre_clip / combined_denom,
            "grad_norm_pre_clip": total_grad_norm_pre_clip / combined_denom,
            "grad_norm_post_clip": total_grad_norm_post_clip / combined_denom,
            "grad_norm_actor": total_actor_grad_norm / actor_denom,
            "grad_norm_critic": total_critic_grad_norm / critic_denom,
            "epochs_run": epochs_run,
            "actor_epochs_run": actor_epochs_run,
            "critic_epochs_run": critic_epochs_run,
            "fast_slow_phase": fast_slow_phase,
            "update_to_weight_ratio": update_to_weight_ratio,
            "update_to_weight_actor": update_to_weight_actor,
            "update_to_weight_critic": update_to_weight_critic,
            "move_percentage": total_move_pct / combined_denom,
            "stay_percentage": total_stay_pct / combined_denom,
            "attack_percentage": total_attack_pct / combined_denom,
            "learning_rate": float(self.current_learning_rate),
            "critic_learning_rate": float(self.current_critic_learning_rate),
            "target_entropy_ratio": float(self.current_target_entropy_ratio),
        }
