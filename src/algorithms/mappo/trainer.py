"""`RunningValueNorm`, auxiliary losses và `MAPPOTrainer` (Unified Obs+State Critic + PPO-Clip)."""

from __future__ import annotations

import math
import time

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.mappo.config import MAPPOConfig
from src.algorithms.mappo.net import ACTION_MASK_VALUE, MAPPOModel, move_hwc_to_chw
from src.common.buffers.rollout_buffer import RolloutBuffer
from src.common.utils import DEVICE


def _build_horizontal_flip_action_map(device: torch.device) -> torch.Tensor:
    """Bảng ánh xạ chỉ số action khi lật ngang đối xứng (`x -> W - 1 - x`, `dx -> -dx`, khớp `bz.MIRROR_ACTION`)."""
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


class RunningValueNorm:
    """Chuẩn hóa mục tiêu Gain theo batch (bằng EMA nhanh trên từng minibatch)."""

    def __init__(self, epsilon: float = 1e-5, momentum: float = 0.2, device: torch.device = DEVICE):
        self.device = torch.device(device)
        self.epsilon = float(epsilon)
        self.momentum = float(momentum)
        self.mean = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.variance = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        self._initialized = False

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        flat = values.detach().float()
        batch_mean = flat.mean()
        batch_variance = flat.var(unbiased=False).clamp(min=1e-6)
        if not self._initialized:
            self.mean = batch_mean
            self.variance = batch_variance
            self._initialized = True
        else:
            momentum = self.momentum
            self.mean = (1.0 - momentum) * self.mean + momentum * batch_mean
            self.variance = (1.0 - momentum) * self.variance + momentum * batch_variance

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / (self.variance.sqrt() + self.epsilon)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * (self.variance.sqrt() + self.epsilon) + self.mean


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    if returns.numel() == 0:
        return 0.0
    variance_returns = returns.var(unbiased=False)
    return float((1.0 - (returns - values).var(unbiased=False) / (variance_returns + 1e-8)).item())


def _group_gradient_norm(parameters: list[nn.Parameter]) -> float:
    gradients = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.0
    total_squared = sum(float(gradient.square().sum().item()) for gradient in gradients)
    return float(total_squared ** 0.5)


def _parameters_gradients_finite(parameters: list[nn.Parameter]) -> bool:
    """Kiểm tra mọi gradient khác None của nhóm tham số đều hữu hạn (tránh inf*0=NaN khi clip)."""
    for parameter in parameters:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return False
    return True


def _safe_log_prob_from_raw(raw_log_prob: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Tính `log(exp(raw_log_prob) + epsilon)` ổn định bằng `logaddexp` để tránh `-inf` hoặc cực trị nhỏ."""
    eps_value = float(epsilon)
    if eps_value <= 0.0:
        return raw_log_prob
    log_epsilon = torch.full_like(raw_log_prob, math.log(eps_value))
    return torch.logaddexp(raw_log_prob, log_epsilon)


def _cosine_warm_restart_factor(
    progress: float,
    initial_fraction: float,
    multiplier: float,
    num_cycles: int = 3,
) -> float:
    """Hệ số Cosine Annealing có Warm Restarts (giới hạn `num_cycles` chu kỳ theo progress, hết chu kỳ cuối giữ 0.0)."""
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

    # Sau khi hoàn tất đủ `num_cycles` chu kỳ (từ ~98% progress với 0.14 * (1+2+4)), giữ nguyên lr_end
    return 0.0


def _compute_value_calibration(
    values: torch.Tensor,
    returns: torch.Tensor,
    num_bins: int = 10,
) -> dict[str, object]:
    """Tính bias, MAE, hệ số hồi quy tuyến tính và 10 bin quantile kèm độ lệch chuẩn & số mẫu."""
    if values.numel() == 0:
        return {
            "bias": 0.0,
            "mae": 0.0,
            "slope": 0.0,
            "intercept": 0.0,
            "bins": {"predicted": [], "target": [], "target_std": [], "count": []},
        }
    flat_values = values.detach().float().reshape(-1)
    flat_returns = returns.detach().float().reshape(-1)
    bias = float((flat_values - flat_returns).mean().item())
    mae = float((flat_values - flat_returns).abs().mean().item())
    mean_values = flat_values.mean()
    mean_returns = flat_returns.mean()
    variance_values = flat_values.var(unbiased=False)
    covariance = ((flat_values - mean_values) * (flat_returns - mean_returns)).mean()
    slope = float((covariance / (variance_values + 1e-8)).item())
    intercept = float((mean_returns - slope * mean_values).item())

    sorted_indices = torch.argsort(flat_values)
    chunks = torch.chunk(sorted_indices, min(num_bins, int(sorted_indices.numel())))
    predicted_bins: list[float] = []
    target_bins: list[float] = []
    target_std_bins: list[float] = []
    count_bins: list[int] = []
    for chunk in chunks:
        if chunk.numel() > 0:
            predicted_bins.append(float(flat_values[chunk].mean().item()))
            chunk_returns = flat_returns[chunk]
            target_bins.append(float(chunk_returns.mean().item()))
            target_std_bins.append(float(chunk_returns.std(unbiased=False).item()))
            count_bins.append(int(chunk.numel()))
    return {
        "bias": bias,
        "mae": mae,
        "slope": slope,
        "intercept": intercept,
        "bins": {
            "predicted": predicted_bins,
            "target": target_bins,
            "target_std": target_std_bins,
            "count": count_bins,
        },
    }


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
    """Multi-label balanced BCE per-sample trên toàn bộ 21 candidate actions (Mục 6.3)."""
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
    """`-log(P_valid + epsilon)` ổn định bằng log-sum-exp trên `raw_logits` (Mục 6.4)."""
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


class MAPPOTrainer:
    """Quản lý rollout inference và tối ưu PPO-Clip với Unified Obs+State Critic & Auxiliary Objectives."""

    def __init__(self, model: MAPPOModel, config: MAPPOConfig, device: torch.device = DEVICE):
        self.config = config
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            self.model.optimize_for_training()

        self.current_learning_rate = float(config.actor_learning_rate_start)
        self.current_critic_learning_rate = float(config.critic_learning_rate_start)
        self.current_entropy_coef = float(config.entropy_coef_start)
        self._fast_slow_step = 0
        self.value_normalizer: RunningValueNorm | None = (
            RunningValueNorm(device=self.device) if config.use_value_norm else None
        )
        self._horizontal_flip_action_map = _build_horizontal_flip_action_map(self.device)
        self._vertical_flip_action_map = _build_vertical_flip_action_map(self.device)

        parameter_groups_map = self.model.parameter_groups()
        self._parameter_groups_map = parameter_groups_map
        all_trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        grouped = (
            parameter_groups_map["actor"]
            + parameter_groups_map["state_critic"]
            + parameter_groups_map["obs_critic"]
        )
        if len(grouped) != len(all_trainable) or len({parameter.data_ptr() for parameter in grouped}) != len(all_trainable):
            raise AssertionError("Phát hiện tham số trùng lặp hoặc bỏ sót khi chia nhóm optimizer.")

        self._actor_parameters = list(parameter_groups_map["actor"])
        self._critic_parameters = list(parameter_groups_map["state_critic"]) + list(parameter_groups_map["obs_critic"])
        self.actor_optimizer = torch.optim.Adam(
            [{"params": self._actor_parameters, "lr": self.current_learning_rate, "group_name": "actor"}],
            eps=1e-5,
        )
        critic_groups = [
            {"params": parameter_groups_map[group_name], "lr": self.current_critic_learning_rate, "group_name": group_name}
            for group_name in ("state_critic", "obs_critic")
            if parameter_groups_map[group_name]
        ]
        self.critic_optimizer = torch.optim.Adam(critic_groups, eps=1e-5)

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
        self.current_entropy_coef = float(self.config.entropy_coef_start) + (
            float(self.config.entropy_coef_end) - float(self.config.entropy_coef_start)
        ) * entropy_ratio
        for group in self.actor_optimizer.param_groups:
            group["lr"] = self.current_learning_rate
        for group in self.critic_optimizer.param_groups:
            group["lr"] = self.current_critic_learning_rate

    def combine_values(self, team_value: torch.Tensor, individual_value: torch.Tensor) -> torch.Tensor:
        """Actor và GAE học thuần theo `individual_value` (Obs+State Value); `team_value` chỉ phục vụ vẽ log."""
        return individual_value

    def _precompute_flipped_old_log_probs(
        self,
        buffer: RolloutBuffer,
        filled_steps: int,
        use_horizontal_flip: bool,
        use_vertical_flip: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Tính sẵn `old_log_probs` trên ảnh và action đã lật theo `theta_old` trước vòng epoch PPO."""
        total_steps = filled_steps * buffer.num_envs
        num_agents = buffer.num_agents
        obs_flat = buffer.obs[:filled_steps].reshape(total_steps, num_agents, *buffer.obs_shape)
        actions_flat = buffer.actions[:filled_steps].reshape(total_steps, num_agents)

        old_log_probs_horizontal = (
            torch.empty((total_steps, num_agents), dtype=torch.float32, device=self.device)
            if use_horizontal_flip
            else None
        )
        old_log_probs_vertical = (
            torch.empty((total_steps, num_agents), dtype=torch.float32, device=self.device)
            if use_vertical_flip
            else None
        )
        flip_targets: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if old_log_probs_horizontal is not None:
            flip_targets.append((-1, self._horizontal_flip_action_map, old_log_probs_horizontal))
        if old_log_probs_vertical is not None:
            flip_targets.append((-2, self._vertical_flip_action_map, old_log_probs_vertical))
        if not flip_targets:
            return None, None

        chunk_size = max(1, int(self.config.minibatch_steps))
        was_actor_training = self.model.actor.training
        self.model.actor.eval()
        try:
            with torch.no_grad():
                for start in range(0, total_steps, chunk_size):
                    end = min(total_steps, start + chunk_size)
                    obs_chunk = obs_flat[start:end].to(self.device)
                    actions_chunk = actions_flat[start:end].to(self.device)
                    chunk_steps = obs_chunk.shape[0]
                    for flip_dimension, action_map, target_tensor in flip_targets:
                        obs_flipped_flat = obs_chunk.flip(flip_dimension).reshape(
                            chunk_steps * num_agents, *obs_chunk.shape[2:]
                        )
                        actions_flipped_flat = action_map[actions_chunk].reshape(chunk_steps * num_agents)
                        masked_logits_flat, _, _, _ = self.model.actor.forward_components(obs_flipped_flat)
                        if not bool(torch.isfinite(masked_logits_flat).all().item()):
                            if target_tensor is old_log_probs_horizontal:
                                old_log_probs_horizontal = None
                            if target_tensor is old_log_probs_vertical:
                                old_log_probs_vertical = None
                            continue
                        distribution = torch.distributions.Categorical(logits=masked_logits_flat)
                        target_tensor[start:end] = _safe_log_prob_from_raw(
                            distribution.log_prob(actions_flipped_flat).reshape(chunk_steps, num_agents),
                            self.config.log_prob_epsilon,
                        )
        finally:
            self.model.actor.train(was_actor_training)

        return old_log_probs_horizontal, old_log_probs_vertical

    def _augment_minibatch(
        self,
        obs: torch.Tensor,
        state_fine: torch.Tensor,
        state_coarse: torch.Tensor | None,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        alive: torch.Tensor,
        old_log_probs_horizontal: torch.Tensor | None = None,
        old_log_probs_vertical: torch.Tensor | None = None,
        apply_augmentation: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Tăng cường tích lũy không ghi đè: giữ 100% gốc + nhánh lật dùng đúng `old_log_probs` trên dữ liệu đã lật."""
        use_horizontal_flip = bool(self.config.use_horizontal_flip_augmentation)
        use_vertical_flip = bool(self.config.use_vertical_flip_augmentation)
        sample_ratio = float(self.config.flip_augmentation_sample_ratio)
        if not apply_augmentation or (not use_horizontal_flip and not use_vertical_flip) or sample_ratio <= 0.0:
            return obs, state_fine, state_coarse, actions, old_log_probs, advantages, returns, alive

        batch_steps = obs.shape[0]
        sample_count = min(batch_steps, max(0, int(round(sample_ratio * batch_steps))))
        if sample_count == 0:
            return obs, state_fine, state_coarse, actions, old_log_probs, advantages, returns, alive

        permutation = torch.randperm(batch_steps, device=self.device)
        horizontal_indices = permutation[:sample_count]
        if use_horizontal_flip and use_vertical_flip:
            # Khi 2 * sample_count <= B, lấy 2 lát không giao nhau; ngược lại rút thêm mẫu độc lập cho VFlip
            vertical_indices = (
                permutation[sample_count : 2 * sample_count]
                if 2 * sample_count <= batch_steps
                else torch.randperm(batch_steps, device=self.device)[:sample_count]
            )
            flip_specifications = [
                (-1, self._horizontal_flip_action_map, horizontal_indices, old_log_probs_horizontal),
                (-2, self._vertical_flip_action_map, vertical_indices, old_log_probs_vertical),
            ]
        elif use_horizontal_flip:
            flip_specifications = [
                (-1, self._horizontal_flip_action_map, horizontal_indices, old_log_probs_horizontal)
            ]
        else:
            flip_specifications = [
                (-2, self._vertical_flip_action_map, horizontal_indices, old_log_probs_vertical)
            ]

        obs_parts = [obs]
        state_fine_parts = [state_fine]
        state_coarse_parts = [state_coarse] if state_coarse is not None else []
        actions_parts = [actions]
        old_log_probs_parts = [old_log_probs]
        advantages_parts = [advantages]
        returns_parts = [returns]
        alive_parts = [alive]

        for flip_dimension, action_map, indices, flipped_old_log_probs in flip_specifications:
            # Bắt buộc phải có flipped_old_log_probs khớp với theta_old; tuyệt đối không fallback về old_log_probs gốc
            if indices.numel() == 0 or flipped_old_log_probs is None:
                continue
            selected_flipped_old_log_probs = flipped_old_log_probs[indices]
            if not bool(torch.isfinite(selected_flipped_old_log_probs).all().item()):
                continue
            obs_parts.append(obs[indices].flip(flip_dimension))
            state_fine_parts.append(state_fine[indices].flip(flip_dimension))
            if state_coarse is not None:
                state_coarse_parts.append(state_coarse[indices].flip(flip_dimension))
            actions_parts.append(action_map[actions[indices]])
            old_log_probs_parts.append(selected_flipped_old_log_probs)
            advantages_parts.append(advantages[indices])
            returns_parts.append(returns[indices])
            alive_parts.append(alive[indices])

        return (
            torch.cat(obs_parts, dim=0),
            torch.cat(state_fine_parts, dim=0),
            torch.cat(state_coarse_parts, dim=0) if state_coarse is not None else None,
            torch.cat(actions_parts, dim=0),
            torch.cat(old_log_probs_parts, dim=0),
            torch.cat(advantages_parts, dim=0),
            torch.cat(returns_parts, dim=0),
            torch.cat(alive_parts, dim=0),
        )

    @torch.no_grad()
    def act_and_value(
        self,
        obs_hwc_batch,
        state_fine_hwc_batch,
        state_coarse_hwc_batch=None,
        deterministic: bool | torch.Tensor = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Chuyển sang CHW, suy luận Actor + Unified Critic và trả về value `(E, N)` đã giải chuẩn hóa."""
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))               # (E, N, 7, 13, 13)
        state_fine_chw = move_hwc_to_chw(torch.as_tensor(state_fine_hwc_batch, dtype=torch.float32, device=self.device)) # (E, 9, 15, 15)
        state_coarse_chw = (
            move_hwc_to_chw(torch.as_tensor(state_coarse_hwc_batch, dtype=torch.float32, device=self.device))          # (E, 9, 9, 9)
            if state_coarse_hwc_batch is not None
            else None
        )

        actions, raw_log_probs, team_value_normalized, individual_value_normalized, action_masks = self.model.act_and_value(
            obs_chw,
            state_fine_chw,
            state_coarse_chw,
            deterministic=deterministic,
        )
        log_probs = _safe_log_prob_from_raw(raw_log_probs, self.config.log_prob_epsilon)
        merged_value_normalized = self.combine_values(team_value_normalized, individual_value_normalized)
        if self.value_normalizer is not None:
            merged_value_real = self.value_normalizer.denormalize(merged_value_normalized)
        else:
            merged_value_real = merged_value_normalized
        return (
            obs_chw,
            state_fine_chw,
            state_coarse_chw,
            actions,
            log_probs,
            merged_value_real,
            action_masks,
        )

    @torch.no_grad()
    def bootstrap_values(
        self,
        obs_hwc_batch,
        alive_masks_batch,
        state_fine_hwc_batch,
        state_coarse_hwc_batch=None,
    ) -> torch.Tensor:
        """Ước lượng combined value ở thang reward thật cho truncation và cuối rollout."""
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))
        state_fine_chw = move_hwc_to_chw(torch.as_tensor(state_fine_hwc_batch, dtype=torch.float32, device=self.device))
        state_coarse_chw = (
            move_hwc_to_chw(torch.as_tensor(state_coarse_hwc_batch, dtype=torch.float32, device=self.device))
            if state_coarse_hwc_batch is not None
            else None
        )
        alive_masks = torch.as_tensor(alive_masks_batch, dtype=torch.float32, device=self.device)

        team_value, individual_value = self.model.get_values(
            obs_chw,
            state_fine_chw,
            state_coarse_chw,
        )
        combined_value_normalized = self.combine_values(team_value, individual_value)  # (B, N)
        combined_value = (
            self.value_normalizer.denormalize(combined_value_normalized)
            if self.value_normalizer is not None
            else combined_value_normalized
        )
        return combined_value * alive_masks

    def update(
        self,
        buffer: RolloutBuffer,
        progress: float = 0.0,
        deadline: float | None = None,
    ) -> dict[str, object]:
        self._apply_schedule(progress)
        self.model.train()

        total_actor_objective_loss = 0.0
        total_policy_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_normalized_entropy = 0.0
        total_validity_loss = 0.0
        total_invalid_mass_loss = 0.0
        total_invalid_probability_mass = 0.0
        total_kl = 0.0
        total_kl_median = 0.0
        total_kl_p90 = 0.0
        total_clip_fraction = 0.0
        total_ratio_mean = 0.0
        total_ratio_std = 0.0
        total_ratio_max = 0.0
        total_grad_norm_pre_clip = 0.0
        total_grad_norm_post_clip = 0.0
        total_actor_grad_norm = 0.0
        total_critic_grad_norm = 0.0
        actor_updates = 0
        critic_updates = 0
        combined_updates = 0
        actor_epochs_run = 0
        critic_epochs_run = 0
        epochs_run = 0
        kl_early_stopped = False

        epoch_approx_kl_list: list[float] = []
        epoch_approx_kl_median_list: list[float] = []
        epoch_approx_kl_p90_list: list[float] = []
        epoch_clip_fraction_list: list[float] = []
        epoch_ratio_mean_list: list[float] = []
        epoch_ratio_max_list: list[float] = []
        epoch_grad_norm_pre_clip_list: list[float] = []
        epoch_grad_norm_post_clip_list: list[float] = []

        filled_steps = buffer.step
        explained_variance = 0.0
        target_return_mean = target_return_std = target_return_min = target_return_max = 0.0
        gae_advantage_mean = gae_advantage_std = gae_advantage_abs_mean = gae_advantage_clip_fraction = 0.0
        calibration = _compute_value_calibration(torch.empty(0), torch.empty(0))
        move_percentage = stay_percentage = attack_percentage = 0.0

        if filled_steps > 0:
            with torch.no_grad():
                valid_mask = buffer.masks[:filled_steps] > 0.5
                if bool(valid_mask.any()):
                    valid_returns = buffer.returns[:filled_steps][valid_mask]
                    # Lỗi A: Cập nhật RunningValueNorm đúng 1 lần/iteration trên dữ liệu gốc trước vòng epochs/minibatches
                    if self.value_normalizer is not None:
                        self.value_normalizer.update(valid_returns)
                    valid_values = buffer.values[:filled_steps][valid_mask]
                    valid_advantages = buffer.advantages[:filled_steps][valid_mask]

                    explained_variance = _explained_variance(valid_returns, valid_values)
                    target_return_mean = float(valid_returns.mean().item())
                    target_return_std = float(valid_returns.std(unbiased=False).item())
                    target_return_min = float(valid_returns.min().item())
                    target_return_max = float(valid_returns.max().item())

                    gae_advantage_mean = float(valid_advantages.mean().item())
                    gae_advantage_std = float(valid_advantages.std(unbiased=False).item())
                    gae_advantage_abs_mean = float(valid_advantages.abs().mean().item())
                    standardized_advantages = (valid_advantages - valid_advantages.mean()) / (
                        valid_advantages.std(unbiased=False) + 1e-8
                    )
                    clip_limit = float(self.config.advantage_clip) if self.config.advantage_clip else 0.0
                    if clip_limit > 0.0:
                        gae_advantage_clip_fraction = float(
                            (standardized_advantages.abs() > clip_limit).float().mean().item() * 100.0
                        )

                    calibration = _compute_value_calibration(valid_values, valid_returns)

                    valid_actions = buffer.actions[:filled_steps][valid_mask]
                    stay_index = int(self.model.action_masker.stay_action_index)
                    num_move_actions = int(self.model.action_masker.num_move_actions)
                    is_stay = valid_actions == stay_index
                    is_attack = valid_actions >= num_move_actions
                    is_move = (~is_stay) & (~is_attack)
                    stay_percentage = float(is_stay.float().mean().item() * 100.0)
                    attack_percentage = float(is_attack.float().mean().item() * 100.0)
                    move_percentage = float(is_move.float().mean().item() * 100.0)

        # Lịch Fast-then-Slow cho Actor: 5 iter x 1.5 epochs, 5 iter tiếp x 0.5 epochs (reset khi KL early stop)
        cycle_iterations = max(1, int(self.config.actor_fast_slow_cycle_iterations))
        is_fast_phase = ((self._fast_slow_step // cycle_iterations) % 2) == 0
        actor_multiplier = float(
            self.config.actor_fast_epoch_multiplier if is_fast_phase else self.config.actor_slow_epoch_multiplier
        )
        fast_slow_phase = "fast" if is_fast_phase else "slow"
        actor_epochs = max(1, int(round(self.config.ppo_epochs * actor_multiplier)))
        critic_epochs = max(1, int(self.config.ppo_epochs))
        max_epochs = max(actor_epochs, critic_epochs)

        # Chụp norm trọng số trước cập nhật để đo update-to-weight ratio
        initial_actor_weights = [parameter.detach().clone() for parameter in self._actor_parameters]
        initial_critic_weights = [parameter.detach().clone() for parameter in self._critic_parameters]

        flip_iteration_probability = float(self.config.flip_augmentation_iteration_probability)
        apply_flipping_this_iteration = (
            (bool(self.config.use_horizontal_flip_augmentation) or bool(self.config.use_vertical_flip_augmentation))
            and float(self.config.flip_augmentation_sample_ratio) > 0.0
            and flip_iteration_probability > 0.0
            and (flip_iteration_probability >= 1.0 or torch.rand(1).item() < flip_iteration_probability)
        )
        if apply_flipping_this_iteration and filled_steps > 0:
            old_log_probs_horizontal, old_log_probs_vertical = self._precompute_flipped_old_log_probs(
                buffer,
                filled_steps=filled_steps,
                use_horizontal_flip=bool(self.config.use_horizontal_flip_augmentation),
                use_vertical_flip=bool(self.config.use_vertical_flip_augmentation),
            )
        else:
            old_log_probs_horizontal = None
            old_log_probs_vertical = None

        for epoch_index in range(max_epochs):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            train_actor = (epoch_index < actor_epochs) and (not kl_early_stopped)
            train_critic = epoch_index < critic_epochs
            if not train_actor and not train_critic:
                break

            epochs_run += 1
            if train_actor:
                actor_epochs_run += 1
            if train_critic:
                critic_epochs_run += 1

            epoch_kl_samples: list[torch.Tensor] = []
            epoch_clip = 0.0
            epoch_ratio_mean = 0.0
            epoch_ratio_max = 0.0
            epoch_grad_pre = 0.0
            epoch_grad_post = 0.0
            actor_minibatch_count = 0
            epoch_minibatch_count = 0
            actor_halted_in_epoch = False

            for (
                selected_indices,
                obs_batch,
                state_fine_batch,
                state_coarse_batch,
                actions_batch,
                _unused_masks_batch,
                old_log_probs_batch,
                advantages_batch,
                returns_batch,
                alive_batch,
            ) in buffer.iter_ppo_minibatches(
                self.config.minibatch_steps,
                target_device=self.device,
                advantage_clip=self.config.advantage_clip,
                normalize_advantages=False,
                return_indices=True,
            ):
                original_batch_steps = obs_batch.shape[0]
                (
                    minibatch_obs,
                    minibatch_state_fine,
                    minibatch_state_coarse,
                    minibatch_actions,
                    minibatch_old_log_probs,
                    minibatch_advantages,
                    minibatch_returns,
                    minibatch_alive,
                ) = self._augment_minibatch(
                    obs_batch,
                    state_fine_batch,
                    state_coarse_batch,
                    actions_batch,
                    old_log_probs_batch,
                    advantages_batch,
                    returns_batch,
                    alive_batch,
                    old_log_probs_horizontal=(
                        old_log_probs_horizontal[selected_indices]
                        if old_log_probs_horizontal is not None
                        else None
                    ),
                    old_log_probs_vertical=(
                        old_log_probs_vertical[selected_indices]
                        if old_log_probs_vertical is not None
                        else None
                    ),
                    apply_augmentation=apply_flipping_this_iteration,
                )

                if not (
                    bool(torch.isfinite(minibatch_obs).all().item())
                    and bool(torch.isfinite(minibatch_old_log_probs).all().item())
                    and bool(torch.isfinite(minibatch_advantages).all().item())
                    and bool(torch.isfinite(minibatch_returns).all().item())
                ):
                    continue

                alive_bool = minibatch_alive > 0.5
                has_alive = bool(alive_bool.any())
                original_alive_bool = minibatch_alive[:original_batch_steps] > 0.5
                has_original_alive = bool(original_alive_bool.any())
                step_pre_squared = 0.0
                step_post_squared = 0.0

                # ---------------- NHÁNH 1: ACTOR PPO-CLIP ----------------
                if train_actor and not actor_halted_in_epoch:
                    # Tính mean/std advantage CHỈ trên phần dữ liệu gốc để tránh sai lệch trọng số do mẫu nhân bản
                    if has_original_alive:
                        stat_advantages = minibatch_advantages[:original_batch_steps][original_alive_bool]
                        advantage_mean = stat_advantages.mean()
                        advantage_std = stat_advantages.std(unbiased=False) + 1e-8
                        normalized_advantages = torch.zeros_like(minibatch_advantages)
                        normalized_advantages[alive_bool] = (
                            minibatch_advantages[alive_bool] - advantage_mean
                        ) / advantage_std
                        if self.config.advantage_clip is not None and float(self.config.advantage_clip) > 0.0:
                            normalized_advantages = normalized_advantages.clamp(
                                -float(self.config.advantage_clip), float(self.config.advantage_clip)
                            )
                    elif has_alive:
                        alive_advantages = minibatch_advantages[alive_bool]
                        normalized_advantages = torch.zeros_like(minibatch_advantages)
                        normalized_advantages[alive_bool] = (
                            alive_advantages - alive_advantages.mean()
                        ) / (alive_advantages.std(unbiased=False) + 1e-8)
                        if self.config.advantage_clip is not None and float(self.config.advantage_clip) > 0.0:
                            normalized_advantages = normalized_advantages.clamp(
                                -float(self.config.advantage_clip), float(self.config.advantage_clip)
                            )
                    else:
                        normalized_advantages = minibatch_advantages

                    batch_size, num_agents = minibatch_obs.shape[:2]
                    obs_flat = minibatch_obs.reshape(batch_size * num_agents, *minibatch_obs.shape[2:])
                    masked_logits_flat, raw_logits_flat, validity_logits_flat, action_masks_flat = (
                        self.model.actor.forward_components(obs_flat)
                    )
                    if not bool(torch.isfinite(masked_logits_flat).all().item()):
                        self.actor_optimizer.zero_grad(set_to_none=True)
                        kl_early_stopped = True
                        actor_halted_in_epoch = True
                    else:
                        minibatch_action_masks = action_masks_flat.reshape(batch_size, num_agents, -1)
                        distribution = torch.distributions.Categorical(logits=masked_logits_flat)
                        actions_flat = minibatch_actions.reshape(batch_size * num_agents)
                        new_log_probs = _safe_log_prob_from_raw(
                            distribution.log_prob(actions_flat).reshape(batch_size, num_agents),
                            self.config.log_prob_epsilon,
                        )
                        entropy = distribution.entropy().reshape(batch_size, num_agents)
                        raw_logits = raw_logits_flat.reshape(batch_size, num_agents, -1)
                        validity_logits = validity_logits_flat.reshape(batch_size, num_agents, -1)

                        # Chặn ratio tối đa (max=10.0) để ngăn bùng nổ loss và gradient
                        max_ratio = float(self.config.max_ppo_ratio)
                        max_log_ratio = math.log(max_ratio)
                        raw_log_ratio = (new_log_probs - minibatch_old_log_probs) * minibatch_alive
                        log_ratio = raw_log_ratio.clamp(-10.0, max_log_ratio)
                        ratio = log_ratio.exp().clamp(max=max_ratio)
                        surrogate_unclipped = ratio * normalized_advantages
                        surrogate_clipped = ratio.clamp(
                            1.0 - self.config.clip_epsilon,
                            1.0 + self.config.clip_epsilon,
                        ) * normalized_advantages
                        policy_loss = -_masked_mean(
                            torch.minimum(surrogate_unclipped, surrogate_clipped), minibatch_alive
                        )
                        entropy_loss = _masked_mean(entropy, minibatch_alive)

                        validity_loss = (
                            compute_balanced_validity_loss(validity_logits, minibatch_action_masks, minibatch_alive)
                            if self.config.validity_loss_coef > 0.0
                            else torch.zeros((), dtype=torch.float32, device=self.device)
                        )
                        if self.config.invalid_mass_loss_coef > 0.0:
                            invalid_mass_loss, invalid_probability_mass = compute_invalid_mass_loss(
                                raw_logits, minibatch_action_masks, minibatch_alive
                            )
                        else:
                            invalid_mass_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                            with torch.no_grad():
                                raw_probabilities = torch.softmax(raw_logits, dim=-1)
                                invalid_mass = (
                                    raw_probabilities * (~minibatch_action_masks).to(dtype=torch.float32)
                                ).sum(dim=-1)
                                invalid_probability_mass = _masked_mean(invalid_mass, minibatch_alive)

                        actor_objective = (
                            policy_loss
                            - self.current_entropy_coef * entropy_loss
                            + self.config.validity_loss_coef * validity_loss
                            + self.config.invalid_mass_loss_coef * invalid_mass_loss
                        )
                        self.actor_optimizer.zero_grad(set_to_none=True)
                        actor_objective.backward()
                        actor_gradients_valid = bool(torch.isfinite(actor_objective).item()) and _parameters_gradients_finite(
                            self._actor_parameters
                        )
                        if not actor_gradients_valid:
                            self.actor_optimizer.zero_grad(set_to_none=True)
                            kl_early_stopped = True
                            actor_halted_in_epoch = True
                        else:
                            actor_grad_pre = float(
                                nn.utils.clip_grad_norm_(
                                    self._actor_parameters, self.config.actor_max_grad_norm
                                ).item()
                            )
                            actor_grad_post = _group_gradient_norm(self._actor_parameters)
                            if not (
                                math.isfinite(actor_grad_pre)
                                and math.isfinite(actor_grad_post)
                                and _parameters_gradients_finite(self._actor_parameters)
                            ):
                                self.actor_optimizer.zero_grad(set_to_none=True)
                                kl_early_stopped = True
                                actor_halted_in_epoch = True
                            else:
                                self.actor_optimizer.step()

                                with torch.no_grad():
                                    elementwise_kl = (ratio - 1.0) - log_ratio
                                    alive_kl = elementwise_kl[alive_bool] if has_alive else elementwise_kl.reshape(-1)
                                    approx_kl = alive_kl.mean()
                                    epoch_kl_samples.append(alive_kl.detach())
                                    clip_fraction = _masked_mean(
                                        ((ratio - 1.0).abs() > self.config.clip_epsilon).float(), minibatch_alive
                                    )
                                    alive_ratios = ratio[alive_bool] if has_alive else ratio.reshape(-1)
                                    ratio_mean_value = float(alive_ratios.mean().item())
                                    ratio_std_value = float(alive_ratios.std(unbiased=False).item())
                                    ratio_max_value = float(alive_ratios.max().item())
                                    valid_action_counts = minibatch_action_masks.sum(dim=-1).to(dtype=torch.float32)
                                    entropy_eligible = (
                                        (minibatch_alive > 0.5) & (valid_action_counts >= 2.0)
                                    ).to(dtype=torch.float32)
                                    normalized_entropy_value = float(
                                        _masked_mean(
                                            entropy / valid_action_counts.clamp(min=2.0).log(), entropy_eligible
                                        ).item()
                                    )

                                kl_value = float(approx_kl.item())
                                clip_value = float(clip_fraction.item())
                                total_actor_objective_loss += float(actor_objective.item())
                                total_policy_loss += float(policy_loss.item())
                                total_entropy += float(entropy_loss.item())
                                total_normalized_entropy += normalized_entropy_value
                                total_validity_loss += float(validity_loss.item())
                                total_invalid_mass_loss += float(invalid_mass_loss.item())
                                total_invalid_probability_mass += float(invalid_probability_mass.item())
                                total_kl += kl_value
                                total_clip_fraction += clip_value
                                total_ratio_mean += ratio_mean_value
                                total_ratio_std += ratio_std_value
                                total_ratio_max += ratio_max_value
                                total_actor_grad_norm += actor_grad_pre
                                step_pre_squared += actor_grad_pre ** 2
                                step_post_squared += actor_grad_post ** 2

                                epoch_clip += clip_value
                                epoch_ratio_mean += ratio_mean_value
                                epoch_ratio_max = max(epoch_ratio_max, ratio_max_value)
                                actor_minibatch_count += 1
                                actor_updates += 1

                # ---------------- NHÁNH 2: UNIFIED OBS+STATE CRITIC ----------------
                if train_critic:
                    normalized_returns = (
                        self.value_normalizer.normalize(minibatch_returns)
                        if self.value_normalizer is not None
                        else minibatch_returns
                    )

                    _team_value, individual_value = self.model.critic(
                        minibatch_obs, minibatch_state_fine, minibatch_state_coarse
                    )
                    critic_loss = _masked_mean(
                        F.smooth_l1_loss(individual_value, normalized_returns, reduction="none"),
                        minibatch_alive,
                    )

                    self.critic_optimizer.zero_grad(set_to_none=True)
                    (self.config.value_loss_coef * critic_loss).backward()
                    critic_gradients_valid = bool(torch.isfinite(critic_loss).item()) and _parameters_gradients_finite(
                        self._critic_parameters
                    )
                    if not critic_gradients_valid:
                        self.critic_optimizer.zero_grad(set_to_none=True)
                    else:
                        critic_grad_pre = float(
                            nn.utils.clip_grad_norm_(self._critic_parameters, self.config.critic_max_grad_norm).item()
                        )
                        critic_grad_post = _group_gradient_norm(self._critic_parameters)
                        if not (
                            math.isfinite(critic_grad_pre)
                            and math.isfinite(critic_grad_post)
                            and _parameters_gradients_finite(self._critic_parameters)
                        ):
                            self.critic_optimizer.zero_grad(set_to_none=True)
                        else:
                            self.critic_optimizer.step()

                            total_critic_loss += float(critic_loss.item())
                            total_critic_grad_norm += critic_grad_pre
                            step_pre_squared += critic_grad_pre ** 2
                            step_post_squared += critic_grad_post ** 2
                            critic_updates += 1

                step_grad_pre = step_pre_squared ** 0.5
                step_grad_post = step_post_squared ** 0.5
                total_grad_norm_pre_clip += step_grad_pre
                total_grad_norm_post_clip += step_grad_post
                epoch_grad_pre += step_grad_pre
                epoch_grad_post += step_grad_post
                epoch_minibatch_count += 1
                combined_updates += 1

            if train_actor and actor_minibatch_count > 0:
                all_epoch_kl = torch.cat(epoch_kl_samples, dim=0)
                if all_epoch_kl.numel() <= 16_000_000:
                    quantile_values = torch.quantile(
                        all_epoch_kl,
                        torch.tensor([0.50, 0.90], dtype=all_epoch_kl.dtype, device=all_epoch_kl.device),
                    )
                    median_epoch_kl = float(quantile_values[0].item())
                    p90_epoch_kl = float(quantile_values[1].item())
                else:
                    sample_count = int(all_epoch_kl.numel())
                    median_epoch_kl = float(all_epoch_kl.kthvalue(max(1, (sample_count + 1) // 2)).values.item())
                    p90_epoch_kl = float(all_epoch_kl.kthvalue(max(1, int(0.90 * sample_count))).values.item())
                mean_epoch_kl = float(all_epoch_kl.mean().item())
                epoch_approx_kl_list.append(mean_epoch_kl)
                epoch_approx_kl_median_list.append(median_epoch_kl)
                epoch_approx_kl_p90_list.append(p90_epoch_kl)
                total_kl_median += median_epoch_kl
                total_kl_p90 += p90_epoch_kl
                epoch_clip_fraction_list.append(epoch_clip / actor_minibatch_count)
                epoch_ratio_mean_list.append(epoch_ratio_mean / actor_minibatch_count)
                epoch_ratio_max_list.append(epoch_ratio_max)
                if self.config.target_kl is not None:
                    # Luật cứng kết hợp luật mềm có trọng số cấu hình qua MAPPOConfig
                    p90_limit = float(self.config.kl_p90_hard_limit)
                    mean_limit = float(self.config.kl_mean_hard_limit)
                    median_limit = float(self.config.kl_median_hard_limit)
                    hard_kl_triggered = (
                        (p90_epoch_kl > p90_limit)
                        or (mean_epoch_kl > mean_limit)
                        or (median_epoch_kl > median_limit)
                    )
                    soft_kl_score = (
                        float(self.config.kl_soft_mean_weight) * (mean_epoch_kl / mean_limit)
                        + float(self.config.kl_soft_median_weight) * (median_epoch_kl / median_limit)
                        + float(self.config.kl_soft_p90_weight) * (p90_epoch_kl / p90_limit)
                    )
                    if hard_kl_triggered or (soft_kl_score > float(self.config.kl_soft_combined_threshold)):
                        kl_early_stopped = True
            if epoch_minibatch_count > 0:
                epoch_grad_norm_pre_clip_list.append(epoch_grad_pre / epoch_minibatch_count)
                epoch_grad_norm_post_clip_list.append(epoch_grad_post / epoch_minibatch_count)

        # Reset chu kỳ Fast-then-Slow ngay khi KL early stop kích hoạt
        if kl_early_stopped:
            self._fast_slow_step = 0
        elif epochs_run > 0:
            self._fast_slow_step += 1

        with torch.no_grad():
            update_to_weight_actor = _compute_update_to_weight_ratio(
                initial_actor_weights, self._actor_parameters
            )
            update_to_weight_critic = _compute_update_to_weight_ratio(
                initial_critic_weights, self._critic_parameters
            )
            update_to_weight_ratio = _compute_update_to_weight_ratio(
                initial_actor_weights + initial_critic_weights,
                self._actor_parameters + self._critic_parameters,
            )

        actor_denominator = max(1, actor_updates)
        critic_denominator = max(1, critic_updates)
        combined_denominator = max(1, combined_updates)
        mean_actor_objective = total_actor_objective_loss / actor_denominator
        mean_critic_loss = total_critic_loss / critic_denominator
        mean_total_loss = (
            mean_actor_objective + self.config.value_loss_coef * mean_critic_loss
            if combined_updates > 0
            else 0.0
        )
        return {
            "loss": mean_total_loss,
            "actor_loss": total_policy_loss / actor_denominator,
            "critic_loss": mean_critic_loss,
            "entropy": total_entropy / actor_denominator,
            "normalized_entropy": total_normalized_entropy / actor_denominator,
            "validity_loss": total_validity_loss / actor_denominator,
            "invalid_mass_loss": total_invalid_mass_loss / actor_denominator,
            "invalid_probability_mass": total_invalid_probability_mass / actor_denominator,
            "approx_kl": total_kl / actor_denominator,
            "approx_kl_median": total_kl_median / max(1, len(epoch_approx_kl_median_list)),
            "approx_kl_p90": total_kl_p90 / max(1, len(epoch_approx_kl_p90_list)),
            "clip_fraction": total_clip_fraction / actor_denominator,
            "ratio_mean": total_ratio_mean / actor_denominator,
            "ratio_std": total_ratio_std / actor_denominator,
            "ratio_max": total_ratio_max / actor_denominator,
            "grad_norm": total_grad_norm_pre_clip / combined_denominator,
            "grad_norm_pre_clip": total_grad_norm_pre_clip / combined_denominator,
            "grad_norm_post_clip": total_grad_norm_post_clip / combined_denominator,
            "grad_norm_actor": total_actor_grad_norm / actor_denominator,
            "grad_norm_critic": total_critic_grad_norm / critic_denominator,
            "epochs_run": epochs_run,
            "actor_epochs_run": actor_epochs_run,
            "critic_epochs_run": critic_epochs_run,
            "kl_early_stopped": kl_early_stopped,
            "fast_slow_phase": fast_slow_phase,
            "explained_variance": explained_variance,
            "target_return_mean": target_return_mean,
            "target_return_std": target_return_std,
            "target_return_min": target_return_min,
            "target_return_max": target_return_max,
            "gae_advantage_mean": gae_advantage_mean,
            "gae_advantage_std": gae_advantage_std,
            "gae_advantage_abs_mean": gae_advantage_abs_mean,
            "gae_advantage_clip_fraction": gae_advantage_clip_fraction,
            "value_calibration_bias": float(calibration["bias"]),
            "value_calibration_mae": float(calibration["mae"]),
            "value_calibration_slope": float(calibration["slope"]),
            "value_calibration_intercept": float(calibration["intercept"]),
            "value_calibration_bins": calibration["bins"],
            "update_to_weight_ratio": update_to_weight_ratio,
            "update_to_weight_actor": update_to_weight_actor,
            "update_to_weight_critic": update_to_weight_critic,
            "epoch_approx_kl": epoch_approx_kl_list,
            "epoch_approx_kl_median": epoch_approx_kl_median_list,
            "epoch_approx_kl_p90": epoch_approx_kl_p90_list,
            "epoch_clip_fraction": epoch_clip_fraction_list,
            "epoch_ratio_mean": epoch_ratio_mean_list,
            "epoch_ratio_max": epoch_ratio_max_list,
            "epoch_grad_norm_pre_clip": epoch_grad_norm_pre_clip_list,
            "epoch_grad_norm_post_clip": epoch_grad_norm_post_clip_list,
            "move_percentage": move_percentage,
            "stay_percentage": stay_percentage,
            "attack_percentage": attack_percentage,
            "learning_rate": float(self.current_learning_rate),
            "critic_learning_rate": float(self.current_critic_learning_rate),
            "entropy_coef": float(self.current_entropy_coef),
        }
