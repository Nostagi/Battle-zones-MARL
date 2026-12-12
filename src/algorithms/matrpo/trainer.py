"""`MATRPOTrainer`, Conjugate Gradient, Fisher-Vector Product, Backtracking Line Search và `RunningRewardScaler`/`RunningValueNorm`."""

from __future__ import annotations

import math
import time

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algorithms.matrpo.config import MATRPOConfig
from src.algorithms.matrpo.net import ACTION_MASK_VALUE, NUM_ACTIONS, MATRPOModel, move_hwc_to_chw
from src.common.buffers.rollout_buffer import RolloutBuffer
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
    """Theo dõi mean và variance trực tuyến (Welford parallel update)."""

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
        m_two = (
            self.variance * self.count
            + batch_variance * batch_count
            + delta.square() * (self.count * batch_count / total_count)
        )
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
        alive_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones_tensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        self.discounted_returns = self.discounted_returns * self.gamma * (1.0 - dones_tensor) + rewards_tensor
        if alive_masks is not None:
            alive_bool = torch.as_tensor(alive_masks, dtype=torch.float32, device=self.device) > 0.5
            valid_samples = self.discounted_returns[alive_bool]
        else:
            valid_samples = self.discounted_returns.reshape(-1)
        self.running_mean_std.update(valid_samples)
        std = self.running_mean_std.variance.sqrt().clamp(min=1e-4)
        scaled = (rewards_tensor / std) * self.reward_scale
        if self.clip_value > 0.0:
            scaled = scaled.clamp(-self.clip_value, self.clip_value)
        self.discounted_returns = self.discounted_returns * (1.0 - dones_tensor)
        return scaled


class RunningValueNorm:
    """Chuẩn hóa Value Target theo thống kê chạy EMA."""

    def __init__(self, epsilon: float = 1e-5, momentum: float = 0.05, device: torch.device = DEVICE):
        self.device = torch.device(device)
        self.epsilon = float(epsilon)
        self.momentum = float(momentum)
        self._initialized = False
        self.mean = torch.zeros((), dtype=torch.float32, device=self.device)
        self.variance = torch.ones((), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        flat = values.detach().float().reshape(-1)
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
    for parameter in parameters:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return False
    return True


def _safe_log_prob_from_raw(raw_log_prob: torch.Tensor, epsilon: float) -> torch.Tensor:
    eps_value = float(epsilon)
    if eps_value <= 0.0:
        return raw_log_prob
    return torch.logaddexp(raw_log_prob, torch.full_like(raw_log_prob, math.log(eps_value)))


def _cosine_warm_restart_factor(
    progress: float,
    initial_fraction: float,
    multiplier: float,
    num_cycles: int = 3,
) -> float:
    """Cosine Annealing có Warm Restarts trong `num_cycles` chu kỳ, hết chu kỳ cuối giữ `0.0`."""
    elapsed = min(1.0, max(0.0, float(progress)))
    period = max(1e-6, float(initial_fraction))
    step_multiplier = max(1.0, float(multiplier))
    cycles = max(1, int(num_cycles))
    for _ in range(cycles):
        if elapsed < period - 1e-12:
            cycle_progress = min(1.0, max(0.0, elapsed / max(1e-8, period)))
            return 0.5 * (1.0 + math.cos(math.pi * cycle_progress))
        elapsed -= period
        period *= step_multiplier
    return 0.0


def _flatten_parameters(parameters: list[nn.Parameter]) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


@torch.no_grad()
def _assign_flat_parameters(parameters: list[nn.Parameter], flat_vector: torch.Tensor) -> None:
    offset = 0
    for parameter in parameters:
        num_elements = parameter.numel()
        parameter.copy_(flat_vector[offset : offset + num_elements].view_as(parameter))
        offset += num_elements


def _flatten_gradients(gradients: tuple[torch.Tensor | None, ...], parameters: list[nn.Parameter]) -> torch.Tensor:
    parts = [
        (gradient.reshape(-1) if gradient is not None else torch.zeros_like(parameter).reshape(-1))
        for gradient, parameter in zip(gradients, parameters)
    ]
    return torch.cat(parts)


def conjugate_gradient(
    fvp_fn,
    target_gradient: torch.Tensor,
    max_iterations: int = 10,
    residual_tolerance: float = 1e-10,
) -> tuple[torch.Tensor, int, float]:
    """Giải gần đúng $F x = g$ bằng Conjugate Gradient với ngưỡng dừng tương đối theo `||g||^2`."""
    x = torch.zeros_like(target_gradient)
    residual = target_gradient.clone()
    direction = residual.clone()
    residual_norm_sq = torch.dot(residual, residual)
    initial_norm_sq = float(residual_norm_sq.item())
    stop_threshold = float(residual_tolerance) * max(initial_norm_sq, 1e-30)
    iterations_used = 0

    for _ in range(max(1, int(max_iterations))):
        if float(residual_norm_sq.item()) <= stop_threshold:
            break
        z = fvp_fn(direction)
        curvature = torch.dot(direction, z)
        if (not bool(torch.isfinite(curvature).item())) or float(curvature.item()) <= 1e-20:
            break
        alpha = residual_norm_sq / curvature
        x = x + alpha * direction
        residual = residual - alpha * z
        new_residual_norm_sq = torch.dot(residual, residual)
        if not bool(torch.isfinite(new_residual_norm_sq).item()):
            break
        iterations_used += 1
        if float(new_residual_norm_sq.item()) <= stop_threshold:
            residual_norm_sq = new_residual_norm_sq
            break
        beta = new_residual_norm_sq / residual_norm_sq.clamp(min=1e-30)
        direction = residual + beta * direction
        residual_norm_sq = new_residual_norm_sq

    return x, iterations_used, float(residual_norm_sq.clamp(min=0.0).sqrt().item())


def compute_balanced_validity_loss(
    validity_logits: torch.Tensor,
    action_masks: torch.Tensor,
    alive_masks: torch.Tensor,
) -> torch.Tensor:
    """Multi-label balanced BCE per-sample trên 21 candidate actions."""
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
    per_sample = (positive_loss * has_positive + negative_loss * has_negative) / (has_positive + has_negative).clamp(min=1.0)
    return _masked_mean(per_sample, alive_masks)


def compute_invalid_mass_loss(
    raw_logits: torch.Tensor,
    action_masks: torch.Tensor,
    alive_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`-log(P_valid + eps)` trên `raw_logits` để đẩy xác suất ra khỏi hành động vô hiệu."""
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


def _categorical_kl_exact(
    old_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    action_masks: torch.Tensor,
    clamp_zero: bool = True,
) -> torch.Tensor:
    """Tính $D_{KL}(\\pi_{\\text{old}} \\parallel \\pi_{\\text{new}})$ trên các action hợp lệ (không clamp khi tính FVP để tránh triệt tiêu gradient tại `KL=0`)."""
    valid = action_masks > 0.5
    safe_old_lp = torch.where(valid, old_log_probs, torch.zeros_like(old_log_probs))
    safe_new_lp = torch.where(valid, new_log_probs, torch.zeros_like(new_log_probs))
    safe_old_p = torch.where(valid, old_probs, torch.zeros_like(old_probs))
    kl = (safe_old_p * (safe_old_lp - safe_new_lp)).sum(dim=-1)
    return kl.clamp(min=0.0) if clamp_zero else kl


def _compute_value_calibration(
    values: torch.Tensor,
    returns: torch.Tensor,
    num_bins: int = 10,
) -> dict[str, object]:
    if values.numel() == 0:
        return {"bias": 0.0, "mae": 0.0, "slope": 0.0, "intercept": 0.0, "bins": {"predicted": [], "target": [], "target_std": [], "count": []}}
    flat_values = values.detach().float().reshape(-1)
    flat_returns = returns.detach().float().reshape(-1)
    mean_values = flat_values.mean()
    mean_returns = flat_returns.mean()
    bias = float((mean_values - mean_returns).item())
    mae = float((flat_values - flat_returns).abs().mean().item())
    centered_values = flat_values - mean_values
    variance_values = centered_values.square().mean()
    slope = float(((centered_values * (flat_returns - mean_returns)).mean() / (variance_values + 1e-8)).item())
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
        "bins": {"predicted": predicted_bins, "target": target_bins, "target_std": target_std_bins, "count": count_bins},
    }


class MATRPOTrainer:
    """Quản lý rollout và tối ưu MATRPO (Trust Region Policy via CG + Line Search & Centralized Q-Critic)."""

    def __init__(self, model: MATRPOModel, config: MATRPOConfig, device: torch.device = DEVICE):
        self.model = model.to(device)
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda":
            self.model.optimize_for_training()

        self.current_critic_learning_rate = float(config.critic_learning_rate_start)
        self.current_entropy_coef = float(config.entropy_coef_start)
        self.value_normalizer = RunningValueNorm(device=self.device) if config.use_value_norm else None

        self._horizontal_flip_action_map = _build_horizontal_flip_action_map(self.device)
        self._vertical_flip_action_map = _build_vertical_flip_action_map(self.device)

        parameter_groups_map = self.model.parameter_groups()
        all_trainable = [p for p in self.model.parameters() if p.requires_grad]
        grouped = (
            parameter_groups_map["actor_policy"]
            + parameter_groups_map["validity_predictor"]
            + parameter_groups_map["state_critic"]
            + parameter_groups_map["obs_critic"]
        )
        if len(grouped) != len(all_trainable) or len({p.data_ptr() for p in grouped}) != len(all_trainable):
            raise AssertionError("Phát hiện tham số trùng lặp hoặc bỏ sót khi chia nhóm MATRPO.")

        self._parameter_groups_map = parameter_groups_map
        self._actor_policy_parameters = list(parameter_groups_map["actor_policy"])
        self._validity_parameters = list(parameter_groups_map["validity_predictor"])
        self._critic_parameters = list(parameter_groups_map["state_critic"]) + list(parameter_groups_map["obs_critic"])

        self.validity_optimizer = torch.optim.Adam(
            self._validity_parameters, lr=float(config.validity_learning_rate), eps=1e-5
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
        critic_start = float(self.config.critic_learning_rate_start)
        critic_end = float(self.config.critic_learning_rate_end)
        self.current_critic_learning_rate = critic_end + (critic_start - critic_end) * cosine_factor
        for group in self.critic_optimizer.param_groups:
            group["lr"] = self.current_critic_learning_rate

        entropy_ratio = min(1.0, max(0.0, float(progress)) / max(1e-8, float(self.config.schedule_fraction)))
        self.current_entropy_coef = float(self.config.entropy_coef_start) + (
            float(self.config.entropy_coef_end) - float(self.config.entropy_coef_start)
        ) * entropy_ratio

    def combine_values(self, team_value: torch.Tensor, individual_value: torch.Tensor) -> torch.Tensor:
        return individual_value

    @torch.no_grad()
    def act_and_value(
        self,
        obs_hwc_batch,
        state_fine_hwc_batch,
        state_coarse_hwc_batch=None,
        deterministic: bool | torch.Tensor = False,
    ):
        """Suy luận hành động và counterfactual baseline $V^\\pi = \\sum_a \\pi(a|o) Q(s,o,a)$ cho RolloutBuffer."""
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))
        state_fine_chw = move_hwc_to_chw(torch.as_tensor(state_fine_hwc_batch, dtype=torch.float32, device=self.device))
        state_coarse_chw = (
            move_hwc_to_chw(torch.as_tensor(state_coarse_hwc_batch, dtype=torch.float32, device=self.device))
            if state_coarse_hwc_batch is not None
            else None
        )
        actions, raw_log_probs, team_val_n, ind_val_n, action_masks = self.model.act_and_value(
            obs_chw, state_fine_chw, state_coarse_chw, deterministic=deterministic
        )
        log_probs = _safe_log_prob_from_raw(raw_log_probs, self.config.log_prob_epsilon)
        if self.value_normalizer is not None:
            team_val_real = self.value_normalizer.denormalize(team_val_n)
            ind_val_real = self.value_normalizer.denormalize(ind_val_n)
        else:
            team_val_real = team_val_n
            ind_val_real = ind_val_n
        return (
            obs_chw,
            state_fine_chw,
            state_coarse_chw,
            actions,
            log_probs,
            {"team": team_val_real, "individual": ind_val_real, "merged": ind_val_real},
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
        self.model.eval()
        obs_chw = move_hwc_to_chw(torch.as_tensor(obs_hwc_batch, dtype=torch.float32, device=self.device))
        state_fine_chw = move_hwc_to_chw(torch.as_tensor(state_fine_hwc_batch, dtype=torch.float32, device=self.device))
        state_coarse_chw = (
            move_hwc_to_chw(torch.as_tensor(state_coarse_hwc_batch, dtype=torch.float32, device=self.device))
            if state_coarse_hwc_batch is not None
            else None
        )
        alive_masks = torch.as_tensor(alive_masks_batch, dtype=torch.float32, device=self.device)
        team_val, ind_val = self.model.get_values(obs_chw, state_fine_chw, state_coarse_chw)
        combined_norm = self.combine_values(team_val, ind_val)
        combined = self.value_normalizer.denormalize(combined_norm) if self.value_normalizer is not None else combined_norm
        return combined * alive_masks

    def _evaluate_actor_chunks(
        self,
        obs_all: torch.Tensor,
        actions_all: torch.Tensor,
        old_sampled_lp_all: torch.Tensor,
        old_probs_all: torch.Tensor,
        old_log_probs_all: torch.Tensor,
        advantages_all: torch.Tensor,
        alive_all: torch.Tensor,
        compute_grad: bool = False,
    ) -> tuple[float, float, float, float, float, float, float, torch.Tensor | None]:
        """Đánh giá surrogate objective + KL chính xác trên toàn rollout theo chunk (tùy chọn lấy policy gradient)."""
        total_steps = int(obs_all.shape[0])
        chunk_steps = max(1, int(self.config.minibatch_steps))
        total_alive = float(alive_all.sum().clamp(min=1.0).item())
        max_log_ratio = math.log(max(1.0, float(self.config.max_importance_ratio)))
        log_action_count = math.log(float(NUM_ACTIONS))

        grad_accum = torch.zeros(sum(p.numel() for p in self._actor_policy_parameters), dtype=torch.float32, device=self.device) if compute_grad else None
        total_objective = 0.0
        total_entropy = 0.0
        total_invalid_mass = 0.0
        total_invalid_loss = 0.0
        kl_chunks: list[torch.Tensor] = []

        context = torch.enable_grad() if compute_grad else torch.no_grad()
        with context:
            for start in range(0, total_steps, chunk_steps):
                end = min(total_steps, start + chunk_steps)
                obs_c = obs_all[start:end].to(self.device)
                act_c = actions_all[start:end].to(self.device)
                old_lp_c = old_sampled_lp_all[start:end].to(self.device)
                old_probs_c = old_probs_all[start:end].to(self.device)
                old_all_lp_c = old_log_probs_all[start:end].to(self.device)
                adv_c = advantages_all[start:end].to(self.device)
                alive_c = alive_all[start:end].to(self.device)
                weight = float(alive_c.sum().item()) / total_alive
                if weight <= 0.0:
                    continue

                masked_logits, raw_logits, _, eff_mask = self.model.evaluate_policy(obs_c)
                if not bool(torch.isfinite(masked_logits).all().item()):
                    return float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0, None

                log_probs_all = torch.log_softmax(masked_logits, dim=-1)
                probs_all = log_probs_all.exp()
                raw_taken_lp = log_probs_all.gather(-1, act_c.unsqueeze(-1)).squeeze(-1)
                new_lp_safe = _safe_log_prob_from_raw(raw_taken_lp, self.config.log_prob_epsilon)
                log_ratio = (new_lp_safe - old_lp_c).clamp(-max_log_ratio, max_log_ratio)
                ratio = log_ratio.exp()

                surrogate_per_agent = ratio * adv_c
                entropy_terms = torch.where(eff_mask > 0.5, probs_all * log_probs_all, torch.zeros_like(probs_all))
                entropy_per_agent = -entropy_terms.sum(dim=-1)
                inv_mass_loss, inv_mass = compute_invalid_mass_loss(raw_logits, eff_mask, alive_c)

                chunk_obj = (
                    _masked_mean(surrogate_per_agent + self.current_entropy_coef * entropy_per_agent, alive_c)
                    - float(self.config.invalid_mass_loss_coef) * inv_mass_loss
                )
                total_objective += weight * float(chunk_obj.item())
                total_entropy += weight * float(_masked_mean(entropy_per_agent, alive_c).item())
                total_invalid_mass += weight * float(inv_mass.item())
                total_invalid_loss += weight * float(inv_mass_loss.item())

                with torch.no_grad():
                    kl_agent = _categorical_kl_exact(old_probs_c, old_all_lp_c, log_probs_all, eff_mask)
                    alive_bool = alive_c > 0.5
                    if bool(alive_bool.any()):
                        kl_chunks.append(kl_agent[alive_bool].detach())

                if compute_grad and grad_accum is not None:
                    grads = torch.autograd.grad(weight * chunk_obj, self._actor_policy_parameters, allow_unused=True)
                    grad_accum = grad_accum + _flatten_gradients(grads, self._actor_policy_parameters)

        if not kl_chunks:
            return total_objective, 0.0, 0.0, 0.0, total_entropy, total_entropy / log_action_count, total_invalid_mass, grad_accum
        all_kl = torch.cat(kl_chunks, dim=0)
        kl_mean = float(all_kl.mean().item())
        if all_kl.numel() <= 16_000_000:
            q_vals = torch.quantile(all_kl, torch.tensor([0.50, 0.90], dtype=all_kl.dtype, device=all_kl.device))
            kl_median = float(q_vals[0].item())
            kl_p90 = float(q_vals[1].item())
        else:
            count = int(all_kl.numel())
            kl_median = float(all_kl.kthvalue(max(1, (count + 1) // 2)).values.item())
            kl_p90 = float(all_kl.kthvalue(max(1, int(0.90 * count))).values.item())
        return (
            total_objective,
            kl_mean,
            kl_median,
            kl_p90,
            total_entropy,
            total_entropy / log_action_count,
            total_invalid_mass,
            grad_accum,
        )

    def _build_fvp_function(
        self,
        obs_sub: torch.Tensor,
        alive_sub: torch.Tensor,
    ):
        """Tạo hàm Fisher-Vector Product $F v + \\lambda_{\\text{damp}} v$ cộng dồn theo chunk để tiết kiệm VRAM."""
        chunk_steps = max(1, int(self.config.fvp_chunk_steps))
        total_sub = int(obs_sub.shape[0])
        total_alive = float(alive_sub.sum().clamp(min=1.0).item())
        damping = float(self.config.cg_damping)
        policy_params = self._actor_policy_parameters

        def fvp_fn(vector: torch.Tensor) -> torch.Tensor:
            vec_detached = vector.detach()
            accum = torch.zeros_like(vec_detached)
            for start in range(0, total_sub, chunk_steps):
                end = min(total_sub, start + chunk_steps)
                obs_c = obs_sub[start:end].to(self.device)
                alive_c = alive_sub[start:end].to(self.device)
                chunk_alive = float(alive_c.sum().item())
                if chunk_alive <= 0.0:
                    continue
                weight = chunk_alive / total_alive
                masked_logits, _, _, eff_mask = self.model.evaluate_policy(obs_c)
                new_log_probs = torch.log_softmax(masked_logits, dim=-1)
                ref_probs = new_log_probs.detach().exp()
                ref_log_probs = new_log_probs.detach()
                # KL(sg(pi_old) || pi_theta) KHÔNG clamp(min=0.0) vì tại theta_old KL==0 sẽ làm clamp_backward triệt tiêu đạo hàm!
                kl_chunk = _masked_mean(
                    _categorical_kl_exact(ref_probs, ref_log_probs, new_log_probs, eff_mask, clamp_zero=False),
                    alive_c,
                )
                first_grads = torch.autograd.grad(kl_chunk, policy_params, create_graph=True, allow_unused=True)
                flat_first = _flatten_gradients(first_grads, policy_params)
                grad_dot_vec = torch.dot(flat_first, vec_detached)
                second_grads = torch.autograd.grad(grad_dot_vec, policy_params, allow_unused=True)
                accum = accum + weight * _flatten_gradients(second_grads, policy_params).detach()
            return accum + damping * vec_detached

        return fvp_fn

    def _augment_critic_minibatch(
        self,
        obs: torch.Tensor,
        state_fine: torch.Tensor,
        state_coarse: torch.Tensor | None,
        actions: torch.Tensor,
        returns: torch.Tensor,
        alive: torch.Tensor,
        apply_augmentation: bool,
    ):
        batch_steps = obs.shape[0]
        sample_ratio = float(self.config.flip_augmentation_sample_ratio)
        use_h = apply_augmentation and bool(self.config.use_horizontal_flip_augmentation) and sample_ratio > 0.0
        use_v = apply_augmentation and bool(self.config.use_vertical_flip_augmentation) and sample_ratio > 0.0
        if not use_h and not use_v:
            return obs, state_fine, state_coarse, actions, returns, alive
        sample_count = min(batch_steps, max(1, int(round(batch_steps * sample_ratio))))
        perm = torch.randperm(batch_steps, device=self.device)
        specs = []
        if use_h and use_v:
            v_idx = perm[sample_count : 2 * sample_count] if 2 * sample_count <= batch_steps else torch.randperm(batch_steps, device=self.device)[:sample_count]
            specs = [(-1, self._horizontal_flip_action_map, perm[:sample_count]), (-2, self._vertical_flip_action_map, v_idx)]
        elif use_h:
            specs = [(-1, self._horizontal_flip_action_map, perm[:sample_count])]
        else:
            specs = [(-2, self._vertical_flip_action_map, perm[:sample_count])]

        obs_parts = [obs]
        sf_parts = [state_fine]
        sc_parts = [state_coarse] if state_coarse is not None else []
        act_parts = [actions]
        ret_parts = [returns]
        alive_parts = [alive]
        for flip_dim, action_map, idx in specs:
            if idx.numel() == 0:
                continue
            obs_parts.append(obs[idx].flip(flip_dim))
            sf_parts.append(state_fine[idx].flip(flip_dim))
            if state_coarse is not None:
                sc_parts.append(state_coarse[idx].flip(flip_dim))
            act_parts.append(action_map[actions[idx]])
            ret_parts.append(returns[idx])
            alive_parts.append(alive[idx])
        return (
            torch.cat(obs_parts, dim=0),
            torch.cat(sf_parts, dim=0),
            torch.cat(sc_parts, dim=0) if state_coarse is not None else None,
            torch.cat(act_parts, dim=0),
            torch.cat(ret_parts, dim=0),
            torch.cat(alive_parts, dim=0),
        )

    def update(
        self,
        buffer: RolloutBuffer,
        progress: float = 0.0,
        deadline: float | None = None,
    ) -> dict[str, object]:
        self._apply_schedule(progress)
        self.model.train()

        filled_steps = buffer.step
        explained_variance = 0.0
        target_return_mean = target_return_std = target_return_min = target_return_max = 0.0
        gae_advantage_mean = gae_advantage_std = gae_advantage_abs_mean = 0.0
        move_percentage = stay_percentage = attack_percentage = 0.0
        calibration = _compute_value_calibration(torch.empty(0), torch.empty(0))

        if filled_steps == 0:
            return {
                "loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0, "validity_loss": 0.0,
                "invalid_mass_loss": 0.0, "invalid_probability_mass": 0.0, "entropy": 0.0,
                "normalized_entropy": 0.0, "surrogate_improvement": 0.0, "expected_improvement": 0.0,
                "kl_after_step": 0.0, "kl_median": 0.0, "kl_p90": 0.0,
                "cg_iterations_used": 0, "cg_residual_norm": 0.0,
                "line_search_backtracks": 0, "line_search_step_fraction": 0.0, "line_search_accepted": False,
                "q_value_mean": 0.0, "q_value_std": 0.0, "explained_variance": 0.0,
                "grad_norm_critic_pre_clip": 0.0, "grad_norm_critic_post_clip": 0.0,
                "critic_learning_rate": float(self.current_critic_learning_rate),
                "entropy_coef": float(self.current_entropy_coef),
                "move_pct": 0.0, "stay_pct": 0.0, "attack_pct": 0.0,
                "target_return_mean": 0.0, "target_return_std": 0.0,
                "target_return_min": 0.0, "target_return_max": 0.0,
                "gae_advantage_mean": 0.0, "gae_advantage_std": 0.0, "gae_advantage_abs_mean": 0.0,
                "value_calibration": calibration,
            }

        with torch.no_grad():
            valid_mask = buffer.masks[:filled_steps] > 0.5
            has_valid = bool(valid_mask.any())
            if has_valid:
                valid_returns = buffer.returns[:filled_steps][valid_mask]
                # Cập nhật RunningValueNorm đúng 1 lần duy nhất mỗi iteration trên returns gốc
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
                calibration = _compute_value_calibration(valid_values, valid_returns)

                valid_actions = buffer.actions[:filled_steps][valid_mask]
                stay_idx = int(self.model.action_masker.stay_action_index)
                n_move = int(self.model.action_masker.num_move_actions)
                is_stay = valid_actions == stay_idx
                is_attack = valid_actions >= n_move
                is_move = (~is_stay) & (~is_attack)
                stay_percentage = float(is_stay.float().mean().item() * 100.0)
                attack_percentage = float(is_attack.float().mean().item() * 100.0)
                move_percentage = float(is_move.float().mean().item() * 100.0)

        # ---------------- PHA 1: CHUẨN BỊ BATCH GỐC + COUNTERFACTUAL Q-ADVANTAGE ----------------
        total_steps = filled_steps * buffer.num_envs
        num_agents = buffer.num_agents
        obs_all = buffer.obs[:filled_steps].reshape(total_steps, num_agents, *buffer.obs_shape)
        sf_all = buffer.state[:filled_steps].reshape(total_steps, *buffer.state_shape)
        sc_all = (
            buffer.state_coarse[:filled_steps].reshape(total_steps, *buffer.state_coarse_shape)
            if buffer.state_coarse is not None
            else None
        )
        actions_all = buffer.actions[:filled_steps].reshape(total_steps, num_agents)
        old_sampled_lp_all = buffer.log_probs[:filled_steps].reshape(total_steps, num_agents)
        gae_adv_all = buffer.advantages[:filled_steps].reshape(total_steps, num_agents)
        alive_all = buffer.masks[:filled_steps].reshape(total_steps, num_agents)

        old_probs_all = torch.empty((total_steps, num_agents, NUM_ACTIONS), dtype=torch.float32, device=buffer.device)
        old_all_lp_all = torch.empty((total_steps, num_agents, NUM_ACTIONS), dtype=torch.float32, device=buffer.device)
        q_taken_all = torch.empty((total_steps, num_agents), dtype=torch.float32, device=buffer.device)
        v_expected_all = torch.empty((total_steps, num_agents), dtype=torch.float32, device=buffer.device)

        chunk_steps = max(1, int(self.config.minibatch_steps))
        self.model.eval()
        with torch.no_grad():
            for start in range(0, total_steps, chunk_steps):
                end = min(total_steps, start + chunk_steps)
                obs_c = obs_all[start:end].to(self.device)
                sf_c = sf_all[start:end].to(self.device)
                sc_c = sc_all[start:end].to(self.device) if sc_all is not None else None
                act_c = actions_all[start:end].to(self.device)

                masked_logits, _, _, _ = self.model.evaluate_policy(obs_c)
                all_lp = torch.log_softmax(masked_logits, dim=-1)
                all_probs = all_lp.exp()
                q_norm = self.model.get_q_values(obs_c, sf_c, sc_c)
                q_real = self.value_normalizer.denormalize(q_norm) if self.value_normalizer is not None else q_norm
                q_taken = q_real.gather(-1, act_c.unsqueeze(-1)).squeeze(-1)
                v_exp = (all_probs * q_real).sum(dim=-1)

                old_probs_all[start:end] = all_probs.to(buffer.device)
                old_all_lp_all[start:end] = all_lp.to(buffer.device)
                q_taken_all[start:end] = q_taken.to(buffer.device)
                v_expected_all[start:end] = v_exp.to(buffer.device)

        alive_bool_all = alive_all > 0.5
        q_adv_all = q_taken_all - v_expected_all
        blend = float(self.config.q_advantage_blend)
        combined_adv_all = (1.0 - blend) * gae_adv_all + blend * q_adv_all
        norm_adv_all = torch.zeros_like(combined_adv_all)
        if bool(alive_bool_all.any()):
            valid_combined = combined_adv_all[alive_bool_all]
            norm_adv_all[alive_bool_all] = (valid_combined - valid_combined.mean()) / (
                valid_combined.std(unbiased=False) + 1e-8
            )
            if self.config.advantage_clip is not None and float(self.config.advantage_clip) > 0.0:
                norm_adv_all = norm_adv_all.clamp(-float(self.config.advantage_clip), float(self.config.advantage_clip))
            valid_q = q_taken_all[alive_bool_all]
            q_value_mean = float(valid_q.mean().item())
            q_value_std = float(valid_q.std(unbiased=False).item())
        else:
            q_value_mean = q_value_std = 0.0

        # ---------------- PHA 2: TRUST REGION ACTOR (CONJUGATE GRADIENT + BACKTRACKING LINE SEARCH) ----------------
        self.model.train()
        old_objective, _, _, _, entropy_now, norm_entropy_now, inv_mass_now, policy_gradient = self._evaluate_actor_chunks(
            obs_all, actions_all, old_sampled_lp_all, old_probs_all, old_all_lp_all, norm_adv_all, alive_all, compute_grad=True
        )

        surrogate_improvement = expected_improvement = 0.0
        kl_after_step = kl_median = kl_p90 = 0.0
        cg_iterations_used = line_search_backtracks = 0
        cg_residual_norm = 0.0
        line_search_step_fraction = 0.0
        line_search_accepted = False
        final_entropy = entropy_now
        final_norm_entropy = norm_entropy_now
        final_inv_mass = inv_mass_now

        can_step_actor = (
            policy_gradient is not None
            and math.isfinite(old_objective)
            and bool(torch.isfinite(policy_gradient).all().item())
            and float(policy_gradient.norm().item()) > 1e-12
            and has_valid
        )
        if can_step_actor and policy_gradient is not None:
            fvp_count = min(total_steps, max(1, int(round(total_steps * float(self.config.fvp_subsample_ratio)))))
            fvp_indices = torch.randperm(total_steps, device=buffer.device)[:fvp_count]
            fvp_fn = self._build_fvp_function(obs_all[fvp_indices], alive_all[fvp_indices])

            step_direction, cg_iterations_used, cg_residual_norm = conjugate_gradient(
                fvp_fn=fvp_fn,
                target_gradient=policy_gradient,
                max_iterations=self.config.cg_iterations,
                residual_tolerance=self.config.cg_residual_tolerance,
            )
            shs = 0.5 * float(torch.dot(step_direction, fvp_fn(step_direction)).item())
            if math.isfinite(shs) and shs > 1e-12:
                lagrange_scale = math.sqrt(float(self.config.max_kl) / shs)
                full_step = step_direction * lagrange_scale
                expected_improvement = float(torch.dot(policy_gradient, full_step).item())
                if math.isfinite(expected_improvement) and expected_improvement > 0.0 and bool(torch.isfinite(full_step).all().item()):
                    old_params = _flatten_parameters(self._actor_policy_parameters)
                    for backtrack_idx in range(int(self.config.line_search_max_backtracks)):
                        if deadline is not None and time.monotonic() + 1.0 >= deadline:
                            break
                        step_frac = float(self.config.line_search_backtrack_coeff) ** backtrack_idx
                        candidate_params = old_params + step_frac * full_step
                        _assign_flat_parameters(self._actor_policy_parameters, candidate_params)
                        new_obj, kl_m, kl_med, kl_p90_cand, ent_cand, n_ent_cand, inv_m_cand, _ = self._evaluate_actor_chunks(
                            obs_all, actions_all, old_sampled_lp_all, old_probs_all, old_all_lp_all, norm_adv_all, alive_all, compute_grad=False
                        )
                        actual_imp = new_obj - old_objective
                        accept = (
                            math.isfinite(actual_imp)
                            and math.isfinite(kl_m)
                            and math.isfinite(kl_p90_cand)
                            and actual_imp > float(self.config.line_search_accept_ratio) * step_frac * expected_improvement
                            and kl_m <= float(self.config.max_kl)
                            and kl_p90_cand <= float(self.config.kl_p90_hard_limit)
                        )
                        if accept:
                            line_search_accepted = True
                            line_search_backtracks = backtrack_idx
                            line_search_step_fraction = step_frac
                            surrogate_improvement = actual_imp
                            kl_after_step = kl_m
                            kl_median = kl_med
                            kl_p90 = kl_p90_cand
                            final_entropy = ent_cand
                            final_norm_entropy = n_ent_cand
                            final_inv_mass = inv_m_cand
                            break
                    if not line_search_accepted:
                        _assign_flat_parameters(self._actor_policy_parameters, old_params)
                        line_search_backtracks = int(self.config.line_search_max_backtracks)

        # ---------------- PHA 3: CẬP NHẬT VALIDITY PREDICTOR & CENTRALIZED Q-CRITIC ----------------
        total_critic_loss = total_val_loss = total_inv_loss = 0.0
        total_gn_pre = total_gn_post = 0.0
        critic_updates = validity_updates = 0
        flip_prob = float(self.config.flip_augmentation_iteration_probability)
        apply_flip_this_iter = (
            (bool(self.config.use_horizontal_flip_augmentation) or bool(self.config.use_vertical_flip_augmentation))
            and float(self.config.flip_augmentation_sample_ratio) > 0.0
            and flip_prob > 0.0
            and (flip_prob >= 1.0 or torch.rand(1).item() < flip_prob)
        )

        for epoch_index in range(int(self.config.critic_epochs)):
            if deadline is not None and time.monotonic() + 1.0 >= deadline:
                break
            for minibatch in buffer.iter_ppo_minibatches(self.config.minibatch_steps, target_device=self.device):
                obs_b, sf_b, sc_b, act_b, _mask_b, _lp_b, _adv_b, ret_b, alive_b = minibatch

                if epoch_index == 0 and self._validity_parameters:
                    _, raw_logits_v, val_logits_v, eff_mask_v = self.model.evaluate_policy(obs_b)
                    val_loss = compute_balanced_validity_loss(val_logits_v, eff_mask_v, alive_b)
                    inv_loss_v, _ = compute_invalid_mass_loss(raw_logits_v, eff_mask_v, alive_b)
                    self.validity_optimizer.zero_grad(set_to_none=True)
                    val_loss.backward()
                    if bool(torch.isfinite(val_loss).item()) and _parameters_gradients_finite(self._validity_parameters):
                        nn.utils.clip_grad_norm_(self._validity_parameters, 0.5)
                        self.validity_optimizer.step()
                        total_val_loss += float(val_loss.item())
                        total_inv_loss += float(inv_loss_v.item())
                        validity_updates += 1
                    else:
                        self.validity_optimizer.zero_grad(set_to_none=True)

                mb_obs, mb_sf, mb_sc, mb_act, mb_ret, mb_alive = self._augment_critic_minibatch(
                    obs_b, sf_b, sc_b, act_b, ret_b, alive_b, apply_augmentation=apply_flip_this_iter
                )
                norm_ret = self.value_normalizer.normalize(mb_ret) if self.value_normalizer is not None else mb_ret
                q_all = self.model.get_q_values(mb_obs, mb_sf, mb_sc)
                q_taken = q_all.gather(-1, mb_act.unsqueeze(-1)).squeeze(-1)
                critic_loss = _masked_mean(F.smooth_l1_loss(q_taken, norm_ret, reduction="none"), mb_alive)

                self.critic_optimizer.zero_grad(set_to_none=True)
                (float(self.config.value_loss_coef) * critic_loss).backward()
                if bool(torch.isfinite(critic_loss).item()) and _parameters_gradients_finite(self._critic_parameters):
                    gn_pre = float(nn.utils.clip_grad_norm_(self._critic_parameters, float(self.config.critic_max_grad_norm)).item())
                    gn_post = _group_gradient_norm(self._critic_parameters)
                    if math.isfinite(gn_pre) and math.isfinite(gn_post) and _parameters_gradients_finite(self._critic_parameters):
                        self.critic_optimizer.step()
                        total_critic_loss += float(critic_loss.item())
                        total_gn_pre += gn_pre
                        total_gn_post += gn_post
                        critic_updates += 1
                    else:
                        self.critic_optimizer.zero_grad(set_to_none=True)
                else:
                    self.critic_optimizer.zero_grad(set_to_none=True)

        c_den = max(1, critic_updates)
        v_den = max(1, validity_updates)
        critic_loss_avg = total_critic_loss / c_den
        actor_loss_avg = -old_objective - surrogate_improvement
        val_loss_avg = total_val_loss / v_den
        inv_loss_avg = total_inv_loss / v_den if validity_updates > 0 else 0.0
        return {
            "loss": actor_loss_avg + float(self.config.value_loss_coef) * critic_loss_avg + float(self.config.validity_loss_coef) * val_loss_avg,
            "actor_loss": actor_loss_avg,
            "critic_loss": critic_loss_avg,
            "validity_loss": val_loss_avg,
            "invalid_mass_loss": inv_loss_avg,
            "invalid_probability_mass": final_inv_mass,
            "entropy": final_entropy,
            "normalized_entropy": final_norm_entropy,
            "surrogate_improvement": surrogate_improvement,
            "expected_improvement": expected_improvement,
            "kl_after_step": kl_after_step,
            "kl_median": kl_median,
            "kl_p90": kl_p90,
            "cg_iterations_used": int(cg_iterations_used),
            "cg_residual_norm": cg_residual_norm,
            "line_search_backtracks": int(line_search_backtracks),
            "line_search_step_fraction": line_search_step_fraction,
            "line_search_accepted": bool(line_search_accepted),
            "q_value_mean": q_value_mean,
            "q_value_std": q_value_std,
            "explained_variance": explained_variance,
            "grad_norm_critic_pre_clip": total_gn_pre / c_den,
            "grad_norm_critic_post_clip": total_gn_post / c_den,
            "critic_learning_rate": float(self.current_critic_learning_rate),
            "entropy_coef": float(self.current_entropy_coef),
            "move_pct": move_percentage,
            "stay_pct": stay_percentage,
            "attack_pct": attack_percentage,
            "target_return_mean": target_return_mean,
            "target_return_std": target_return_std,
            "target_return_min": target_return_min,
            "target_return_max": target_return_max,
            "gae_advantage_mean": gae_advantage_mean,
            "gae_advantage_std": gae_advantage_std,
            "gae_advantage_abs_mean": gae_advantage_abs_mean,
            "value_calibration": calibration,
        }
