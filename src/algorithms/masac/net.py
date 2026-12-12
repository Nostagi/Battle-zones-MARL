"""Kiến trúc Discrete MASAC tham khảo từ `src/algorithms/mappo/net.py`:
    - Actor (`MASACActor`): `NearbyEncoder (5x5)` + `InsightEncoder (13x13 + visibility mask -> 5x5)`
      + 21 Spatial Action Maps (`5x5`) + 21 Vector Action Embeddings + Base Policy Head + Action-Conditioned Scorer
      + `ValidityPredictor` + `ActionEffectivenessMask` (`-1e8`).
    - Twin Centralized Q-Critics (`MASACQCritic` x2 + Target x2):
      `StateCritic` (`state_fine 15x15x9` + `state_coarse 9x9x9` -> `[B, 64]` với `LayerNorm`)
      + `ObservationQCritic` (Dueling Spatial Q-Head: nhánh Global `GAP+State` + nhánh Spatial 21 tọa độ hành động -> `[B, N, 21]`).
    - Hợp đồng TorchScript (`save_policy`): `obs: float32 (N, 13, 13, 7) -> logits: float32 (N, 21)` hữu hạn.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from src.common.utils import DEVICE

ALG_NAME = "masac"
ALG_FAMILY = "policy-based"

OBSERVATION_SIZE = 13
OBSERVATION_CENTER = 6
OBSERVATION_CHANNELS = 7
NEARBY_SIZE = 5
NEARBY_CENTER = 2
STATE_FINE_SIZE = 15
STATE_COARSE_SIZE = 9
STATE_PROCESSED_CHANNELS = 9
NUM_ACTIONS = int(bz.N_ACTIONS)
ACTION_MASK_VALUE = -1e8


def init_orthogonal(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    """Khởi tạo Orthogonal cho Conv2d/Linear và zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


def move_hwc_to_chw(observation: Tensor) -> Tensor:
    """Chuyển tensor từ `(..., H, W, C)` sang `(..., C, H, W)`."""
    if observation.ndim < 3:
        raise ValueError(f"Kỳ vọng tensor >= 3 chiều, nhận shape {tuple(observation.shape)}.")
    return observation.movedim(-1, -3).contiguous()


@dataclass
class MASACNetworkConfig:
    """Cấu hình kiến trúc mạng Discrete MASAC (Nearby/Insight Actor + Twin Dueling Spatial Q-Critics)."""

    nearby_channels: int = 32
    insight_channels: int = 32
    fusion_channels: int = 64
    action_embedding_dimension: int = 32
    policy_hidden_dimension: int = 128
    scorer_hidden_dimension: int = 64
    action_correction_scale: float = 0.5
    validity_hidden_channels: int = 16
    use_coarse_state: bool = True
    state_feature_dimension: int = 64
    critic_hidden_dimension: int = 128
    use_critic_layer_norm: bool = True
    mask_blocked_moves: bool = True
    mask_empty_attacks: bool = True


class ActionEffectivenessMask(nn.Module):
    """Bảng hình học hành động 5x5, visibility mask 13x13 và Action Effectiveness Mask."""

    def __init__(self, mask_blocked_moves: bool = True, mask_empty_attacks: bool = True):
        super().__init__()
        self.mask_blocked_moves = bool(mask_blocked_moves)
        self.mask_empty_attacks = bool(mask_empty_attacks)

        move_offsets = list(bz.env.MOVE_OFFSETS)
        attack_offsets = list(bz.env.ATTACK_OFFSETS)
        all_offsets = move_offsets + attack_offsets
        self.num_move_actions = len(move_offsets)
        self.num_attack_actions = len(attack_offsets)
        self.stay_action_index = move_offsets.index((0, 0))

        # Visibility mask hình tròn bán kính 6 trên lưới 13x13
        grid_coords = torch.arange(OBSERVATION_SIZE, dtype=torch.float32) - OBSERVATION_CENTER
        distance_squared = grid_coords[:, None] ** 2 + grid_coords[None, :] ** 2
        visibility = (distance_squared <= 36.0 + 1e-6).to(dtype=torch.float32)
        self.register_buffer("visibility_mask", visibility.view(1, 1, OBSERVATION_SIZE, OBSERVATION_SIZE), persistent=False)

        # 21 spatial action maps cố định trên lưới 5x5 quanh tâm (2, 2)
        spatial_maps = torch.zeros((1, NUM_ACTIONS, NEARBY_SIZE, NEARBY_SIZE), dtype=torch.float32)
        action_rows_nearby: list[int] = []
        action_cols_nearby: list[int] = []
        for action_index, (dx, dy) in enumerate(all_offsets):
            row = NEARBY_CENTER + dy
            col = NEARBY_CENTER + dx
            spatial_maps[0, action_index, row, col] = 1.0
            action_rows_nearby.append(row)
            action_cols_nearby.append(col)
        self.register_buffer("spatial_action_maps", spatial_maps, persistent=False)
        self.register_buffer("action_rows_nearby", torch.tensor(action_rows_nearby, dtype=torch.long), persistent=False)
        self.register_buffer("action_cols_nearby", torch.tensor(action_cols_nearby, dtype=torch.long), persistent=False)

        # Tọa độ trên obs 13x13 phục vụ kiểm tra tính hiệu lực và gather validity map 5x5
        self.register_buffer(
            "move_rows_obs",
            torch.tensor([OBSERVATION_CENTER + dy for _, dy in move_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "move_cols_obs",
            torch.tensor([OBSERVATION_CENTER + dx for dx, _ in move_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "attack_rows_obs",
            torch.tensor([OBSERVATION_CENTER + dy for _, dy in attack_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "attack_cols_obs",
            torch.tensor([OBSERVATION_CENTER + dx for dx, _ in attack_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "move_rows_nearby",
            torch.tensor([NEARBY_CENTER + dy for _, dy in move_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "move_cols_nearby",
            torch.tensor([NEARBY_CENTER + dx for dx, _ in move_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "attack_rows_nearby",
            torch.tensor([NEARBY_CENTER + dy for _, dy in attack_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "attack_cols_nearby",
            torch.tensor([NEARBY_CENTER + dx for dx, _ in attack_offsets], dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def compute_effectiveness_mask(self, obs_chw: Tensor) -> Tensor:
        """Tính Action Effectiveness Mask bool `[..., 21]` trước khi sampling."""
        prefix_shape = obs_chw.shape[:-3]
        if self.mask_blocked_moves:
            obstacle_at_move = obs_chw[..., 0, self.move_rows_obs, self.move_cols_obs]
            ally_at_move = obs_chw[..., 1, self.move_rows_obs, self.move_cols_obs]
            enemy_at_move = obs_chw[..., 3, self.move_rows_obs, self.move_cols_obs]
            move_valid = (obstacle_at_move + ally_at_move + enemy_at_move) <= 0.5
        else:
            # Dùng new_ones để giữ device động theo obs_chw khi trace TorchScript
            move_valid = obs_chw.new_ones((*prefix_shape, self.num_move_actions), dtype=torch.bool)
        move_valid[..., self.stay_action_index] = True

        if self.mask_empty_attacks:
            attack_valid = obs_chw[..., 3, self.attack_rows_obs, self.attack_cols_obs] > 0.5
        else:
            attack_valid = obs_chw.new_ones((*prefix_shape, self.num_attack_actions), dtype=torch.bool)

        return torch.cat((move_valid, attack_valid), dim=-1)

    @staticmethod
    def apply_hard_mask(raw_logits: Tensor, action_mask: Tensor | None) -> Tensor:
        """Áp hard mask bằng `-1e8` (tránh `-inf` theo hợp đồng TorchScript)."""
        if action_mask is None:
            return raw_logits
        mask_bool = action_mask.to(dtype=torch.bool)
        return raw_logits.masked_fill(~mask_bool, ACTION_MASK_VALUE)


class NearbyEncoder(nn.Module):
    """Nhánh Nearby: crop chính xác vùng trung tâm `5x5` quanh agent để giữ chi tiết cận chiến."""

    def __init__(self, in_channels: int = OBSERVATION_CHANNELS, out_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            init_orthogonal(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs_chw: Tensor) -> Tensor:
        """`obs_chw [B, 7, 13, 13] -> nearby_features [B, out_channels, 5, 5]`."""
        obs_nearby = obs_chw[..., 4:9, 4:9]
        return self.net(obs_nearby)


class InsightEncoder(nn.Module):
    """Nhánh Insight: `13x13x7 -> Visibility -> 13x13x8 -> AdaptiveAvgPool -> 7x7x8 -> Conv -> 5x5x32 -> GatedConv -> 5x5x32`."""

    def __init__(
        self,
        in_channels: int = OBSERVATION_CHANNELS,
        out_channels: int = 32,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            init_orthogonal(nn.Conv2d(in_channels + 1, out_channels, kernel_size=3, stride=1, padding=0)),
            nn.ReLU(inplace=True),
        )
        self.feature_conv = init_orthogonal(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.gate_conv = init_orthogonal(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1), gain=1.0)

    def forward(self, obs_chw: Tensor, visibility_mask: Tensor) -> Tensor:
        """`obs_chw [B, 7, 13, 13], visibility_mask [1, 1, 13, 13] -> insight_features [B, out_channels, 5, 5]`."""
        batch_size = obs_chw.shape[0]
        visible = visibility_mask.expand(batch_size, -1, -1, -1)
        stem_input = torch.cat((obs_chw, visible), dim=1)
        pooled = F.adaptive_avg_pool2d(stem_input, output_size=(7, 7))
        hidden = self.stem(pooled)
        candidate = F.relu(self.feature_conv(hidden))
        gate = torch.sigmoid(self.gate_conv(hidden))
        return hidden + gate * (candidate - hidden)


class ValidityPredictor(nn.Module):
    """Head dự đoán multi-label validity cho 21 action trực tiếp từ 3 kênh `(obstacle, my_presence, other_presence)` tại vùng `5x5`."""

    def __init__(self, hidden_channels: int = 16):
        super().__init__()
        self.register_buffer("presence_channels", torch.tensor([0, 1, 3], dtype=torch.long), persistent=False)
        self.head = nn.Sequential(
            init_orthogonal(nn.Conv2d(3, hidden_channels, kernel_size=1)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Conv2d(hidden_channels, 2, kernel_size=1), gain=0.1),
        )
        self.action_bias = nn.Parameter(torch.zeros(NUM_ACTIONS))

    def forward(
        self,
        obs_chw: Tensor,
        move_rows_nearby: Tensor,
        move_cols_nearby: Tensor,
        attack_rows_nearby: Tensor,
        attack_cols_nearby: Tensor,
    ) -> Tensor:
        """`obs_chw [B, 7, 13, 13]` -> cắt `[B, 3, 5, 5]` -> `validity_logits [B, 21]`."""
        nearby_presence = torch.index_select(obs_chw[:, :, 4:9, 4:9], 1, self.presence_channels)
        maps = self.head(nearby_presence)
        move_logits = maps[:, 0, move_rows_nearby, move_cols_nearby]
        attack_logits = maps[:, 1, attack_rows_nearby, attack_cols_nearby]
        return torch.cat((move_logits, attack_logits), dim=-1) + self.action_bias


class MASACActor(nn.Module):
    """Actor stateless hai nhánh Nearby/Insight + 21 Spatial/Vector Action Embeddings + ValidityPredictor."""

    def __init__(self, config: MASACNetworkConfig, action_masker: ActionEffectivenessMask):
        super().__init__()
        self.config = config
        self.action_masker = action_masker

        self.nearby_encoder = NearbyEncoder(OBSERVATION_CHANNELS, config.nearby_channels)
        self.insight_encoder = InsightEncoder(OBSERVATION_CHANNELS, config.insight_channels)
        self.validity_predictor = ValidityPredictor(config.validity_hidden_channels)

        fusion_input_channels = config.nearby_channels + config.insight_channels + NUM_ACTIONS
        self.fusion_cnn = nn.Sequential(
            init_orthogonal(nn.Conv2d(fusion_input_channels, config.fusion_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Conv2d(config.fusion_channels, config.fusion_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )

        self.base_mlp = nn.Sequential(
            init_orthogonal(nn.Linear(config.fusion_channels * NEARBY_SIZE * NEARBY_SIZE, config.policy_hidden_dimension)),
            nn.ReLU(inplace=True),
        )
        self.base_policy_head = init_orthogonal(nn.Linear(config.policy_hidden_dimension, NUM_ACTIONS), gain=0.01)

        self.vector_action_embeddings = nn.Embedding(NUM_ACTIONS, config.action_embedding_dimension)
        nn.init.orthogonal_(self.vector_action_embeddings.weight, gain=0.5)

        scorer_input_dimension = config.fusion_channels * 2 + config.action_embedding_dimension
        self.action_conditioned_mlp = nn.Sequential(
            init_orthogonal(nn.Linear(scorer_input_dimension, config.scorer_hidden_dimension)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Linear(config.scorer_hidden_dimension, config.scorer_hidden_dimension)),
            nn.ReLU(inplace=True),
        )
        self.query_projection = init_orthogonal(
            nn.Linear(config.policy_hidden_dimension, config.scorer_hidden_dimension), gain=0.5
        )
        self.key_projection = init_orthogonal(
            nn.Linear(config.scorer_hidden_dimension, config.scorer_hidden_dimension), gain=0.5
        )
        self.correction_scale = float(config.action_correction_scale)
        self.scorer_scale = 1.0 / math.sqrt(float(config.scorer_hidden_dimension))

    def forward_components(self, obs_chw: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Trả về `(masked_logits, raw_logits, validity_logits, effective_mask)` với mask tự tính tại Network."""
        batch_size = obs_chw.shape[0]
        nearby_features = self.nearby_encoder(obs_chw)
        insight_features = self.insight_encoder(obs_chw, self.action_masker.visibility_mask)
        validity_logits = self.validity_predictor(
            obs_chw,
            self.action_masker.move_rows_nearby,
            self.action_masker.move_cols_nearby,
            self.action_masker.attack_rows_nearby,
            self.action_masker.attack_cols_nearby,
        )

        spatial_maps = self.action_masker.spatial_action_maps.expand(batch_size, -1, -1, -1)
        fusion_input = torch.cat((nearby_features, insight_features, spatial_maps), dim=1)
        fused_features = self.fusion_cnn(fusion_input)

        policy_context = self.base_mlp(fused_features.flatten(1))
        base_logits = self.base_policy_head(policy_context)

        center_feature = fused_features[:, :, NEARBY_CENTER, NEARBY_CENTER].unsqueeze(1).expand(-1, NUM_ACTIONS, -1)
        target_features = fused_features[
            :, :, self.action_masker.action_rows_nearby, self.action_masker.action_cols_nearby
        ].transpose(1, 2)
        action_vectors = self.vector_action_embeddings.weight.unsqueeze(0).expand(batch_size, -1, -1)
        conditioned_input = torch.cat((center_feature, target_features, action_vectors), dim=-1)
        conditioned_features = self.action_conditioned_mlp(conditioned_input)

        query = self.query_projection(policy_context).unsqueeze(1)
        keys = self.key_projection(conditioned_features)
        correction_scores = (query * keys).sum(dim=-1) * self.scorer_scale

        raw_logits = base_logits + self.correction_scale * correction_scores
        effective_mask = self.action_masker.compute_effectiveness_mask(obs_chw)
        masked_logits = ActionEffectivenessMask.apply_hard_mask(raw_logits, effective_mask)
        return masked_logits, raw_logits, validity_logits, effective_mask

    def get_action_distribution(self, obs_chw: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Trả về `(probs, safe_log_probs, masked_logits, raw_logits, validity_logits, effective_mask)` an toàn với mask."""
        masked_logits, raw_logits, validity_logits, effective_mask = self.forward_components(obs_chw)
        mask_bool = effective_mask.to(dtype=torch.bool)
        probs = torch.softmax(masked_logits, dim=-1) * mask_bool.to(dtype=masked_logits.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_probs = torch.log(probs.clamp(min=1e-8))
        safe_log_probs = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
        return probs, safe_log_probs, masked_logits, raw_logits, validity_logits, mask_bool

    def forward(self, obs: Tensor) -> Tensor:
        """Hợp đồng TorchScript: `obs float32 (N, 13, 13, 7) -> masked_logits float32 (N, 21)` hữu hạn."""
        obs_chw = obs.permute(0, 3, 1, 2).contiguous()
        masked_logits, _, _, _ = self.forward_components(obs_chw)
        return masked_logits


class StateCritic(nn.Module):
    """State Critic trích xuất vector toàn cục `[B, 64]` từ state đã nén (`[B, 9, 15, 15]`, `[B, 9, 9, 9]`)."""

    def __init__(self, config: MASACNetworkConfig):
        super().__init__()
        self.use_coarse_state = bool(config.use_coarse_state)
        self.output_dimension = int(config.state_feature_dimension)

        self.fine_encoder = nn.Sequential(
            init_orthogonal(nn.Conv2d(STATE_PROCESSED_CHANNELS, 24, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        fused_dimension = 64
        if self.use_coarse_state:
            self.coarse_encoder = nn.Sequential(
                init_orthogonal(nn.Conv2d(STATE_PROCESSED_CHANNELS, 24, kernel_size=3, padding=1)),
                nn.ReLU(inplace=True),
                init_orthogonal(nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            fused_dimension += 32
        else:
            self.coarse_encoder = None

        self.feature_dimension = int(fused_dimension)
        proj_layers: list[nn.Module] = [init_orthogonal(nn.Linear(fused_dimension, self.output_dimension))]
        if config.use_critic_layer_norm:
            proj_layers.append(nn.LayerNorm(self.output_dimension))
        proj_layers.append(nn.ReLU(inplace=True))
        self.state_projection = nn.Sequential(*proj_layers)

    def encode(self, state_fine_chw: Tensor, state_coarse_chw: Tensor | None = None) -> Tensor:
        """Trích xuất vector đặc trưng trạng thái toàn cục `[B, feature_dimension]`."""
        fine_vector = self.fine_encoder(state_fine_chw)
        if self.coarse_encoder is not None:
            if state_coarse_chw is None:
                raise ValueError("StateCritic cần `state_coarse_chw [B, 9, 9, 9]` khi `use_coarse_state=True`.")
            coarse_vector = self.coarse_encoder(state_coarse_chw)
            return torch.cat((fine_vector, coarse_vector), dim=-1)
        return fine_vector

    def forward(self, state_fine_chw: Tensor, state_coarse_chw: Tensor | None = None) -> Tensor:
        """`(state_fine_chw [B, 9, 15, 15], state_coarse_chw [B, 9, 9, 9]) -> state_vector [B, 64]`."""
        state_features = self.encode(state_fine_chw, state_coarse_chw)
        return self.state_projection(state_features)


class ObservationQCritic(nn.Module):
    """Dueling Spatial Q-Critic kết hợp `obs 5x5 + GAP + state_vector` thành `Q(s, o_i, a) [B, N, 21]`."""

    def __init__(
        self,
        config: MASACNetworkConfig,
        action_masker: ActionEffectivenessMask,
        state_feature_dimension: int = 64,
    ):
        super().__init__()
        self.register_buffer("visibility_mask", action_masker.visibility_mask.clone(), persistent=False)
        self.register_buffer("action_rows_nearby", action_masker.action_rows_nearby.clone(), persistent=False)
        self.register_buffer("action_cols_nearby", action_masker.action_cols_nearby.clone(), persistent=False)

        self.nearby_encoder = NearbyEncoder(OBSERVATION_CHANNELS, config.nearby_channels)
        self.insight_encoder = InsightEncoder(OBSERVATION_CHANNELS, config.insight_channels)
        fused_in = config.nearby_channels + config.insight_channels
        self.fusion_channels = int(config.fusion_channels)
        self.fusion_cnn = nn.Sequential(
            init_orthogonal(nn.Conv2d(fused_in, self.fusion_channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )

        combined_dimension = self.fusion_channels + int(state_feature_dimension)
        critic_hidden = int(config.critic_hidden_dimension)
        mlp_layers: list[nn.Module] = [init_orthogonal(nn.Linear(combined_dimension, critic_hidden))]
        if config.use_critic_layer_norm:
            mlp_layers.append(nn.LayerNorm(critic_hidden))
        mlp_layers.append(nn.ReLU(inplace=True))
        self.shared_mlp = nn.Sequential(*mlp_layers)

        self.value_head = init_orthogonal(nn.Linear(critic_hidden, 1), gain=1.0)
        self.global_adv_head = init_orthogonal(nn.Linear(critic_hidden, NUM_ACTIONS), gain=0.1)
        self.spatial_adv_head = nn.Sequential(
            init_orthogonal(nn.Linear(self.fusion_channels, 32)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Linear(32, 1), gain=0.1),
        )

    def forward(
        self,
        obs_chw: Tensor,
        state_vector: Tensor,
        effective_mask: Tensor | None = None,
    ) -> Tensor:
        """`(obs_chw [B, N, 7, 13, 13], state_vector [B, 64]) -> q_values [B, N, 21]`."""
        batch_size, num_agents = obs_chw.shape[:2]
        obs_flat = obs_chw.reshape(batch_size * num_agents, *obs_chw.shape[2:])
        nearby_features = self.nearby_encoder(obs_flat)
        insight_features = self.insight_encoder(obs_flat, self.visibility_mask)
        fused_5x5 = self.fusion_cnn(torch.cat((nearby_features, insight_features), dim=1))  # [B*N, C, 5, 5]

        obs_vector = fused_5x5.mean(dim=(-2, -1))  # [B*N, C]
        state_broadcast = (
            state_vector.unsqueeze(1)
            .expand(batch_size, num_agents, -1)
            .reshape(batch_size * num_agents, -1)
        )
        shared_hidden = self.shared_mlp(torch.cat((obs_vector, state_broadcast), dim=-1))
        value = self.value_head(shared_hidden)             # [B*N, 1]
        global_adv = self.global_adv_head(shared_hidden)   # [B*N, 21]

        # Trích đặc trưng không gian tại đúng 21 tọa độ đích hành động trên lưới 5x5
        spatial_targets = fused_5x5[:, :, self.action_rows_nearby, self.action_cols_nearby].transpose(1, 2)
        spatial_adv = self.spatial_adv_head(spatial_targets).squeeze(-1)  # [B*N, 21]

        advantages = global_adv + spatial_adv
        if effective_mask is not None:
            mask_flat = effective_mask.reshape(batch_size * num_agents, NUM_ACTIONS).to(dtype=advantages.dtype)
            adv_mean = (advantages * mask_flat).sum(dim=-1, keepdim=True) / mask_flat.sum(dim=-1, keepdim=True).clamp(
                min=1.0
            )
        else:
            adv_mean = advantages.mean(dim=-1, keepdim=True)

        q_values = value + (advantages - adv_mean)
        return q_values.reshape(batch_size, num_agents, NUM_ACTIONS)


class MASACQCritic(nn.Module):
    """Centralized Q-Critic hoàn chỉnh: `(Obs + State) -> Q(s, o_i, a) [B, N, 21]`."""

    def __init__(self, config: MASACNetworkConfig, action_masker: ActionEffectivenessMask):
        super().__init__()
        self.state_critic = StateCritic(config)
        self.obs_critic = ObservationQCritic(
            config,
            action_masker=action_masker,
            state_feature_dimension=self.state_critic.output_dimension,
        )

    def forward(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
        effective_mask: Tensor | None = None,
    ) -> Tensor:
        """Trả về `q_values [B, N, 21]`."""
        state_vector = self.state_critic(state_fine_chw, state_coarse_chw)
        return self.obs_critic(obs_chw, state_vector, effective_mask=effective_mask)


class MASACModel(nn.Module):
    """Gói Actor + Twin Centralized Q-Critics + Target Twin Critics cho Discrete MASAC."""

    def __init__(self, net_config: MASACNetworkConfig | None = None):
        super().__init__()
        self.net_config = net_config or MASACNetworkConfig()
        self.action_masker = ActionEffectivenessMask(
            mask_blocked_moves=self.net_config.mask_blocked_moves,
            mask_empty_attacks=self.net_config.mask_empty_attacks,
        )
        self.actor = MASACActor(self.net_config, self.action_masker)
        self.critic_1 = MASACQCritic(self.net_config, self.action_masker)
        self.critic_2 = MASACQCritic(self.net_config, self.action_masker)

        self.target_critic_1 = copy.deepcopy(self.critic_1).eval()
        self.target_critic_2 = copy.deepcopy(self.critic_2).eval()
        for target_critic in (self.target_critic_1, self.target_critic_2):
            for parameter in target_critic.parameters():
                parameter.requires_grad_(False)

    def optimize_for_training(self) -> "MASACModel":
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = True
        return self

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "actor": [p for p in self.actor.parameters() if p.requires_grad],
            "critic_1": [p for p in self.critic_1.parameters() if p.requires_grad],
            "critic_2": [p for p in self.critic_2.parameters() if p.requires_grad],
        }

    @torch.no_grad()
    def soft_update_targets(self, tau: float) -> None:
        """Cập nhật Polyak EMA cho cặp Target Q-Critics: `target <- (1 - tau) * target + tau * online`."""
        tau_val = float(tau)
        for online, target in ((self.critic_1, self.target_critic_1), (self.critic_2, self.target_critic_2)):
            for p_online, p_target in zip(online.parameters(), target.parameters()):
                p_target.data.lerp_(p_online.data, tau_val)

    @torch.no_grad()
    def act(
        self,
        obs_chw: Tensor,
        deterministic: bool | Tensor = False,
    ) -> tuple[Tensor, Tensor]:
        """Suy luận hành động `[B, N]` chỉ dùng Actor (tối ưu tốc độ thu thập Off-Policy)."""
        batch_size, num_agents = obs_chw.shape[:2]
        obs_flat = obs_chw.reshape(batch_size * num_agents, *obs_chw.shape[2:])
        masked_logits_flat, _, _, effective_mask_flat = self.actor.forward_components(obs_flat)
        distribution = Categorical(logits=masked_logits_flat)
        if isinstance(deterministic, Tensor):
            det_mask_flat = (
                deterministic.to(device=obs_flat.device, dtype=torch.bool)
                .reshape(batch_size, 1)
                .expand(batch_size, num_agents)
                .reshape(-1)
            )
            actions_flat = torch.where(det_mask_flat, masked_logits_flat.argmax(dim=-1), distribution.sample())
        else:
            actions_flat = masked_logits_flat.argmax(dim=-1) if deterministic else distribution.sample()
        return (
            actions_flat.reshape(batch_size, num_agents),
            effective_mask_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
        )

    def q_values(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
        effective_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Tính đồng thời `(Q1, Q2)` trên cặp Online Twin Critics."""
        q1 = self.critic_1(obs_chw, state_fine_chw, state_coarse_chw, effective_mask=effective_mask)
        q2 = self.critic_2(obs_chw, state_fine_chw, state_coarse_chw, effective_mask=effective_mask)
        return q1, q2

    @torch.no_grad()
    def target_q_values(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
        effective_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Tính đồng thời `(Q1_target, Q2_target)` trên cặp Target Twin Critics."""
        q1_tgt = self.target_critic_1(obs_chw, state_fine_chw, state_coarse_chw, effective_mask=effective_mask)
        q2_tgt = self.target_critic_2(obs_chw, state_fine_chw, state_coarse_chw, effective_mask=effective_mask)
        return q1_tgt, q2_tgt


def save_policy(model: MASACModel, path: str) -> str:
    """Xuất riêng `Actor` sang TorchScript: `obs float32 (N,13,13,7) -> logits (N,21)`."""
    was_training = model.training
    model.actor.cpu().eval()
    try:
        with torch.no_grad():
            traced = torch.jit.trace(
                model.actor,
                torch.zeros(2, OBSERVATION_SIZE, OBSERVATION_SIZE, OBSERVATION_CHANNELS),
            )
            torch.jit.save(traced, path)
    finally:
        model.to(DEVICE)
        model.train(was_training)
    return path
