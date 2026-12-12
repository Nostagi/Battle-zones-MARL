r"""Kiến trúc MATRPO (Multi-Agent Trust Region Policy Optimization) với Centralized Q-Critic:
    - Actor: `NearbyEncoder (5x5)` + `InsightEncoder (13x13 + visibility mask -> 5x5)`
      + 21 Spatial Action Maps + Vector Action Embeddings + Base Policy Head + Action-Conditioned Scorer
      + `ValidityPredictor` + `ActionEffectivenessMask` (`-1e8`), cập nhật bằng Conjugate Gradient + Line Search.
    - Centralized Q-Critic: `StateCritic` (`state_fine 15x15x9` + `state_coarse 9x9x9` -> `[B, 64]`)
      + `ObservationQCritic` (`[obs_vector, state_vector]` -> `q_values [B, N, 21]`),
      suy ra counterfactual baseline $V^\pi(s, o_i) = \sum_a \pi(a|o_i) Q(s, o_i, a)$ (`[B, N]`) và `team_value` (`[B]`).
    - Hợp đồng TorchScript (`save_policy`): `obs: float32 (N, 13, 13, 7) -> logits: float32 (N, 21)` hữu hạn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from src.common.utils import DEVICE

ALG_NAME = "matrpo"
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
class MATRPONetworkConfig:
    """Cấu hình kiến trúc mạng MATRPO (Nearby/Insight Actor + Centralized Q-Critic)."""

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
    critic_hidden_dimension: int = 64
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

        grid_coords = torch.arange(OBSERVATION_SIZE, dtype=torch.float32) - OBSERVATION_CENTER
        circular_mask = (grid_coords[:, None] ** 2 + grid_coords[None, :] ** 2) <= float(OBSERVATION_CENTER ** 2) + 1e-6
        self.register_buffer("visibility_mask", circular_mask.unsqueeze(0).unsqueeze(0), persistent=False)

        action_maps = torch.zeros((NUM_ACTIONS, NEARBY_SIZE, NEARBY_SIZE), dtype=torch.float32)
        for action_index, (dx, dy) in enumerate(all_offsets):
            action_maps[action_index, NEARBY_CENTER + dy, NEARBY_CENTER + dx] = 1.0
        self.register_buffer("spatial_action_maps", action_maps.unsqueeze(0), persistent=False)

        self.register_buffer(
            "action_rows_nearby",
            torch.tensor([NEARBY_CENTER + dy for _, dy in all_offsets], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "action_cols_nearby",
            torch.tensor([NEARBY_CENTER + dx for dx, _ in all_offsets], dtype=torch.long),
            persistent=False,
        )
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
    """Nhánh Nearby: crop vùng trung tâm `5x5` quanh agent để giữ chi tiết cận chiến."""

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
        return self.net(obs_chw[..., 4:9, 4:9])


class InsightEncoder(nn.Module):
    """Nhánh Insight: `13x13x7 -> Visibility -> 13x13x8 -> AdaptiveAvgPool -> 7x7x8 -> Conv -> 5x5x32 -> GatedConv -> 5x5x32`."""

    def __init__(self, in_channels: int = OBSERVATION_CHANNELS, out_channels: int = 32):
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
        visible = visibility_mask.expand(batch_size, -1, -1, -1)       # [B, 1, 13, 13]
        stem_input = torch.cat((obs_chw, visible), dim=1)              # [B, 8, 13, 13]
        pooled = F.adaptive_avg_pool2d(stem_input, output_size=(7, 7)) # [B, 8, 7, 7]
        hidden = self.stem(pooled)                                     # [B, 32, 5, 5]
        candidate = F.relu(self.feature_conv(hidden))                  # [B, 32, 5, 5]
        gate = torch.sigmoid(self.gate_conv(hidden))                   # [B, 32, 5, 5]
        return hidden + gate * (candidate - hidden)                    # [B, 32, 5, 5]


class ValidityPredictor(nn.Module):
    """Head phụ dự đoán multi-label validity cho 21 action từ 3 kênh `(obstacle, my_presence, other_presence)` tại `5x5`."""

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
        nearby_presence = torch.index_select(obs_chw[:, :, 4:9, 4:9], 1, self.presence_channels)  # [B, 3, 5, 5]
        maps = self.head(nearby_presence)                                                         # [B, 2, 5, 5]
        move_logits = maps[:, 0, move_rows_nearby, move_cols_nearby]                              # [B, 13]
        attack_logits = maps[:, 1, attack_rows_nearby, attack_cols_nearby]                        # [B, 8]
        return torch.cat((move_logits, attack_logits), dim=-1) + self.action_bias                 # [B, 21]


class MATRPOActor(nn.Module):
    """Actor stateless hai nhánh Nearby/Insight + 21 Spatial/Vector Action Embeddings + ValidityPredictor."""

    def __init__(self, config: MATRPONetworkConfig, action_masker: ActionEffectivenessMask):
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

    def policy_parameters(self) -> list[nn.Parameter]:
        """Tham số thuần thuộc phân phối $\\pi_\\theta$ (loại trừ `validity_predictor` để FVP không bị suy biến)."""
        return [
            parameter
            for name, parameter in self.named_parameters()
            if parameter.requires_grad and not name.startswith("validity_predictor.")
        ]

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
        fused_features = self.fusion_cnn(torch.cat((nearby_features, insight_features, spatial_maps), dim=1))

        policy_context = self.base_mlp(fused_features.flatten(1))
        base_logits = self.base_policy_head(policy_context)

        center_feature = fused_features[:, :, NEARBY_CENTER, NEARBY_CENTER].unsqueeze(1).expand(-1, NUM_ACTIONS, -1)
        target_features = fused_features[
            :, :, self.action_masker.action_rows_nearby, self.action_masker.action_cols_nearby
        ].transpose(1, 2)
        action_vectors = self.vector_action_embeddings.weight.unsqueeze(0).expand(batch_size, -1, -1)
        conditioned_features = self.action_conditioned_mlp(
            torch.cat((center_feature, target_features, action_vectors), dim=-1)
        )

        query = self.query_projection(policy_context).unsqueeze(1)
        keys = self.key_projection(conditioned_features)
        correction_scores = (query * keys).sum(dim=-1) * self.scorer_scale

        raw_logits = base_logits + self.correction_scale * correction_scores
        effective_mask = self.action_masker.compute_effectiveness_mask(obs_chw)
        masked_logits = ActionEffectivenessMask.apply_hard_mask(raw_logits, effective_mask)
        return masked_logits, raw_logits, validity_logits, effective_mask

    def forward(self, obs: Tensor) -> Tensor:
        """Hợp đồng TorchScript: `obs float32 (N, 13, 13, 7) -> masked_logits float32 (N, 21)` hữu hạn."""
        obs_chw = obs.permute(0, 3, 1, 2).contiguous()
        masked_logits, _, _, _ = self.forward_components(obs_chw)
        return masked_logits


class StateCritic(nn.Module):
    """State Critic trích xuất vector toàn cục `[B, state_feature_dimension]` từ state đã nén."""

    def __init__(self, config: MATRPONetworkConfig):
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
        self.state_projection = nn.Sequential(
            init_orthogonal(nn.Linear(fused_dimension, self.output_dimension)),
            nn.ReLU(inplace=True),
        )

    def encode(self, state_fine_chw: Tensor, state_coarse_chw: Tensor | None = None) -> Tensor:
        fine_vector = self.fine_encoder(state_fine_chw)
        if self.coarse_encoder is not None:
            if state_coarse_chw is None:
                raise ValueError("StateCritic cần `state_coarse_chw [B, 9, 9, 9]` khi `use_coarse_state=True`.")
            coarse_vector = self.coarse_encoder(state_coarse_chw)
            return torch.cat((fine_vector, coarse_vector), dim=-1)
        return fine_vector

    def forward(self, state_fine_chw: Tensor, state_coarse_chw: Tensor | None = None) -> Tensor:
        return self.state_projection(self.encode(state_fine_chw, state_coarse_chw))


class ObservationQCritic(nn.Module):
    """Nhánh Q-Critic: `(obs_vector [B*N, 64] + state_vector broadcast) -> lớp ẩn -> q_values [B, N, 21]`."""

    def __init__(self, config: MATRPONetworkConfig, visibility_mask: Tensor, state_feature_dimension: int = 64):
        super().__init__()
        self.register_buffer("visibility_mask", visibility_mask.clone(), persistent=False)
        self.nearby_encoder = NearbyEncoder(OBSERVATION_CHANNELS, config.nearby_channels)
        self.insight_encoder = InsightEncoder(OBSERVATION_CHANNELS, config.insight_channels)
        fused_channels = config.nearby_channels + config.insight_channels
        self.fusion_cnn = nn.Sequential(
            init_orthogonal(nn.Conv2d(fused_channels, 64, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        combined_dimension = 64 + int(state_feature_dimension)
        critic_hidden = int(config.critic_hidden_dimension)
        self.q_head = nn.Sequential(
            init_orthogonal(nn.Linear(combined_dimension, critic_hidden)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Linear(critic_hidden, NUM_ACTIONS), gain=1.0),
        )

    def forward(self, obs_chw: Tensor, state_vector: Tensor) -> Tensor:
        """`(obs_chw [B, N, 7, 13, 13], state_vector [B, D_state]) -> q_values [B, N, 21]`."""
        batch_size, num_agents = obs_chw.shape[:2]
        obs_flat = obs_chw.reshape(batch_size * num_agents, *obs_chw.shape[2:])  # [B*N, 7, 13, 13]
        nearby_features = self.nearby_encoder(obs_flat)
        insight_features = self.insight_encoder(obs_flat, self.visibility_mask)
        obs_vector = self.fusion_cnn(torch.cat((nearby_features, insight_features), dim=1))  # [B*N, 64]
        state_broadcast = (
            state_vector.unsqueeze(1)
            .expand(batch_size, num_agents, -1)
            .reshape(batch_size * num_agents, -1)
        )
        combined_vector = torch.cat((obs_vector, state_broadcast), dim=-1)
        return self.q_head(combined_vector).reshape(batch_size, num_agents, NUM_ACTIONS)  # [B, N, 21]


class MATRPOCritic(nn.Module):
    """Centralized Q-Critic `(Obs + State) -> q_values [B, N, 21]`, suy ra baseline $V^\\pi = \\sum_a \\pi(a|o) Q(s,o,a)$."""

    def __init__(self, config: MATRPONetworkConfig, visibility_mask: Tensor):
        super().__init__()
        self.state_critic = StateCritic(config)
        self.obs_critic = ObservationQCritic(
            config, visibility_mask, state_feature_dimension=self.state_critic.output_dimension
        )

    def forward(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
        action_probs: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Trả `(team_value [B], individual_value [B, N], q_values [B, N, 21])`."""
        state_vector = self.state_critic(state_fine_chw, state_coarse_chw)             # [B, 64]
        q_values = self.obs_critic(obs_chw, state_vector)                              # [B, N, 21]
        if action_probs is not None:
            individual_value = (action_probs.detach() * q_values).sum(dim=-1)          # [B, N]
        else:
            individual_value = q_values.mean(dim=-1)                                   # [B, N]
        team_value = individual_value.mean(dim=-1)                                     # [B]
        return team_value, individual_value, q_values


class MATRPOModel(nn.Module):
    """Gói Actor + Centralized `MATRPOCritic` (`Obs + State -> Q(s,o,a)`) hoàn chỉnh cho MATRPO."""

    def __init__(self, net_config: MATRPONetworkConfig | None = None):
        super().__init__()
        self.net_config = net_config or MATRPONetworkConfig()
        self.action_masker = ActionEffectivenessMask(
            mask_blocked_moves=self.net_config.mask_blocked_moves,
            mask_empty_attacks=self.net_config.mask_empty_attacks,
        )
        self.actor = MATRPOActor(self.net_config, self.action_masker)
        self.critic = MATRPOCritic(self.net_config, self.action_masker.visibility_mask)

    @property
    def state_critic(self) -> StateCritic:
        return self.critic.state_critic

    @property
    def obs_critic(self) -> ObservationQCritic:
        return self.critic.obs_critic

    def optimize_for_training(self) -> "MATRPOModel":
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = True
        return self

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "actor_policy": self.actor.policy_parameters(),
            "validity_predictor": [p for p in self.actor.validity_predictor.parameters() if p.requires_grad],
            "state_critic": [p for p in self.critic.state_critic.parameters() if p.requires_grad],
            "obs_critic": [p for p in self.critic.obs_critic.parameters() if p.requires_grad],
        }

    def evaluate_policy(self, obs_chw: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Đánh giá phân phối chính sách `[B, N, 7, 13, 13] -> (masked_logits, raw_logits, validity_logits, effective_mask)` `[B, N, 21]`."""
        batch_size, num_agents = obs_chw.shape[:2]
        obs_flat = obs_chw.reshape(batch_size * num_agents, *obs_chw.shape[2:])
        masked_logits_flat, raw_logits_flat, validity_logits_flat, effective_mask_flat = self.actor.forward_components(obs_flat)
        return (
            masked_logits_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
            raw_logits_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
            validity_logits_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
            effective_mask_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
        )

    def get_q_values(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
    ) -> Tensor:
        """Tính toàn bộ ma trận Q `[B, N, 21]` từ Centralized Q-Critic."""
        state_vector = self.critic.state_critic(state_fine_chw, state_coarse_chw)
        return self.critic.obs_critic(obs_chw, state_vector)

    def act_and_value(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
        deterministic: bool | Tensor = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Lấy mẫu hành động `[B, N]` và tính counterfactual baseline $V^\\pi(s,o) = \\sum_a \\pi(a|o) Q(s,o,a)$."""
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
        log_probs_flat = distribution.log_prob(actions_flat)
        action_probs = torch.softmax(masked_logits_flat, dim=-1).reshape(batch_size, num_agents, NUM_ACTIONS)

        team_value, individual_value, _ = self.critic(
            obs_chw, state_fine_chw, state_coarse_chw, action_probs=action_probs
        )
        return (
            actions_flat.reshape(batch_size, num_agents),
            log_probs_flat.reshape(batch_size, num_agents),
            team_value,
            individual_value,
            effective_mask_flat.reshape(batch_size, num_agents, NUM_ACTIONS),
        )

    def get_values(
        self,
        obs_chw: Tensor,
        state_fine_chw: Tensor,
        state_coarse_chw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Trả `(team_value [B], individual_value [B, N])` theo kỳ vọng $V^\\pi = \\sum_a \\pi(a|o) Q(s,o,a)$."""
        with torch.no_grad():
            masked_logits, _, _, _ = self.evaluate_policy(obs_chw)
            action_probs = torch.softmax(masked_logits, dim=-1)
        team_value, individual_value, _ = self.critic(
            obs_chw, state_fine_chw, state_coarse_chw, action_probs=action_probs
        )
        return team_value, individual_value


def save_policy(model: MATRPOModel, path: str) -> str:
    """Xuất riêng `MATRPOActor` sang TorchScript: `obs float32 (N, 13, 13, 7) -> logits (N, 21)` hữu hạn."""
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
