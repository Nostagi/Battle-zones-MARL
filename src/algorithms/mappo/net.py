"""Kiến trúc mạng MAPPO V0 theo nhóm module trong một tệp duy nhất (`src/algorithms/mappo/net.py`).

Cấu trúc gồm 6 nhóm thành phần tách biệt rõ ràng để dễ lắp ráp và thay thế theo lộ trình V0 -> V1 -> V2:
1. Hình học môi trường, khởi tạo trực giao & Action Masking (`ActionMasker`).
2. Rotary Positional Embedding 2D (`RotaryEmbedding2D`).
3. Khối mạng cốt lõi tuyệt đối không padding (`NoPaddingResidualBlock`, `SpatialResidualBackbone`,
   `ObsDirectionalGridPooling`, `MeanMaxSpatialPooling`, `RoPE2DAttentionPooling`).
4. Bộ mã hóa `ObsEncoder` và `StateEncoder` dùng chung `SpatialResidualBackbone`.
5. Đầu ra Policy (`StructuredActionEmbedding`, `PerActionFusionHead`) và Value (`ValueHead`).
6. Lắp ráp MAPPO (`MAPPONetworkConfig`, `MAPPOActor`, `CentralCritic`, `MAPPO`, `save_policy`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import battle_zones as bz
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.utils import DEVICE

ALG_NAME = "mappo"
ALG_FAMILY = "policy-based"

# ==============================================================================
# Nhóm 1: Hình học môi trường, khởi tạo trực giao & Action Masking
# ==============================================================================
OBSERVATION_SIZE = 13
OBSERVATION_CENTER = 6
OBSERVATION_CHANNELS = 7
VIEW_RADIUS = int(bz.env.VIEW_RADIUS)
ACTION_MASK_VALUE = -1e8  # Giá trị hữu hạn theo hợp đồng TorchScript (tuyệt đối không dùng -inf)


def init_orthogonal(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    """Khởi tạo Orthogonal cho Linear/Conv2d với bias bằng 0."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


def build_visibility_mask(
    observation_size: int = OBSERVATION_SIZE,
    radius: int = VIEW_RADIUS,
) -> torch.Tensor:
    """Tạo mặt nạ hình học tầm nhìn cố định dạng tròn `(1, 1, H, W)` khớp môi trường `battle_zones`."""
    center = observation_size // 2
    offset = torch.arange(observation_size, dtype=torch.float32) - float(center)
    mask = ((offset[:, None] ** 2 + offset[None, :] ** 2) <= float(radius * radius) + 1e-8).float()
    return mask.unsqueeze(0).unsqueeze(0)


def build_action_geometry() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Xây dựng bảng đặc trưng hình học cho 21 hành động của `battle_zones`.

    Trả về:
    - `action_types`: `int64 (21,)` — `0`: move, `1`: stay (action 6), `2`: attack (13..20).
    - `action_geometry`: `float32 (21, 3)` — `[dx / 2.0, dy / 2.0, distance / 2.0]`.
    - `action_coordinates`: `float32 (21, 2)` — tọa độ tương đối `[dy, dx]` (sẵn sàng cho V2 RoPE 2D).
    """
    move_offsets = list(bz.env.MOVE_OFFSETS)
    attack_offsets = list(bz.env.ATTACK_OFFSETS)
    all_offsets = move_offsets + attack_offsets
    max_displacement = 2.0

    action_types: list[int] = []
    action_geometry: list[list[float]] = []
    action_coordinates: list[list[float]] = []
    for index, (dx, dy) in enumerate(all_offsets):
        if index < len(move_offsets):
            action_type = 1 if (dx == 0 and dy == 0) else 0
        else:
            action_type = 2
        distance = math.hypot(float(dx), float(dy))
        action_types.append(action_type)
        action_geometry.append([float(dx) / max_displacement, float(dy) / max_displacement, distance / max_displacement])
        action_coordinates.append([float(dy), float(dx)])

    return (
        torch.tensor(action_types, dtype=torch.long),
        torch.tensor(action_geometry, dtype=torch.float32),
        torch.tensor(action_coordinates, dtype=torch.float32),
    )


class ActionMasker(nn.Module):
    """Che hành động chắc chắn vô hiệu từ Obs `(B, 13, 13, 7)` bằng giá trị hữu hạn `-1e8`.

    - Move (`0..12`): chỉ che khi ô đích là tường tĩnh (`obstacle > 0.5`); action `6` (Stay) luôn hợp lệ.
    - Attack (`13..20`): che khi ô lân cận đích không có địch (`enemy_presence <= 0.5`),
      an toàn 100% vì engine C++ thực thi `do_attack()` trước `do_move()`.
    """

    def __init__(
        self,
        enabled: bool = True,
        mask_moves_into_walls: bool = True,
        mask_empty_attacks: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.mask_moves_into_walls = bool(mask_moves_into_walls)
        self.mask_empty_attacks = bool(mask_empty_attacks)

        move_rows = [OBSERVATION_CENTER + dy for dx, dy in bz.env.MOVE_OFFSETS]
        move_cols = [OBSERVATION_CENTER + dx for dx, dy in bz.env.MOVE_OFFSETS]
        attack_rows = [OBSERVATION_CENTER + dy for dx, dy in bz.env.ATTACK_OFFSETS]
        attack_cols = [OBSERVATION_CENTER + dx for dx, dy in bz.env.ATTACK_OFFSETS]

        self.register_buffer("_move_rows", torch.tensor(move_rows, dtype=torch.long))
        self.register_buffer("_move_cols", torch.tensor(move_cols, dtype=torch.long))
        self.register_buffer("_attack_rows", torch.tensor(attack_rows, dtype=torch.long))
        self.register_buffer("_attack_cols", torch.tensor(attack_cols, dtype=torch.long))

        stay_mask = torch.zeros((1, 13), dtype=torch.bool)
        stay_mask[0, 6] = True
        self.register_buffer("_stay_mask", stay_mask)

    def compute_valid_mask(self, obs: torch.Tensor) -> torch.Tensor:
        """Trả về mặt nạ bool `(B, 21)` cho các hành động hợp lệ (an toàn thiết bị khi trace TorchScript)."""
        if self.mask_moves_into_walls:
            valid_moves = obs[:, self._move_rows, self._move_cols, 0] < 0.5
        else:
            valid_moves = torch.ones_like(obs[:, self._move_rows, self._move_cols, 0], dtype=torch.bool)
        # Bảo đảm action 6 (Stay) luôn hợp lệ tại mọi trạng thái (dùng buffer để không khóa device khi trace)
        valid_moves = valid_moves | self._stay_mask

        if self.mask_empty_attacks:
            valid_attacks = obs[:, self._attack_rows, self._attack_cols, 3] > 0.5
        else:
            valid_attacks = torch.ones_like(obs[:, self._attack_rows, self._attack_cols, 3], dtype=torch.bool)

        return torch.cat([valid_moves, valid_attacks], dim=-1)

    def forward(self, logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return logits
        valid_mask = self.compute_valid_mask(obs)
        return logits.masked_fill(~valid_mask, ACTION_MASK_VALUE)


# ==============================================================================
# Nhóm 2: Rotary Positional Embedding 2D (2D RoPE)
# ==============================================================================
class RotaryEmbedding2D(nn.Module):
    """2D Axial Rotary Positional Embedding dùng thuần số thực (`cos`/`sin`), tương thích TorchScript.

    Chia `head_dim` (bội số của 4) thành hai nửa xoay độc lập theo trục Y (`row`) và trục X (`col`).
    Dùng chung cho V0 (`RoPE2DAttentionPooling`), V1 (State Transformer) và V2 (Action Cross-Attention).
    """

    def __init__(self, head_dim: int, base: float = 100.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim phải chia hết cho 4 cho 2D RoPE, nhận được {head_dim}")
        self.head_dim = int(head_dim)
        self.half_dim = self.head_dim // 2
        self.base = float(base)

        inverse_frequency = 1.0 / (
            self.base ** (torch.arange(0, self.half_dim, 2, dtype=torch.float32) / float(self.half_dim))
        )
        self.register_buffer("inverse_frequency", inverse_frequency)

    def compute_coordinate_cos_sin(
        self,
        coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tính `(cos_y, sin_y, cos_x, sin_x)` cho tọa độ `coordinates (..., 2)` theo thứ tự `[y, x]`."""
        inv_freq = self.inverse_frequency.type_as(coordinates)
        angle_y = coordinates[..., 0:1] * inv_freq
        angle_x = coordinates[..., 1:2] * inv_freq
        return angle_y.cos(), angle_y.sin(), angle_x.cos(), angle_x.sin()

    def compute_grid_cos_sin(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tính `(cos_y, sin_y, cos_x, sin_x)` kích thước `(1, 1, H*W, head_dim//4)` cho lưới 2D căn tâm."""
        # Dùng cumsum trên buffer để không khóa cứng `device` nếu được gọi bên trong TorchScript trace
        base_buf = self.inverse_frequency.to(dtype=dtype)
        ys = (torch.cumsum(torch.ones_like(base_buf[:1]).expand(height), dim=0) - 1.0) - 0.5 * float(height - 1)
        xs = (torch.cumsum(torch.ones_like(base_buf[:1]).expand(width), dim=0) - 1.0) - 0.5 * float(width - 1)
        grid_y = ys[:, None].expand(height, width).reshape(-1)
        grid_x = xs[None, :].expand(height, width).reshape(-1)
        coordinates = torch.stack([grid_y, grid_x], dim=-1)
        cos_y, sin_y, cos_x, sin_x = self.compute_coordinate_cos_sin(coordinates)
        return (
            cos_y.unsqueeze(0).unsqueeze(0),
            sin_y.unsqueeze(0).unsqueeze(0),
            cos_x.unsqueeze(0).unsqueeze(0),
            sin_x.unsqueeze(0).unsqueeze(0),
        )

    @staticmethod
    def apply_rotary(
        tensor: torch.Tensor,
        cos_y: torch.Tensor,
        sin_y: torch.Tensor,
        cos_x: torch.Tensor,
        sin_x: torch.Tensor,
    ) -> torch.Tensor:
        """Áp dụng phép xoay 2D lên tensor `(B, num_heads, L, head_dim)`."""
        part_y, part_x = tensor.chunk(2, dim=-1)
        y1, y2 = part_y.chunk(2, dim=-1)
        x1, x2 = part_x.chunk(2, dim=-1)
        rotated_y = torch.cat([y1 * cos_y - y2 * sin_y, y1 * sin_y + y2 * cos_y], dim=-1)
        rotated_x = torch.cat([x1 * cos_x - x2 * sin_x, x1 * sin_x + x2 * cos_x], dim=-1)
        return torch.cat([rotated_y, rotated_x], dim=-1)

    def apply_to_grid(self, tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Áp dụng 2D RoPE lên chuỗi token phẳng `(B, num_heads, H*W, head_dim)`."""
        cos_y, sin_y, cos_x, sin_x = self.compute_grid_cos_sin(height, width, tensor.device, tensor.dtype)
        return self.apply_rotary(tensor, cos_y, sin_y, cos_x, sin_x)

    def apply_to_coordinates(self, tensor: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Áp dụng 2D RoPE lên chuỗi token `(B, num_heads, L, head_dim)` với tọa độ `coordinates (L, 2)`."""
        cos_y, sin_y, cos_x, sin_x = self.compute_coordinate_cos_sin(coordinates.type_as(tensor))
        return self.apply_rotary(
            tensor,
            cos_y.unsqueeze(0).unsqueeze(0),
            sin_y.unsqueeze(0).unsqueeze(0),
            cos_x.unsqueeze(0).unsqueeze(0),
            sin_x.unsqueeze(0).unsqueeze(0),
        )


# ==============================================================================
# Nhóm 3: Khối mạng cốt lõi tuyệt đối không padding (Residual Backbone & Pooling)
# ==============================================================================
class NoPaddingResidualBlock(nn.Module):
    """Residual block tuyệt đối không padding (`padding=0`).

    - Nhánh chính: `Conv3x3(stride=1, pad=0) -> Norm -> ReLU -> Conv1x1(pad=0)`.
    - Nhánh tắt (identity skip): cắt viền 1 ô mỗi phía `x[:, :, 1:-1, 1:-1]` để giữ đúng tâm đối xứng.
    - Kích thước không gian: `(B, C, H, W) -> (B, C, H - 2, W - 2)`.
    """

    def __init__(self, channels: int, use_group_norm: bool = False, num_groups: int = 4):
        super().__init__()
        self.conv_spatial = init_orthogonal(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0),
            gain=math.sqrt(2.0),
        )
        self.normalization = nn.GroupNorm(num_groups, channels) if use_group_norm else nn.Identity()
        self.activation = nn.ReLU()
        self.conv_pointwise = init_orthogonal(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
            gain=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv_pointwise(self.activation(self.normalization(self.conv_spatial(x))))
        skip = x[:, :, 1:-1, 1:-1]
        return skip + residual


class SpatialResidualBackbone(nn.Module):
    """Chuỗi `NoPaddingResidualBlock` dùng chung tham số giữa `ObsEncoder` và `StateEncoder`.

    Mỗi block giảm kích thước không gian đi 2 mỗi chiều (`padding=0`):
    - Với 2 block: Obs `13x13 -> 11x11 -> 9x9`, State `15x15 -> 13x13 -> 11x11` (hoặc `9x9 -> 5x5`).
    """

    def __init__(
        self,
        channels: int = 32,
        num_residual_blocks: int = 2,
        use_group_norm: bool = False,
        num_groups: int = 4,
    ):
        super().__init__()
        self.channels = int(channels)
        self.num_residual_blocks = int(num_residual_blocks)
        self.spatial_shrink = 2 * self.num_residual_blocks
        self.blocks = nn.ModuleList(
            [
                NoPaddingResidualBlock(channels, use_group_norm=use_group_norm, num_groups=num_groups)
                for _ in range(num_residual_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class ObsDirectionalGridPooling(nn.Module):
    """Nén bản đồ đặc trưng Obs về lưới `3x3` (8 hướng + 1 ô trung tâm), tuyệt đối không padding.

    - Sau 2 `NoPaddingResidualBlock` (`9x9`): mỗi ô của `9x9` có receptive field `5x5` trên đầu vào `13x13`.
    - `Conv2d(C, C, kernel_size=3, stride=3, padding=0)` phủ kín 100% lưới `[0:3], [3:6], [6:9]`; ô trung tâm
      `(1, 1)` tổng hợp `3x3` vị trí quanh `(4, 4)` nên hợp receptive field trên `13x13` phủ `[3:10] x [3:10]` (`7x7`).
    - 8 ô xung quanh đại diện trực tiếp cho 8 hướng chiến thuật quanh agent.
    - Chiếu phẳng ma trận `3x3xC` sang `obs_latent` để bảo toàn phân biệt hướng trong V0.
    """

    def __init__(self, in_channels: int, output_dim: int, grid_kernel_size: int = 3, grid_stride: int = 3):
        super().__init__()
        self.grid_conv = nn.Sequential(
            init_orthogonal(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=grid_kernel_size,
                    stride=grid_stride,
                    padding=0,
                ),
                gain=math.sqrt(2.0),
            ),
            nn.ReLU(),
        )
        self.projection = nn.Sequential(
            init_orthogonal(nn.Linear(in_channels * 9, output_dim), gain=math.sqrt(2.0)),
            nn.ReLU(),
        )

    def forward_grid(self, feature_map: torch.Tensor) -> torch.Tensor:
        """Trả về lưới `3x3` (8 hướng + 1 tâm) kích thước `(B, C, 3, 3)`."""
        return self.grid_conv(feature_map)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        grid = self.forward_grid(feature_map)  # (B, C, 3, 3)
        return self.projection(grid.flatten(1))


class MeanMaxSpatialPooling(nn.Module):
    """Tổng hợp không gian không padding bằng Mean + Max pooling (dùng cho nhánh ablation)."""

    def __init__(self, in_channels: int, output_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            init_orthogonal(nn.Linear(in_channels * 2, output_dim), gain=math.sqrt(2.0)),
            nn.ReLU(),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        mean_pool = feature_map.mean(dim=(2, 3))
        max_pool = feature_map.amax(dim=(2, 3))
        return self.projection(torch.cat([mean_pool, max_pool], dim=-1))


class RoPE2DAttentionPooling(nn.Module):
    """Attention Pooling đa đầu dùng 2D RoPE để tổng hợp lưới đặc trưng State `(B, C, H, W)` thành `state_latent`.

    - Query học được đặt tại tâm bản đồ `(0, 0)` (góc xoay 0).
    - Key của từng ô `(y, x)` được xoay bằng `RotaryEmbedding2D` căn tâm, hoạt động trên mọi kích thước lưới
      (`11x11`, `5x5`, ...) mà không cần bảng Positional Embedding cố định.
    """

    def __init__(
        self,
        in_channels: int,
        output_dim: int,
        num_heads: int = 4,
        rope_base: float = 100.0,
    ):
        super().__init__()
        if in_channels % num_heads != 0:
            raise ValueError(f"in_channels={in_channels} phải chia hết cho num_heads={num_heads}")
        head_dim = in_channels // num_heads
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim={head_dim} phải chia hết cho 4 cho 2D RoPE")

        self.in_channels = int(in_channels)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

        self.normalization = nn.LayerNorm(in_channels)
        self.query = nn.Parameter(torch.randn(1, 1, in_channels) * 0.02)
        self.query_projection = init_orthogonal(nn.Linear(in_channels, in_channels), gain=1.0)
        self.key_projection = init_orthogonal(nn.Linear(in_channels, in_channels), gain=1.0)
        self.value_projection = init_orthogonal(nn.Linear(in_channels, in_channels), gain=1.0)
        self.rope = RotaryEmbedding2D(head_dim=head_dim, base=rope_base)
        self.output_projection = nn.Sequential(
            init_orthogonal(nn.Linear(in_channels, output_dim), gain=math.sqrt(2.0)),
            nn.ReLU(),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = feature_map.shape
        tokens = feature_map.flatten(2).transpose(1, 2)  # (B, H*W, C)
        tokens_norm = self.normalization(tokens)

        query = (
            self.query_projection(self.query)
            .expand(batch_size, 1, channels)
            .view(batch_size, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            self.key_projection(tokens_norm)
            .view(batch_size, height * width, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.value_projection(tokens_norm)
            .view(batch_size, height * width, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        key = self.rope.apply_to_grid(key, height, width)
        pooled = F.scaled_dot_product_attention(query, key, value)
        pooled = pooled.transpose(1, 2).reshape(batch_size, channels)
        return self.output_projection(pooled)


# ==============================================================================
# Nhóm 4: Bộ mã hóa Obs và State dùng chung SpatialResidualBackbone
# ==============================================================================
class ObsEncoder(nn.Module):
    """Bộ mã hóa Obs `(B, 13, 13, 7)` dùng chung 100% giữa Actor và Critic.

    Luồng không padding:
    - Ghép mặt nạ tầm nhìn cố định (`13x13`) thành 8 kênh (nếu `use_visibility_mask=True`).
    - `stem`: `Conv1x1(8 -> C, pad=0) + ReLU` (`13x13`).
    - `backbone`: dùng chung `SpatialResidualBackbone` (`13x13 -> 9x9` với 2 block, hoặc `13x13 -> 11x11` với 1 block).
    - `pooling`: `ObsDirectionalGridPooling` -> lưới `3x3` (8 hướng + 1 ô trung tâm) -> `obs_latent`.
    """

    def __init__(
        self,
        backbone: SpatialResidualBackbone,
        obs_latent_dim: int = 64,
        use_visibility_mask: bool = True,
    ):
        super().__init__()
        self.use_visibility_mask = bool(use_visibility_mask)
        in_channels = OBSERVATION_CHANNELS + (1 if self.use_visibility_mask else 0)
        self.register_buffer("visibility_mask_input", build_visibility_mask(OBSERVATION_SIZE, VIEW_RADIUS))

        self.stem = nn.Sequential(
            init_orthogonal(
                nn.Conv2d(in_channels, backbone.channels, kernel_size=1, stride=1, padding=0),
                gain=math.sqrt(2.0),
            ),
            nn.ReLU(),
        )
        self.backbone = backbone

        # Tự chọn kích thước kernel để bảo đảm lưới đầu ra luôn đúng 3x3 (8 hướng + 1 tâm), tuyệt đối không padding:
        # - Sau 2 block (9x9):  kernel=3, stride=3 -> (9 - 3)/3 + 1 = 3 ([0:3], [3:6], [6:9])
        # - Sau 1 block (11x11): kernel=5, stride=3 -> (11 - 5)/3 + 1 = 3 ([0:5], [3:8], [6:11])
        # - Sau 0 block (13x13): kernel=5, stride=4 -> (13 - 5)/4 + 1 = 3 ([0:5], [4:9], [8:13])
        feature_size = OBSERVATION_SIZE - backbone.spatial_shrink
        if feature_size == 9:
            grid_kernel_size, grid_stride = 3, 3
        elif feature_size == 11:
            grid_kernel_size, grid_stride = 5, 3
        elif feature_size == 13:
            grid_kernel_size, grid_stride = 5, 4
        else:
            raise ValueError(
                f"Kích thước feature map Obs sau backbone là {feature_size}x{feature_size}, "
                "chỉ hỗ trợ 13x13, 11x11 hoặc 9x9 để nén không padding về lưới 3x3."
            )
        self.pooling = ObsDirectionalGridPooling(
            in_channels=backbone.channels,
            output_dim=obs_latent_dim,
            grid_kernel_size=grid_kernel_size,
            grid_stride=grid_stride,
        )

    def encode_feature_map(self, obs: torch.Tensor) -> torch.Tensor:
        """Trích xuất bản đồ đặc trưng không gian Obs `(B, C, H', W')` (không padding)."""
        x = obs.permute(0, 3, 1, 2).contiguous()
        if self.use_visibility_mask:
            visibility = self.visibility_mask_input.to(dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
            x = torch.cat([x, visibility], dim=1)
        return self.backbone(self.stem(x))

    def forward_with_feature_map(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Trả về `(obs_latent, obs_feature_map)` phục vụ nâng cấp V2 (Action Cross-Attention)."""
        obs_feature_map = self.encode_feature_map(obs)
        obs_latent = self.pooling(obs_feature_map)
        return obs_latent, obs_feature_map

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_latent, _ = self.forward_with_feature_map(obs)
        return obs_latent


class StateEncoder(nn.Module):
    """Bộ mã hóa State đã nén `(B, H_state, W_state, 9)` (7 mean + 2 max HP), chia sẻ `SpatialResidualBackbone`.

    Thiết kế theo khe cắm để nâng cấp V0 -> V1:
    - `stem`: `Conv1x1(9 -> C, pad=0) + ReLU`
    - `backbone`: dùng chung `SpatialResidualBackbone` không padding với `ObsEncoder`
    - `spatial_processor`: mặc định `nn.Identity()` ở V0; ở V1 cắm State Transformer dùng 2D RoPE
    - `pooling`: `RoPE2DAttentionPooling` (hoặc `MeanMaxSpatialPooling` khi ablation)
    """

    def __init__(
        self,
        backbone: SpatialResidualBackbone,
        state_channels: int = 9,
        state_latent_dim: int = 128,
        num_heads: int = 4,
        rope_base: float = 100.0,
        spatial_processor: nn.Module | None = None,
        use_rope_attention_pool: bool = True,
    ):
        super().__init__()
        self.state_channels = int(state_channels)
        self.stem = nn.Sequential(
            init_orthogonal(
                nn.Conv2d(state_channels, backbone.channels, kernel_size=1, stride=1, padding=0),
                gain=math.sqrt(2.0),
            ),
            nn.ReLU(),
        )
        self.backbone = backbone
        self.spatial_processor = spatial_processor if spatial_processor is not None else nn.Identity()
        if use_rope_attention_pool:
            self.pooling: nn.Module = RoPE2DAttentionPooling(
                in_channels=backbone.channels,
                output_dim=state_latent_dim,
                num_heads=num_heads,
                rope_base=rope_base,
            )
        else:
            self.pooling = MeanMaxSpatialPooling(backbone.channels, state_latent_dim)

    def encode_feature_map(self, state: torch.Tensor) -> torch.Tensor:
        """Trích xuất bản đồ đặc trưng không gian State `(B, C, H_state-4, W_state-4)` (không padding)."""
        x = state.permute(0, 3, 1, 2).contiguous()
        feature_map = self.backbone(self.stem(x))
        return self.spatial_processor(feature_map)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        feature_map = self.encode_feature_map(state)
        return self.pooling(feature_map)


# ==============================================================================
# Nhóm 5: Đầu ra Policy (Structured Action Fusion) & Value
# ==============================================================================
class StructuredActionEmbedding(nn.Module):
    """Biểu diễn có cấu trúc cho 21 hành động từ loại (`move`/`stay`/`attack`) và hình học `(dx, dy, dist)`."""

    def __init__(self, action_dim: int = 32):
        super().__init__()
        self.action_dim = int(action_dim)
        action_types, action_geometry, action_coordinates = build_action_geometry()
        self.register_buffer("action_types", action_types)
        self.register_buffer("action_geometry", action_geometry)
        self.register_buffer("action_coordinates", action_coordinates)

        self.type_embedding = nn.Embedding(3, action_dim)
        nn.init.normal_(self.type_embedding.weight, mean=0.0, std=0.02)

        self.geometry_mlp = nn.Sequential(
            init_orthogonal(nn.Linear(3, action_dim), gain=math.sqrt(2.0)),
            nn.ReLU(),
            init_orthogonal(nn.Linear(action_dim, action_dim), gain=1.0),
        )

    def forward(self) -> torch.Tensor:
        """Trả về ma trận `action_embeddings` kích thước `(21, action_dim)`."""
        return self.type_embedding(self.action_types) + self.geometry_mlp(self.action_geometry)


class PerActionFusionHead(nn.Module):
    """Đầu ra Policy dùng chung MLP cho 21 hành động, tương đương toán học với `MLP([e_a, obs_latent, c_a])`.

    Tách chiếu tuyến tính `W_obs(obs_latent) + W_act(e_a) [+ W_ctx(c_a)]` trước `ReLU` để giảm ~20 lần FLOPs
    so với ghép tensor `(B, 21, D_obs + D_act)`, đồng thời sẵn khe `action_context` cho V2 Cross-Attention.
    """

    def __init__(
        self,
        obs_latent_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
        context_dim: int | None = None,
        use_action_mask: bool = True,
    ):
        super().__init__()
        self.action_embedding = StructuredActionEmbedding(action_dim=action_dim)
        self.obs_projection = init_orthogonal(nn.Linear(obs_latent_dim, hidden_dim, bias=True), gain=math.sqrt(2.0))
        self.action_projection = init_orthogonal(nn.Linear(action_dim, hidden_dim, bias=False), gain=math.sqrt(2.0))
        self.context_projection = (
            init_orthogonal(nn.Linear(context_dim, hidden_dim, bias=False), gain=math.sqrt(2.0))
            if context_dim is not None
            else None
        )
        self.output_projection = init_orthogonal(nn.Linear(hidden_dim, 1), gain=0.01)
        self.action_masker = ActionMasker(enabled=use_action_mask)

    def forward(
        self,
        obs_latent: torch.Tensor,
        obs: torch.Tensor,
        action_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        action_embeddings = self.action_embedding()  # (21, action_dim)
        hidden = (
            self.obs_projection(obs_latent).unsqueeze(1)
            + self.action_projection(action_embeddings).unsqueeze(0)
        )  # (B, 21, hidden_dim)
        if action_context is not None and self.context_projection is not None:
            hidden = hidden + self.context_projection(action_context)
        logits = self.output_projection(F.relu(hidden)).squeeze(-1)  # (B, 21)
        return self.action_masker(logits, obs)


class ValueHead(nn.Module):
    """Đầu ra Critic dự đoán giá trị trạng thái `V(obs_i, state)` từ `[obs_latent, state_latent]`."""

    def __init__(self, obs_latent_dim: int = 64, state_latent_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            init_orthogonal(nn.Linear(obs_latent_dim + state_latent_dim, hidden_dim), gain=math.sqrt(2.0)),
            nn.ReLU(),
            init_orthogonal(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, obs_latent: torch.Tensor, state_latent: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([obs_latent, state_latent], dim=-1)).squeeze(-1)


# ==============================================================================
# Nhóm 6: Cấu hình & Lắp ráp MAPPO (Actor, Critic, MAPPO, save_policy)
# ==============================================================================
@dataclass
class MAPPONetworkConfig:
    """Cấu hình lắp ráp mạng MAPPO theo từng nhóm thành phần (hỗ trợ nâng cấp V0 -> V1 -> V2 và ablation)."""

    channels: int = 32                 # Số kênh dùng chung của SpatialResidualBackbone
    num_residual_blocks: int = 2       # Số NoPaddingResidualBlock (Obs 13->9->3x3, State 15->11)
    use_group_norm: bool = False       # Tùy chọn GroupNorm trong NoPaddingResidualBlock (mặc định tắt ở V0)
    use_visibility_mask: bool = True   # Kèm mặt nạ tầm nhìn cố định ở ObsEncoder
    state_channels: int = 9            # 7 kênh mean + 2 kênh max HP từ downsample_state
    obs_latent_dim: int = 64           # Chiều đặc trưng Obs (obs_latent)
    state_latent_dim: int = 128        # Chiều đặc trưng State (state_latent)
    state_attention_heads: int = 4     # Số head của RoPE2DAttentionPooling
    rope_base: float = 100.0           # Cơ số tần số của 2D RoPE cho lưới không gian nhỏ
    use_rope_attention_pool: bool = True  # True: RoPE2DAttentionPooling; False: Mean+Max pooling (ablation)
    action_dim: int = 32               # Chiều Structured Action Embedding
    action_hidden_dim: int = 128       # Chiều ẩn của PerActionFusionHead
    value_hidden_dim: int = 128        # Chiều ẩn của ValueHead
    use_action_mask: bool = True       # Bật ActionMasker hữu hạn (-1e8) cho đòn đánh ô trống & tường


class MAPPOActor(nn.Module):
    """Actor phi tập trung dùng chung `ObsEncoder` với Critic; chỉ nhận `obs (B, 13, 13, 7)`."""

    def __init__(self, obs_encoder: ObsEncoder, action_head: PerActionFusionHead):
        super().__init__()
        self.obs_encoder = obs_encoder
        self.action_head = action_head

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_latent = self.obs_encoder(obs)
        return self.action_head(obs_latent, obs)


class CentralCritic(nn.Module):
    """Centralized Critic `V(obs_i, state)` dùng chung 100% `ObsEncoder` và `SpatialResidualBackbone` với Actor."""

    def __init__(
        self,
        obs_encoder: ObsEncoder,
        state_encoder: StateEncoder,
        value_head: ValueHead,
    ):
        super().__init__()
        self.obs_encoder = obs_encoder
        self.state_encoder = state_encoder
        self.value_head = value_head

    def forward(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        obs_latent: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if obs_latent is None:
            obs_latent = self.obs_encoder(obs)
        if state.ndim == 3:
            state = state.unsqueeze(0)
        state_latent = self.state_encoder(state)

        if state_indices is not None:
            state_latent = state_latent[state_indices]
        else:
            batch_obs = obs_latent.shape[0]
            batch_state = state_latent.shape[0]
            if batch_state != batch_obs:
                if batch_state == 1:
                    state_latent = state_latent.expand(batch_obs, -1)
                elif batch_obs % batch_state == 0:
                    state_latent = state_latent.repeat_interleave(batch_obs // batch_state, dim=0)
                else:
                    raise ValueError(
                        f"Không thể khớp batch obs={batch_obs} với batch state={batch_state}"
                    )
        return self.value_head(obs_latent, state_latent)


class MAPPO(nn.Module):
    """Mạng Actor–Critic MAPPO V0 lắp ráp từ các nhóm module độc lập, tối đa hóa chia sẻ tham số."""

    def __init__(
        self,
        net_cfg: MAPPONetworkConfig | None = None,
        state_spatial_processor: nn.Module | None = None,
    ):
        super().__init__()
        cfg = net_cfg if net_cfg is not None else MAPPONetworkConfig()
        self.net_cfg = cfg

        # Backbone không padding dùng chung cho cả ObsEncoder (Actor & Critic) lẫn StateEncoder (Critic)
        self.shared_backbone = SpatialResidualBackbone(
            channels=cfg.channels,
            num_residual_blocks=cfg.num_residual_blocks,
            use_group_norm=cfg.use_group_norm,
        )
        shared_obs_encoder = ObsEncoder(
            backbone=self.shared_backbone,
            obs_latent_dim=cfg.obs_latent_dim,
            use_visibility_mask=cfg.use_visibility_mask,
        )
        state_encoder = StateEncoder(
            backbone=self.shared_backbone,
            state_channels=cfg.state_channels,
            state_latent_dim=cfg.state_latent_dim,
            num_heads=cfg.state_attention_heads,
            rope_base=cfg.rope_base,
            spatial_processor=state_spatial_processor,
            use_rope_attention_pool=cfg.use_rope_attention_pool,
        )
        action_head = PerActionFusionHead(
            obs_latent_dim=cfg.obs_latent_dim,
            action_dim=cfg.action_dim,
            hidden_dim=cfg.action_hidden_dim,
            use_action_mask=cfg.use_action_mask,
        )
        value_head = ValueHead(
            obs_latent_dim=cfg.obs_latent_dim,
            state_latent_dim=cfg.state_latent_dim,
            hidden_dim=cfg.value_hidden_dim,
        )

        self.actor = MAPPOActor(obs_encoder=shared_obs_encoder, action_head=action_head)
        self.critic = CentralCritic(
            obs_encoder=shared_obs_encoder,
            state_encoder=state_encoder,
            value_head=value_head,
        )

    def forward(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        state_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Tính ObsEncoder đúng 1 lần rồi dùng chung cho cả Actor head và Critic head
        obs_latent = self.actor.obs_encoder(obs)
        logits = self.actor.action_head(obs_latent, obs)
        values = self.critic(obs, state, obs_latent=obs_latent, state_indices=state_indices)
        return logits, values


def save_policy(model: MAPPO, path: str) -> str:
    """Xuất duy nhất nhánh Actor sang TorchScript phi tập trung `float32 (N, 13, 13, 7) -> (N, 21)`,
    đồng thời khôi phục nguyên vẹn trạng thái `training` ban đầu của Actor.
    """
    was_training = model.actor.training
    model.actor.cpu().eval()
    with torch.no_grad():
        traced = torch.jit.trace(model.actor, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    model.to(DEVICE)
    model.actor.train(was_training)
    return path
