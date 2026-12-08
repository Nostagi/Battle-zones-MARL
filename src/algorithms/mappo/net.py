"""Kiến trúc mạng MAPPO Baseline v2.1:
    Shared Decentralized Actor + Centralized Dual-Value Critic.
    - Visible mask: zero-out ngoài diamond quan sát + kênh mask thứ 8 (báo hiệu vùng không quan sát được).
    - 2D Sinusoidal Positional Encoding: thêm coordinate awareness vào feature map sau stem conv.
    - Dual-scale ObsFeature: nhánh global (3×3 sau Conv5×5 s=4) + nhánh local (5×5 quanh tâm).
    - Bilinear Action-conditioned Head: logits[..., a] = <trunk(obs_feat), act_emb[a]> + act_bias[a].
    - Gate fusion for IndividualValueHead.
    
Tất cả tensor bên trong PyTorch dùng bố cục channel-first (`[B, N, 7, 13, 13]` cho Obs và
`[B, 7, 45, 45]` cho Global State). Không dùng Agent ID, tọa độ toàn cục, Transformer, 2D RoPE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import battle_zones
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from src.common.utils import DEVICE

ALG_NAME = "mappo"
ALG_FAMILY = "policy-based"

OBSERVATION_SIZE = 13
OBSERVATION_CENTER = 6
OBSERVATION_CHANNELS = 7          # Kênh quan sát gốc từ môi trường
STATE_SIZE = 15
STATE_CHANNELS = 9
NUM_ACTIONS = int(battle_zones.N_ACTIONS)
ACTION_MASK_VALUE = -1e8


# --- Kernel Optimization Helpers ---
def setup_kernel_optimizations() -> None:
    """Bật cuDNN autotune (`benchmark`) và TF32 theo API hiện đại của PyTorch 2.x."""
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True


def _to_channels_last(module: nn.Module) -> nn.Module:
    """Chuyển trọng số Conv2d sang memory format `channels_last`."""
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            child.to(memory_format=torch.channels_last)
    return module


def init_orthogonal(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    """Khởi tạo Orthogonal cho Conv2d/Linear với bias bằng 0."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


def move_hwc_to_chw(observation: Tensor) -> Tensor:
    """Chuyển tensor từ channel-last `(..., H, W, C)` sang channel-first `(..., C, H, W)`."""
    return observation.movedim(-1, -3).contiguous()


def _build_sinusoidal_pe_2d(channels: int, size: int) -> Tensor:
    """Xây dựng 2D Sinusoidal Positional Encoding `[1, channels, size, size]`.

    Yêu cầu `channels % 4 == 0`. Chia kênh làm 2 nửa: nửa đầu mã hoá trục dọc (row),
    nửa sau mã hoá trục ngang (col). Mỗi nửa dùng sin/cos ở `channels // 4` tần số khác nhau,
    biên độ trong `[-1, 1]` (chuẩn ViT).
    """
    if channels % 4 != 0:
        raise ValueError(
            f"Sinusoidal 2D PE yêu cầu channels % 4 == 0, nhận {channels}."
        )
    half = channels // 2
    quarter = channels // 4
    pos = torch.arange(size, dtype=torch.float32)
    omega = torch.arange(quarter, dtype=torch.float32) / max(quarter, 1)
    omega = 1.0 / (10000.0 ** omega)                           # [quarter]
    angles = pos[:, None] * omega[None, :]                     # [size, quarter]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)  # [size, half]

    pe = torch.zeros(1, channels, size, size)
    pe[0, :half, :, :] = emb.T.unsqueeze(-1)                   # row embedding, broadcast theo cột
    pe[0, half:, :, :] = emb.T.unsqueeze(-2)                   # col embedding, broadcast theo hàng
    return pe


@dataclass
class MAPPONetworkConfig:
    """Cấu hình kiến trúc MAPPO Baseline v2.1."""

    obs_channels: int = 32
    state_channels: int = 64
    num_residual_blocks: int = 2
    obs_embed_dim: int = 128
    state_embed_dim: int = 128
    actor_hidden_dims: tuple[int, ...] = (128,)
    action_embed_dim: int = 64                 # Số chiều embedding của action (bilinear)
    critic_hidden_dims: tuple[int, ...] = (128, 64)
    mask_moves_into_walls: bool = True
    mask_empty_attacks: bool = True
    use_channels_last: bool = True
    use_visible_mask: bool = True              # Bật visible mask + kênh mask
    use_2d_sinusoidal_pe: bool = True          # Bật 2D Sinusoidal PE
    local_crop_radius: int = 2                 # Bán kính crop nhánh local (→ (2r+1)²)


# --- Components ---
class ResidualBlock(nn.Module):
    """Khối Residual CNN 2D cơ bản giữ nguyên kích thước không gian (`3x3`, `padding=1`)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = init_orthogonal(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.conv2 = init_orthogonal(nn.Conv2d(channels, channels, kernel_size=3, padding=1))

    def forward(self, inputs: Tensor) -> Tensor:
        output = F.relu(inputs)
        output = F.relu(self.conv1(output), inplace=True)
        output = self.conv2(output)
        return F.relu(inputs + output, inplace=True)


class ActionMasker(nn.Module):
    """Tính mặt nạ hành động hợp lệ `M_i in {0, 1}^21` hoàn toàn từ local observation."""

    def __init__(self, mask_moves_into_walls: bool = True, mask_empty_attacks: bool = True):
        super().__init__()
        self.mask_moves_into_walls = bool(mask_moves_into_walls)
        self.mask_empty_attacks = bool(mask_empty_attacks)

        move_offsets = list(battle_zones.env.MOVE_OFFSETS)
        attack_offsets = list(battle_zones.env.ATTACK_OFFSETS)
        self.stay_index = move_offsets.index((0, 0))

        self.register_buffer(
            "_move_rows",
            torch.tensor([OBSERVATION_CENTER + dy for _, dy in move_offsets], dtype=torch.long),
        )
        self.register_buffer(
            "_move_cols",
            torch.tensor([OBSERVATION_CENTER + dx for dx, _ in move_offsets], dtype=torch.long),
        )
        self.register_buffer(
            "_attack_rows",
            torch.tensor([OBSERVATION_CENTER + dy for _, dy in attack_offsets], dtype=torch.long),
        )
        self.register_buffer(
            "_attack_cols",
            torch.tensor([OBSERVATION_CENTER + dx for dx, _ in attack_offsets], dtype=torch.long),
        )

    @torch.no_grad()
    def compute_valid_mask(self, observation_chw: Tensor) -> Tensor:
        if self.mask_moves_into_walls:
            move_valid = observation_chw[..., 0, self._move_rows, self._move_cols] <= 0.5
        else:
            move_valid = torch.ones(
                (*observation_chw.shape[:-3], len(self._move_rows)),
                dtype=torch.bool,
                device=observation_chw.device,
            )
        move_valid[..., self.stay_index] = True

        if self.mask_empty_attacks:
            attack_valid = observation_chw[..., 3, self._attack_rows, self._attack_cols] > 0.5
        else:
            attack_valid = torch.ones(
                (*observation_chw.shape[:-3], len(self._attack_rows)),
                dtype=torch.bool,
                device=observation_chw.device,
            )
        return torch.cat([move_valid, attack_valid], dim=-1)

    @staticmethod
    def apply_mask(logits: Tensor, action_mask: Tensor | None) -> Tensor:
        if action_mask is None:
            return logits
        if not torch.jit.is_tracing() and action_mask.shape != logits.shape:
            raise ValueError(
                f"action_mask shape {tuple(action_mask.shape)} không khớp logits {tuple(logits.shape)}."
            )
        boolean_mask = action_mask.bool()
        return logits.masked_fill(~boolean_mask, ACTION_MASK_VALUE)


# --- Encoder (Vectorize Representation, Dual-scale) ---
class ObsEncoder(nn.Module):
    """Shared Local Observation Encoder (v3.0).

    Pipeline:
        obs `[..., 7, 13, 13]`
        → zero-out ngoài diamond + concat mask channel → `[..., 8, 13, 13]`
        → stem Conv3×3 → ReLU → `[..., 32, 13, 13]`
        → + 2D Sinusoidal PE (masked) → `[..., 32, 13, 13]`
        → residual blocks → `[..., 32, 13, 13]`
        → nhánh global: Conv5×5 s=4 → `[..., 32, 3, 3]` → flatten → Linear → `[..., 128]`
        → nhánh local:  crop `[4:9, 4:9]` → `[..., 32, 5, 5]` → Conv3×3 → flatten → Linear → `[..., 128]`
        → sum → `[..., 128]`
    """

    def __init__(
        self,
        in_channels: int = OBSERVATION_CHANNELS,
        channels: int = 32,
        num_residual_blocks: int = 2,
        embed_dim: int = 128,
        use_channels_last: bool = True,
        use_visible_mask: bool = True,
        use_2d_sinusoidal_pe: bool = True,
        local_crop_radius: int = 2,
    ):
        super().__init__()
        self.in_channels = int(in_channels)                    # kênh gốc từ env (7)
        self.channels = int(channels)
        self.num_residual_blocks = int(num_residual_blocks)
        self.embed_dim = int(embed_dim)
        self.use_channels_last = bool(use_channels_last)
        self.use_visible_mask = bool(use_visible_mask)
        self.use_2d_sinusoidal_pe = bool(use_2d_sinusoidal_pe)
        self.local_crop_radius = int(local_crop_radius)

        # (1) Diamond visible mask: |i-6| + |j-6| <= 6, buffer [1, 1, 13, 13]
        if self.use_visible_mask:
            diamond_radius = OBSERVATION_SIZE // 2
            mask_2d = torch.zeros(OBSERVATION_SIZE, OBSERVATION_SIZE)
            for i in range(OBSERVATION_SIZE):
                for j in range(OBSERVATION_SIZE):
                    if abs(i - OBSERVATION_CENTER) + abs(j - OBSERVATION_CENTER) <= diamond_radius:
                        mask_2d[i, j] = 1.0
            self.register_buffer(
                "_visible_mask",
                mask_2d.view(1, 1, OBSERVATION_SIZE, OBSERVATION_SIZE),
            )

        # (2) 2D Sinusoidal PE (masked by visible region if both enabled, giữ sẵn ở channels_last)
        if self.use_2d_sinusoidal_pe:
            pe = _build_sinusoidal_pe_2d(self.channels, OBSERVATION_SIZE)  # [1, C, H, W]
            if self.use_visible_mask:
                pe = pe * self._visible_mask                                # chỉ PE trong diamond
            if self.use_channels_last:
                pe = pe.to(memory_format=torch.channels_last)
            self.register_buffer("_pe", pe)

        # (3) Stem conv: nhận in_channels gốc + 1 kênh mask (nếu visible mask bật)
        stem_in = self.in_channels + (1 if self.use_visible_mask else 0)
        self.stem = nn.Sequential(
            init_orthogonal(nn.Conv2d(stem_in, self.channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )

        # (4) Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(self.channels) for _ in range(self.num_residual_blocks)]
        )

        # (5) Nhánh global 
        self.global_tail = nn.Sequential(
            init_orthogonal(nn.Conv2d(self.channels, self.channels, kernel_size=5, stride=4, padding=0)),
            nn.ReLU(inplace=True),
        )
        global_flat_dim = self.channels * 3 * 3
        self.proj_global = nn.Sequential(
            nn.Flatten(),
            init_orthogonal(nn.Linear(global_flat_dim, self.embed_dim)),
            nn.ReLU(inplace=True),
        )

        # (6) Nhánh local: crop (2r+1)² quanh tâm → Conv3×3 → flatten → Linear
        crop_size = 2 * self.local_crop_radius + 1
        self.local_conv = init_orthogonal(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)
        )
        self.local_act = nn.ReLU(inplace=True)
        local_flat_dim = self.channels * crop_size * crop_size
        self.proj_local = nn.Sequential(
            nn.Flatten(),
            init_orthogonal(nn.Linear(local_flat_dim, self.embed_dim)),
            nn.ReLU(inplace=True),
        )

        if self.use_channels_last:
            _to_channels_last(self.stem)
            _to_channels_last(self.res_blocks)
            _to_channels_last(self.global_tail)
            # Bỏ local_conv ra khỏi channels_last: spatial 5x5 nhỏ, regular format nhanh hơn

    def _prepare_input(self, flat_chw: Tensor) -> Tensor:
        """Zero-out ngoài diamond và ghép kênh mask trong 1 lần cấp phát duy nhất."""
        if not self.use_visible_mask:
            return flat_chw
        batch = flat_chw.shape[0]
        out = flat_chw.new_empty(
            batch,
            self.in_channels + 1,
            flat_chw.shape[-2],
            flat_chw.shape[-1],
        )
        out[:, : self.in_channels].copy_(flat_chw)
        out[:, : self.in_channels].mul_(self._visible_mask)
        out[:, self.in_channels :].copy_(self._visible_mask)
        return out

    def forward(self, observation: Tensor) -> Tensor:
        """Mã hoá observation: 5D `[B, N, 7, 13, 13] -> [B, N, 128]` hoặc 4D `[N, 7, 13, 13] -> [N, 128]`."""
        is_5d = observation.ndim == 5
        if is_5d:
            batch_size, num_agents, channels, height, width = observation.shape
            flat = observation.reshape(batch_size * num_agents, channels, height, width)
        elif observation.ndim == 4:
            flat = observation
        else:
            raise ValueError(
                f"ObsEncoder kỳ vọng tensor 4D hoặc 5D, nhận shape {tuple(observation.shape)}."
            )

        # Mask channel + zero-out ngoài diamond
        x = self._prepare_input(flat)                                     # [B*N, 8, 13, 13]
        if self.use_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        # Stem
        x = self.stem(x)                                                  # [B*N, 32, 13, 13]

        # + 2D Sinusoidal PE (cả x và _pe đều ở channels_last nên không cần re-contiguous)
        if self.use_2d_sinusoidal_pe:
            x = x + self._pe                                              # broadcast [1, 32, 13, 13]

        # Residual blocks
        x = self.res_blocks(x)                                            # [B*N, 32, 13, 13]

        # Nhánh global
        g = self.global_tail(x)                                           # [B*N, 32, 3, 3]
        g = self.proj_global(g)                                           # [B*N, embed_dim]

        # Nhánh local (regular contiguous format cho spatial 5x5)
        r = self.local_crop_radius
        c = OBSERVATION_CENTER
        local = x[:, :, c - r : c + r + 1, c - r : c + r + 1].contiguous()  # [B*N, 32, 2r+1, 2r+1]
        local = self.local_act(self.local_conv(local))
        local = self.proj_local(local)                                      # [B*N, embed_dim]

        # Kết hợp
        features = g + local                                              # [B*N, embed_dim]

        if is_5d:
            return features.reshape(batch_size, num_agents, self.embed_dim)
        return features


class StateEncoder(nn.Module):
    """Global State Encoder: `[B, 9, 45, 45] -> Pool 3x3 (Avg+Max) [B, 14, 15, 15] -> Residual CNN -> GAP -> [B, 128]`."""

    def __init__(
        self,
        in_channels: int = STATE_CHANNELS,
        channels: int = 64,
        num_residual_blocks: int = 2,
        embed_dim: int = 128,
        use_channels_last: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.num_residual_blocks = int(num_residual_blocks)
        self.embed_dim = int(embed_dim)
        self.use_channels_last = bool(use_channels_last)

        residual_blocks = [ResidualBlock(self.channels) for _ in range(self.num_residual_blocks)]
        self.cnn = nn.Sequential(
            init_orthogonal(nn.Conv2d(self.in_channels, self.channels, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            *residual_blocks,
        )
        if self.use_channels_last:
            _to_channels_last(self.cnn)

        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            init_orthogonal(nn.Linear(self.channels, self.embed_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, state: Tensor) -> Tensor:
        if self.use_channels_last:
            state = state.contiguous(memory_format=torch.channels_last)
        return self.proj(self.cnn(state))


# --- Actor & Critic ---
class BilinearActionHead(nn.Module):
    """Bilinear action-conditioned head.

    `logits[..., a] = <trunk(obs_feat), action_emb[a]> + action_bias[a]`

    Trunk là MLP từ `obs_dim` qua `hidden_dims` xuống `action_embed_dim`.
    Action embedding học được, mỗi hành động một vector — cho phép tái sử dụng tham số
    giữa các action tương tự (e.g., `move_up`/`move_down`, `attack_ne`/`attack_sw`).

    Chi phí: `O(B·N·A·action_embed_dim)` — có thể cải tiến lên MLP per action.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: tuple[int, ...] = (128,),
        action_embed_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_embed_dim = int(action_embed_dim)
        self.num_actions = int(num_actions)

        trunk_layers: list[nn.Module] = []
        previous_dim = self.obs_dim
        for hidden_dim in hidden_dims:
            trunk_layers.append(init_orthogonal(nn.Linear(previous_dim, int(hidden_dim))))
            trunk_layers.append(nn.ReLU(inplace=True))
            previous_dim = int(hidden_dim)
        # Output chiếu xuống action_embed_dim với gain nhỏ → logits khởi đầu gần 0 (ổn định PPO)
        trunk_layers.append(init_orthogonal(nn.Linear(previous_dim, self.action_embed_dim), gain=0.01))
        self.trunk = nn.Sequential(*trunk_layers)

        self.action_emb = nn.Embedding(self.num_actions, self.action_embed_dim)
        nn.init.orthogonal_(self.action_emb.weight, gain=0.1)

        self.action_bias = nn.Parameter(torch.zeros(self.num_actions))

    def forward(self, observation_features: Tensor) -> Tensor:
        """`[..., obs_dim] -> logits [..., num_actions]` (chưa áp mask)."""
        q = self.trunk(observation_features)                 # [..., action_embed_dim]
        k = self.action_emb.weight                           # [num_actions, action_embed_dim]
        return torch.matmul(q, k.transpose(-1, -2)) + self.action_bias


class Actor(nn.Module):
    """Decentralized Actor (v3.0) với Bilinear Action-conditioned Head."""

    def __init__(
        self,
        obs_encoder: ObsEncoder,
        action_masker: ActionMasker,
        hidden_dims: tuple[int, ...] = (128,),
        action_embed_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.obs_encoder = obs_encoder
        self.action_masker = action_masker
        self.hidden_dims = tuple(hidden_dims)
        self.action_embed_dim = int(action_embed_dim)
        self.num_actions = int(num_actions)

        self.head = BilinearActionHead(
            obs_dim=obs_encoder.embed_dim,
            hidden_dims=self.hidden_dims,
            action_embed_dim=self.action_embed_dim,
            num_actions=self.num_actions,
        )

    def forward_features(
        self,
        observation_features: Tensor,
        action_mask: Tensor | None = None,
    ) -> Tensor:
        """Actor head từ features đã có: `[..., embed_dim] -> logits [..., num_actions]` (đã áp mask)."""
        logits = self.head(observation_features)
        return ActionMasker.apply_mask(logits, action_mask)

    def forward(self, observation_hwc: Tensor) -> Tensor:
        """Hợp đồng TorchPolicy: obs_hwc `[N, 13, 13, 7] -> logits [N, 21]` hữu hạn."""
        observation_chw = move_hwc_to_chw(observation_hwc)
        action_mask = self.action_masker.compute_valid_mask(observation_chw)
        observation_features = self.obs_encoder(observation_chw)
        return self.forward_features(observation_features, action_mask)

    def distribution(
        self, observation_features: Tensor, action_mask: Tensor | None = None
    ) -> Categorical:
        logits = self.forward_features(observation_features, action_mask)
        return Categorical(logits=logits)

    def act(
        self,
        observation_features: Tensor,
        action_mask: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        logits = self.forward_features(observation_features, action_mask)
        log_probs_all = logits.log_softmax(dim=-1)
        probs = log_probs_all.exp()
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = Categorical(probs=probs, validate_args=False).sample()
        log_prob = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_probs_all).sum(dim=-1)
        return actions, log_prob, entropy

    def evaluate_actions(
        self,
        observation_features: Tensor,
        actions: Tensor,
        action_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        distribution = self.distribution(observation_features, action_mask)
        return distribution.log_prob(actions.long()), distribution.entropy()


class TeamValueHead(nn.Module):
    """Team Value Head: `[B, 128] -> [B, 1]` đánh giá lợi ích tập thể từ Global State."""

    def __init__(self, state_encoder: StateEncoder, hidden_dims: tuple[int, ...] = (128, 64)):
        super().__init__()
        head_layers: list[nn.Module] = []
        previous_dim = state_encoder.embed_dim
        for hidden_dim in hidden_dims:
            head_layers.append(init_orthogonal(nn.Linear(previous_dim, int(hidden_dim))))
            head_layers.append(nn.ReLU(inplace=True))
            previous_dim = int(hidden_dim)
        head_layers.append(init_orthogonal(nn.Linear(previous_dim, 1), gain=1.0))
        self.net = nn.Sequential(*head_layers)

    def forward(self, state_features: Tensor) -> Tensor:
        return self.net(state_features)


class IndividualValueHead(nn.Module):
    """Individual Value Head với gate fusion giữa state (global) và obs (local) features.

    Mỗi agent học một cổng `g = σ(MLP([state, obs])) ∈ [0, 1]` quyết định tỉ lệ đóng góp
    của hai nguồn vào value:
        `fused = [g · state_features, (1 - g) · observation_features]`
    Cho phép critic thích nghi mức độ tin cậy global vs local theo từng agent / tình huống
    (ví dụ: khi obs bị che khuất nhiều → gate dịch về phía state).
    """

    def __init__(
        self,
        state_encoder: StateEncoder,
        obs_encoder: ObsEncoder,
        hidden_dims: tuple[int, ...] = (128, 64),
    ):
        super().__init__()
        head_layers: list[nn.Module] = []
        previous_dim = state_encoder.embed_dim + obs_encoder.embed_dim
        for hidden_dim in hidden_dims:
            head_layers.append(init_orthogonal(nn.Linear(previous_dim, int(hidden_dim))))
            head_layers.append(nn.ReLU(inplace=True))
            previous_dim = int(hidden_dim)
        head_layers.append(init_orthogonal(nn.Linear(previous_dim, 1), gain=1.0))
        self.net = nn.Sequential(*head_layers)

        # Gate fusion
        fused_dim = state_encoder.embed_dim + obs_encoder.embed_dim
        self.gate = nn.Sequential(
            init_orthogonal(nn.Linear(fused_dim, 64)),
            nn.ReLU(inplace=True),
            init_orthogonal(nn.Linear(64, 1), gain=1.0),
        )

    def forward(self, state_features: Tensor, observation_features: Tensor) -> Tensor:
        num_agents = observation_features.shape[1]
        broadcast_state = state_features.unsqueeze(1).expand(-1, num_agents, -1)  # [B, N, 128]

        # Gate per-agent (scalar) điều khiển tỉ lệ state vs obs
        gate = torch.sigmoid(
            self.gate(torch.cat([broadcast_state, observation_features], dim=-1))
        )  # [B, N, 1]
        joint_features = torch.cat(
            [gate * broadcast_state, (1.0 - gate) * observation_features], dim=-1
        )  # [B, N, 256]

        return self.net(joint_features)                                          # [B, N, 1]


class DualValueCritic(nn.Module):
    """Centralized Dual-Value Critic liên kết trực tiếp `StateEncoder` và `ObsEncoder`."""

    def __init__(
        self,
        state_encoder: StateEncoder,
        obs_encoder: ObsEncoder,
        hidden_dims: tuple[int, ...] = (128, 64),
    ):
        super().__init__()
        self.state_encoder = state_encoder
        self.obs_encoder = obs_encoder
        self.hidden_dims = tuple(hidden_dims)

        self.team_head = TeamValueHead(state_encoder, self.hidden_dims)
        self.individual_head = IndividualValueHead(state_encoder, obs_encoder, self.hidden_dims)

    def forward_features(
        self, state_features: Tensor, observation_features: Tensor
    ) -> tuple[Tensor, Tensor]:
        team_values = self.team_head(state_features)
        individual_values = self.individual_head(state_features, observation_features)
        return team_values, individual_values

    def forward(self, state_chw: Tensor, observation_chw: Tensor) -> tuple[Tensor, Tensor]:
        state_features = self.state_encoder(state_chw)
        observation_features = self.obs_encoder(observation_chw)
        return self.forward_features(state_features, observation_features)


class MAPPOModel(nn.Module):
    """Tổng hợp MAPPO Baseline v3.0 với duy nhất 1 `ObsEncoder` dùng chung cho Actor và Dual-Value Critic."""

    def __init__(self, config: MAPPONetworkConfig | None = None):
        super().__init__()
        self.net_config = config or MAPPONetworkConfig()

        self.obs_encoder = ObsEncoder(
            in_channels=OBSERVATION_CHANNELS,
            channels=self.net_config.obs_channels,
            num_residual_blocks=self.net_config.num_residual_blocks,
            embed_dim=self.net_config.obs_embed_dim,
            use_channels_last=self.net_config.use_channels_last,
            use_visible_mask=self.net_config.use_visible_mask,
            use_2d_sinusoidal_pe=self.net_config.use_2d_sinusoidal_pe,
            local_crop_radius=self.net_config.local_crop_radius,
        )
        self.state_encoder = StateEncoder(
            in_channels=STATE_CHANNELS,
            channels=self.net_config.state_channels,
            num_residual_blocks=self.net_config.num_residual_blocks,
            embed_dim=self.net_config.state_embed_dim,
            use_channels_last=self.net_config.use_channels_last,
        )
        self.action_masker = ActionMasker(
            mask_moves_into_walls=self.net_config.mask_moves_into_walls,
            mask_empty_attacks=self.net_config.mask_empty_attacks,
        )

        self.actor = Actor(
            obs_encoder=self.obs_encoder,
            action_masker=self.action_masker,
            hidden_dims=self.net_config.actor_hidden_dims,
            action_embed_dim=self.net_config.action_embed_dim,
            num_actions=NUM_ACTIONS,
        )
        self.critic = DualValueCritic(
            state_encoder=self.state_encoder,
            obs_encoder=self.obs_encoder,
            hidden_dims=self.net_config.critic_hidden_dims,
        )

    def optimize_for_training(self, use_compile: bool = True) -> "MAPPOModel":
        setup_kernel_optimizations()
        if use_compile and hasattr(torch, "compile") and not hasattr(self.obs_encoder, "_orig_mod"):
            # Compile encoders & critic heads dùng khi train; giữ nguyên self.actor.obs_encoder cho save_policy().
            compiled_obs = torch.compile(self.obs_encoder, mode="default")
            compiled_state = torch.compile(self.state_encoder, mode="default")
            self.obs_encoder = compiled_obs
            self.state_encoder = compiled_state
            self.critic.obs_encoder = compiled_obs
            self.critic.state_encoder = compiled_state
            self.critic.team_head = torch.compile(self.critic.team_head, mode="default")
            self.critic.individual_head = torch.compile(self.critic.individual_head, mode="default")
        return self

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Tách 3 nhóm tham số rời nhau (`shared`, `actor`, `critic`) để tránh trùng lặp trong optimizer."""
        return {
            "shared": [
                parameter for parameter in self.obs_encoder.parameters() if parameter.requires_grad
            ],
            "actor": [
                parameter for parameter in self.actor.head.parameters() if parameter.requires_grad
            ],
            "critic": [
                parameter
                for module in (self.state_encoder, self.critic.team_head, self.critic.individual_head)
                for parameter in module.parameters()
                if parameter.requires_grad
            ],
        }

    def act(
        self,
        observation_chw: Tensor,
        action_mask: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if action_mask is None:
            action_mask = self.action_masker.compute_valid_mask(observation_chw)
        observation_features = self.obs_encoder(observation_chw)
        return self.actor.act(
            observation_features, action_mask=action_mask, deterministic=deterministic
        )

    def act_and_value(
        self,
        observation_chw: Tensor,
        state_chw: Tensor,
        action_mask: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if action_mask is None:
            action_mask = self.action_masker.compute_valid_mask(observation_chw)
        observation_features = self.obs_encoder(observation_chw)
        state_features = self.state_encoder(state_chw)
        actions, log_probs, _ = self.actor.act(
            observation_features, action_mask=action_mask, deterministic=deterministic
        )
        team_values, individual_values = self.critic.forward_features(
            state_features, observation_features
        )
        return (
            actions,
            log_probs,
            team_values.squeeze(-1),
            individual_values.squeeze(-1),
            action_mask,
        )

    def get_values(self, observation_chw: Tensor, state_chw: Tensor) -> tuple[Tensor, Tensor]:
        team_values, individual_values = self.critic(state_chw, observation_chw)
        return team_values.squeeze(-1), individual_values.squeeze(-1)

    def evaluate_actions(
        self,
        observation_chw: Tensor,
        state_chw: Tensor,
        actions: Tensor,
        action_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if action_mask is None:
            action_mask = self.action_masker.compute_valid_mask(observation_chw)
        observation_features = self.obs_encoder(observation_chw)
        state_features = self.state_encoder(state_chw)
        log_probs, entropy = self.actor.evaluate_actions(
            observation_features, actions, action_mask=action_mask
        )
        team_values, individual_values = self.critic.forward_features(
            state_features, observation_features
        )
        return (
            log_probs,
            entropy,
            team_values.squeeze(-1),
            individual_values.squeeze(-1),
        )


def save_policy(model: MAPPOModel, path: str) -> str:
    """Xuất `model.actor` sang TorchScript phi tập trung `float32 (N, 13, 13, 7) -> (N, 21)`."""
    assert not hasattr(model.actor.obs_encoder, "_orig_mod"), (
        "actor.obs_encoder không được là bản compiled — kiểm tra lại optimize_for_training()."
    )
    was_training = model.training
    model.actor.cpu().eval()
    with torch.no_grad():
        traced = torch.jit.trace(
            model.actor,
            torch.zeros(2, OBSERVATION_SIZE, OBSERVATION_SIZE, OBSERVATION_CHANNELS),
        )
    torch.jit.save(traced, path)
    model.to(DEVICE)
    model.train(was_training)
    return path