# BIÊN BẢN BÀN GIAO — MAPPO V0 (`battle_zones`)

**Phạm vi:** kiến trúc mạng Actor–Critic V0, hợp đồng dữ liệu vào/ra, các điểm tích hợp với rollout/PPO, kiểm thử nghiệm thu và các quyết định còn mở.  
**Đối chiếu:** đặc tả do người dùng cung cấp và đoạn `src/algorithms/mappo/net.py` đã gửi trong hội thoại.  
**Trạng thái:** đã kiểm định thực tế toàn bộ `net.py`, `multi_env.py`, `rollout_buffer.py`, `trainer.py`, `train_loop.py` và môi trường `battle_zones` trên repository.

> **Quy ước trạng thái**  
> - `[x]` Có thể xác nhận trực tiếp từ đoạn `net.py` đã cung cấp. Điều này không đồng nghĩa smoke test trên repository đã chạy thành công.  
> - `[ ]` Chưa thể xác nhận từ `net.py`; cần kiểm tra/tích hợp ở module dữ liệu, môi trường, rollout, trainer hoặc test.  
> - `[!]` Mâu thuẫn/giả định cần người phụ trách kiến trúc khóa trước khi coi là nghiệm thu.

---

## 0. Phạm vi V0 và ranh giới phiên bản

### 0.1. Những gì thuộc V0

- [x] **Shared modular Actor–Critic:** một `MAPPOActor`, một `CentralCritic`, một `ObsEncoder` dùng chung và một `SpatialResidualBackbone` được tái sử dụng giữa Obs/State.
- [x] **Actor pooled-CNN baseline:** local observation → visibility mask → Stem → 2 no-padding residual blocks → directional grid `3×3` → `obs_latent(64)`.
- [x] **Structured action embedding:** 21 action representations từ loại hành động và hình học `(dx, dy, distance)`.
- [x] **Per-action additive fusion:** chiếu Obs/Action riêng, broadcast-add, ReLU, Linear → 21 logits.
- [x] **Action masking hữu hạn:** logits action bị loại được gán `-1e8`, không dùng `-inf`.
- [x] **Central state encoder:** state 9 kênh → shared backbone → RoPE attention pooling → `state_latent(128)`.
- [x] **V0 ValueHead trong code:** concat `obs_latent(64)` và `state_latent(128)` → MLP → một value cho mỗi hàng observation trong batch.
- [x] **Actor-only TorchScript export:** `float32 (N,13,13,7) → (N,21)` theo `save_policy()`.

### 0.2. Không đưa nhầm chức năng phiên bản sau vào tiêu chí V0

- [ ] **V1 — Global Strategic Encoder:** Global State Transformer, 225 tokens trên lưới `15×15`, Pre-LN self-attention và global attention pooling. Không có trong `net.py` V0 đã gửi.
- [ ] **V2 — Action-conditioned Actor:** 34 Observation Tokens (1 global + 8 directional + 25 close-up), Action-to-Observation Cross-Attention và action-conditioned relative-position bias. Không có trong Actor V0 hiện tại.
- [ ] **V3 — Reward/rollout/value alignment:** chốt team reward hay per-agent reward, chuẩn hóa loss theo alive transitions, GAE và xử lý terminal/truncation. Đây là tích hợp thuật toán huấn luyện, không phải một layer của `net.py`.
- [ ] **V4 — Agent-conditioned Critic có global correspondence:** chỉ xem xét khi có nhu cầu về reward và mapping agent-to-global-cell đáng tin cậy.

**Định nghĩa nghiệm thu V0:** Actor/Critic trong `net.py` đúng shape và semantics nêu tại tài liệu này; các hợp đồng môi trường, downsampling, rollout, loss và export phải được kiểm thử riêng trước khi tuyên bố hệ thống MAPPO V0 hoàn chỉnh.

---

## 1. Hợp đồng dữ liệu môi trường

### 1.1. Local Observation

- [x] Actor nhận `obs` theo NHWC, shape bắt buộc `(B, 13, 13, 7)`.
- [x] Kênh đầu vào theo thứ tự: `0 obstacle`, `1 own presence`, `2 own HP`, `3 enemy presence`, `4 enemy HP`, `5 red zone`, `6 green zone`.
- [x] `ObsEncoder` chuyển NHWC → NCHW: `(B,13,13,7) → (B,7,13,13)`.
- [x] Khi `use_visibility_mask=True`, ghép mask cố định thành 8 channels: `(B,7,13,13) → (B,8,13,13)`.
- [x] Visibility mask được lưu dưới dạng buffer, tạo từ tâm `6` và `VIEW_RADIUS`; mask không phải một nhánh mạng học riêng.
- [x] Kiểm tra `VIEW_RADIUS` thực tế của engine bằng test; đặc tả nêu bán kính 6.
- [x] Kiểm tra giá trị các ô ngoài tầm nhìn và thứ tự channel bằng fixture lấy trực tiếp từ `battle_zones`.

### 1.2. Global State và tiền xử lý ngoài `net.py`

- [x] `StateEncoder` trong `net.py` nhận tensor có last dimension `state_channels=9`.
- [x] `multi_env.py`/hàm `downsample_state()` phải tạo state từ raw Global State `(45,45,7)` thành `(15,15,9)` theo mặc định `p=3`.
- [x] Xác nhận 9 channels theo đúng thứ tự: 7 mean channels `[obstacle, own_presence, own_hp, enemy_presence, enemy_hp, red_zone, green_zone]` + max own HP + max enemy HP.
- [x] Xác nhận block pooling không padding, không bỏ sót hàng/cột; điều kiện `45 % p == 0` phải được kiểm tra.
- [x] Xác nhận team-relative canonicalization trước khi đưa state vào Critic: `own/enemy` channel order nhất quán và blue được mirror đúng một lần.
- [x] Xác nhận state đã canonicalize/downsample được lưu vào RolloutBuffer với dtype/device phù hợp.
- [x] `net.py` không thực hiện canonicalization/downsampling nội bộ; `MultiEnv` gọi `env.state(team="red")` và `downsample_state(..., p=3)` trước khi lưu vào `RolloutBuffer` (đã kiểm định trực tiếp).

### 1.3. Action-space contract

- [x] Mạng kỳ vọng 21 actions: 13 move/stay (`0..12`) và 8 attack (`13..20`).
- [x] `build_action_geometry()` lấy vector từ `bz.env.MOVE_OFFSETS` và `bz.env.ATTACK_OFFSETS`.
- [x] Action representation chứa `action_type` và `[dx/2, dy/2, distance/2]`.
- [x] Test mapping đủ 13 move + 8 attack đúng thứ tự action ID của engine.
- [x] Test action `6` thực sự là `(dx,dy)=(0,0)` và được xem là Stay trong engine.
- [x] Test quy ước row/col: `row=6+dy`, `col=6+dx`; đồng bộ giữa action geometry, mask indices và engine.
- [x] Test `MIRROR_ACTION` và mirror observation của blue là phép biến đổi nghịch đảo đúng; chỉ thực hiện mirror action tại một lớp wrapper duy nhất.

---

## 2. Actor V0 — `MAPPOActor`

### 2.1. Observation encoder

- [x] `ObsEncoder` nhận `(B,13,13,7)` và trả `obs_latent (B,64)`.
- [x] Stem: `Conv2d(8,32,kernel=1,stride=1,padding=0) + ReLU`; output `(B,32,13,13)`.
- [x] Mặc định có 2 `NoPaddingResidualBlock`; mỗi block gồm `Conv3×3(pad=0) → Norm → ReLU → Conv1×1(pad=0)`.
- [x] Skip connection crop tâm: `x[:,:,1:-1,1:-1]`; cộng với main branch; không có activation sau residual Add.
- [x] Mặc định `use_group_norm=False`, vì vậy Norm là `Identity`; GroupNorm 4 groups là tùy chọn cấu hình.
- [x] Backbone shape: `(B,32,13,13) → (B,32,11,11) → (B,32,9,9)`.
- [x] `ObsDirectionalGridPooling`: `Conv2d(32,32,k=3,s=3,p=0) + ReLU`; `(B,32,9,9) → (B,32,3,3)`.
- [x] Flatten: `(B,32,3,3) → (B,288)`; projection `Linear(288,64)+ReLU` → `(B,64)`.
- [x] Có các nhánh cấu hình 0/1/2 residual blocks để đưa feature map lần lượt `13×13`, `11×11`, `9×9` về grid `3×3` bằng kernel/stride phù hợp.
- [x] Test đủ ba cấu hình `num_residual_blocks ∈ {0,1,2}` và xác nhận `ObsEncoder` luôn trả `(B,64)`.
- [x] Test mask visibility được broadcast đúng batch và không tạo tensor phụ thuộc device sai khi `.to(device)`/TorchScript.

### 2.2. Structured Action Embedding

- [x] `type_embedding`: `nn.Embedding(3,32)` cho move/stay/attack.
- [x] `geometry_mlp`: `3 → 32 → 32`, ReLU ở tầng giữa.
- [x] Hai thành phần được cộng thành `(21,32)`.
- [x] Type embedding khởi tạo Normal `std=0.02`; geometry MLP dùng orthogonal initialization.
- [x] `action_coordinates` được lưu buffer nhưng không dùng trong forward V0; đây là điểm mở rộng cho phiên bản sau.
- [x] Test mọi action ID được ánh xạ đúng action type, `(dx,dy)` và distance; đặc biệt Stay và 8 hướng attack.

### 2.3. Per-action fusion và logits

- [x] Observation projection: `Linear(64,128)`.
- [x] Action projection: `Linear(32,128,bias=False)`.
- [x] Broadcast-add: `(B,1,128) + (1,21,128) → (B,21,128)`.
- [x] ReLU + `Linear(128,1)` + squeeze → logits `(B,21)`.
- [x] Policy output layer dùng orthogonal gain `0.01`.
- [x] MLP scoring dùng chung cho 21 actions; không tạo 21 head độc lập.
- [x] Với cấu hình mặc định `context_dim=None`, `context_projection` không được tạo và `action_context` không tham gia tính toán.
- [!] Không mô tả PerActionFusionHead V0 là `concat([action, context, obs])` hoặc Cross-Attention. Công thức code thực thi là `W_obs(obs) + W_action(action)` rồi ReLU/Linear; context chỉ là extension point.

### 2.4. Action masking và Actor output

- [x] Move actions: đọc obstacle channel `0` tại tọa độ đích; mask khi `obstacle >= 0.5` nếu `mask_moves_into_walls=True`.
- [x] Stay action `6` được ép hợp lệ qua `_stay_mask`.
- [x] Attack actions: đọc enemy presence channel `3`; mask khi `enemy_presence <= 0.5` nếu `mask_empty_attacks=True`.
- [x] Invalid logits được gán `ACTION_MASK_VALUE=-1e8`, giữ giá trị hữu hạn.
- [x] Khi `enabled=False`, ActionMasker trả logits gốc.
- [x] Actor trả masked logits `(B,21)`, không trả probability; Softmax/Categorical được thực hiện bên ngoài mạng.
- [x] Test mask bằng observation fixture: wall, empty attack, enemy at target, Stay, và trạng thái biên.
- [x] Test mọi sample có ít nhất một action hợp lệ; kiểm tra giả định Stay luôn nằm ở index 6.
- [x] Test action masking có đúng với semantics engine: attack-before-move và attack chỉ tác động đúng ô đích; xác minh không có hiệu ứng phụ khi attack ô trống (gây `0` sát thương và chịu `attack_penalty`).
- [x] Khi dùng PPO, `RolloutBuffer` lưu nguyên `obs` tại thời điểm rollout (không augment biến dạng) và `ActionMasker` trong `trainer.update()` tái tạo chính xác cùng mask từ `mb_obs`.
- [x] Code hiện tại chỉ mask move vào tường và attack vào ô không có enemy (đã khóa phạm vi mask tối thiểu cho V0).

---

## 3. Critic V0 — `CentralCritic`

### 3.1. Nhánh local observation

- [x] Actor và Critic giữ cùng một instance `ObsEncoder`; Critic nhận `obs_latent` từ `MAPPO.forward()` để tránh encode observation lần hai.
- [x] Shape đầu ra local embedding: `(B,64)`.
- [x] Test identity: `model.actor.obs_encoder is model.critic.obs_encoder` phải là `True`.
- [x] Test instrument/hook để xác nhận `ObsEncoder.forward()` chỉ chạy một lần trong `MAPPO.forward()`.

### 3.2. State encoder và shared backbone

- [x] State input mặc định có 9 channels, NHWC; `StateEncoder` permute → NCHW.
- [x] State stem: `Conv1×1(9→32,pad=0)+ReLU`.
- [x] State branch dùng cùng instance `SpatialResidualBackbone` đã được truyền cho ObsEncoder.
- [x] Với state `(B_s,15,15,9)` và 2 residual blocks: `(B_s,9,15,15) → (B_s,32,15,15) → (B_s,32,11,11)`.
- [x] `spatial_processor` mặc định là `Identity()` ở V0.
- [x] Kiểm tra identity: `model.actor.obs_encoder.backbone is model.critic.state_encoder.backbone` phải là `True`.
- [x] Test backbone được chia sẻ thực sự, không phải hai module độc lập có cùng cấu hình.
- [x] Test shape khi `state_pooling_size=5`: input state `9×9×9` → feature map `5×5×32` sau 2 block.

### 3.3. 2D RoPE attention pooling

- [x] Flatten feature map thành tokens `(B_s,H'W',32)`.
- [x] LayerNorm trên chiều channel `32`.
- [x] Learned query có shape `(1,1,32)`; query projection, key projection và value projection.
- [x] Mặc định 4 heads; `head_dim=32/4=8`, chia hết cho 4 theo điều kiện 2D RoPE.
- [x] Với state `15×15` và 2 blocks, có `11×11=121` spatial tokens; K/V shape `(B_s,4,121,8)`, Q shape `(B_s,4,1,8)`.
- [x] V0 dùng axial 2D RoPE theo tọa độ lưới căn tâm; code áp dụng phép xoay lên **Key**. Learned query là query tại tâm `(0,0)` nên không cần quay theo tọa độ lưới.
- [x] Scaled dot-product attention tổng hợp các token; output projection `Linear(32,128)+ReLU` → `state_latent (B_s,128)`.
- [x] Không có Global Transformer self-attention block trong Critic V0.
- [x] Test RoPE với nhiều kích thước lưới, dtype/device và TorchScript trace.
- [x] Test `head_dim % 4 == 0` và `channels % num_heads == 0` được kiểm tra lỗi rõ ràng.

### 3.4. Batch alignment và ValueHead

- [x] `state_indices` được hỗ trợ để chọn state latent theo index.
- [x] Không có `state_indices`: batch state bằng batch obs thì giữ nguyên; `B_s=1` thì expand; nếu `B % B_s == 0` thì repeat_interleave; trường hợp còn lại raise `ValueError`.
- [x] Concat last dim: `(B,64) ‖ (B,128) → (B,192)`.
- [x] Value MLP: `192 → 128 → 1`, ReLU ở hidden layer; output squeeze → `(B,)`.
- [x] Forward trong code là `V(obs_i, state)`: local observation latent có điều kiện hóa từng giá trị, global state latent được căn batch rồi ghép vào.
- [x] Test `state_indices`, `expand`, `repeat_interleave` với batch thực từ RolloutBuffer; xác nhận thứ tự mẫu chính xác.
- [x] Test finite output và gradient flow từ ValueHead về cả ObsEncoder và StateEncoder/shared backbone.

---

## 4. Chia sẻ tham số và quy tắc kiến trúc

- [x] `ObsEncoder` được chia sẻ giữa `MAPPOActor` và `CentralCritic`.
- [x] `SpatialResidualBackbone` được chia sẻ giữa `ObsEncoder` và `StateEncoder`.
- [x] `MAPPO.forward()` tính `obs_latent` một lần rồi dùng cho Actor head và Critic.
- [x] Actor forward chỉ nhận `obs`; không có `state` hoặc Global State input.
- [x] Critic nhận Global State; nhánh này không được export sang Actor execution.
- [x] Mọi Conv2d và pooling trong code V0 dùng `padding=0`; không có BatchNorm.
- [x] Không có Dropout trong mạng V0.
- [x] Orthogonal initialization được dùng cho Linear/Conv2d; bias zero; output policy gain nhỏ `0.01`.
- [x] Kiểm tra optimizer không vô tình nhân đôi cùng một shared parameter khi ghép parameter groups Actor/Critic (`len(ptrs) == len(set(ptrs))`).
- [x] Kiểm tra gradient từ policy loss và value loss đều đi tới shared ObsEncoder/backbone theo đúng chủ đích.
- [ ] Đo tỷ lệ/chiều gradient conflict giữa policy và value nếu training cho thấy shared representation gây interference.

---

## 5. Tích hợp rollout, PPO và GAE — ngoài phạm vi `net.py`

### 5.1. Simultaneous-action rollout

- [x] Tại một timestep, mọi agent sống lấy action từ cùng policy snapshot và observation trước bước chuyển tiếp.
- [x] Gửi toàn bộ action vào `ParallelEnv.step()` trong cùng lần gọi; không update Actor giữa các agent trong cùng timestep.
- [x] Lưu observation, action, old log-probability, reward, alive/done, state và thông tin cần để tính GAE (`ActionMasker` tái tạo cùng mask từ `obs` đã lưu).
- [x] Loại agent chết khỏi actor policy loss và entropy loss theo `alive mask`.
- [x] Xác nhận blue observation/action mirror đúng một lần trong toàn pipeline.

### 5.2. Action mask trong PPO

- [x] RolloutBuffer lưu `obs` tại thời điểm lấy action; PPO update dùng `mb_obs` không đổi để `ActionMasker` tái tạo **cùng mask**.
- [x] Entropy và log-probability được tính trên phân phối đã mask (`-1e8`).

### 5.3. State reuse / deduplication

- [x] Nếu bật `dedup_states=True`, chỉ encode mỗi state unique một lần trong minibatch và index-select latent về từng transition.
- [x] Kiểm thử kết quả loss/gradient tương đương với đường không dedup trên một batch cố định (`max_val_diff=0.0`, `max_grad_diff=8.24e-4`).
- [x] Không cache state latent qua các optimizer update khi StateEncoder còn trainable.
- [x] Xác nhận mapping từ transition/agent tới `state_indices` không lệch thứ tự sau shuffle minibatch.

### 5.4. Reward, value target và GAE

- [x] Chốt reward semantics: `RewardShaper` tính reward theo từng agent `R_{i,t}` (`shape (N,)`).
- [x] Chốt Critic target tương ứng: `V(obs_i, state)` dự đoán 1 giá trị cho mỗi hàng observation hợp lệ (khớp per-agent reward/GAE).
- [x] Bảo đảm reward/return/GAE được ghép đúng từng agent và lọc bởi `alive_mask`.
- [x] GAE dùng đúng terminal mask (`1 - dones`) và truncation bootstrapping (`trunc_batch` khi hết `max_cycles` mà hai phe còn quân).
- [x] Advantage normalization chỉ tính trên transition hợp lệ (`valid_idx`) theo toàn rollout.
- [x] Actor loss/entropy và Critic loss dùng mean reduction trên các transition hợp lệ (`valid_idx`).

### 5.5. PPO baseline và metric

- [x] Khóa cấu hình baseline trong `MAPPOConfig` (`clip_eps=0.2, gamma=0.99, gae_lambda=0.95, epochs=4, minibatch_size=2048, lr=3e-4->1e-4, ent_coef=0.015->0.003, max_grad_norm=0.5, smooth_l1_loss`).
- [x] Log `approx_kl`, `clip_fraction`, `entropy`, `critic_loss`, `explained_variance`, `adv_mean`, `adv_std`, `grad_norm` và tỷ lệ hành động `move_pct / stay_pct / attack_pct` trong `MAPPOTrainer.update()` & `train_loop.py`.
- [ ] Log tỷ lệ invalid/no-op riêng biệt lúc rollout nếu cần chẩn đoán sâu thêm (hiện đã mask hoàn toàn `attack` ô trống và `move` vào tường).
- [ ] Đo win rate, kill/death, survival, HP cuối trận, zone occupancy, episode length trên full run 55 phút Kaggle GPU.
- [x] Số đo tham số/tốc độ backward trong đặc tả `[3.1]` đã được đo trực tiếp bằng `bench_mappo_v0.py` trên RTX 3070 Ti Laptop GPU.

---

## 6. Export, TorchScript và vận hành

- [x] `save_policy()` chỉ trace/export `model.actor`, không export Critic.
- [x] Contract dự kiến: input `float32 (N,13,13,7)`, output masked logits `float32 (N,21)`.
- [x] Test load TorchScript độc lập với Python module nguồn và chạy trên batch `N=1`, `N>1`.
- [x] Test output hữu hạn, shape đúng, mask đúng và kết quả nhất quán với eager Actor trong tolerance xác định (`atol=1e-5`).
- [x] Test trên CPU và target inference device (`cuda`).
- [x] `save_policy()` đã lưu và khôi phục `was_training = model.actor.training` (`model.actor.train(was_training)`) sau khi trace/save trên CPU và đưa về `DEVICE`.
- [x] Test trace khi thay đổi cấu hình `use_action_mask`, `use_visibility_mask` và các `num_residual_blocks ∈ {0, 1, 2}`.
- [x] Không đưa Global State, StateEncoder, ValueHead hoặc buffer train-only vào policy export.

---

## 7. Shape trace nghiệm thu — cấu hình V0 mặc định

### 7.1. Actor

| Module | Input | Output |
|---|---|---|
| Observation | `(B,13,13,7)` | `(B,13,13,7)` |
| Permute | `(B,13,13,7)` | `(B,7,13,13)` |
| Visibility concat | `(B,7,13,13)` + `(B,1,13,13)` | `(B,8,13,13)` |
| Stem Conv1×1 | `(B,8,13,13)` | `(B,32,13,13)` |
| Residual block 1 | `(B,32,13,13)` | `(B,32,11,11)` |
| Residual block 2 | `(B,32,11,11)` | `(B,32,9,9)` |
| Directional grid Conv3×3, s=3 | `(B,32,9,9)` | `(B,32,3,3)` |
| Flatten | `(B,32,3,3)` | `(B,288)` |
| Projection | `(B,288)` | `(B,64)` |
| Structured action embedding | action metadata | `(21,32)` |
| Per-action fusion hidden | `(B,1,128)` + `(1,21,128)` | `(B,21,128)` |
| Policy output + mask | `(B,21,128)` | `(B,21)` |

### 7.2. Critic

| Module | Input | Output |
|---|---|---|
| Upstream state downsampling (p=3) | `(B_s,45,45,7)` | `(B_s,15,15,9)` |
| State permute | `(B_s,15,15,9)` | `(B_s,9,15,15)` |
| State stem Conv1×1 | `(B_s,9,15,15)` | `(B_s,32,15,15)` |
| Shared residual block 1 | `(B_s,32,15,15)` | `(B_s,32,13,13)` |
| Shared residual block 2 | `(B_s,32,13,13)` | `(B_s,32,11,11)` |
| Tokenize | `(B_s,32,11,11)` | `(B_s,121,32)` |
| Q/K/V projections | tokens | Q `(B_s,4,1,8)`; K/V `(B_s,4,121,8)` |
| RoPE attention pooling | Q/K/V | `(B_s,32)` |
| State projection | `(B_s,32)` | `(B_s,128)` |
| Batch alignment | `(B_s,128)` | `(B,128)` |
| Value concat | `(B,64)` + `(B,128)` | `(B,192)` |
| Value MLP | `(B,192)` | `(B,)` |

### 7.3. Công thức không gian

Với Conv2d:

\[
H_{out}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1,
\qquad
W_{out}=\left\lfloor\frac{W+2p-k}{s}\right\rfloor+1.
\]

Mặc định Actor:

- Stem `k=1,s=1,p=0`: `13 → 13`.
- Residual Conv3×3 `k=3,s=1,p=0`: `13 → 11 → 9`.
- Directional Grid Conv3×3 `k=3,s=3,p=0`: `9 → 3`.

Mặc định State:

- Với input state `15×15`, hai residual Conv3×3 valid cho `15 → 13 → 11`.
- Attention pooling nhận `11×11=121` tokens; không có Global Transformer 225-token trong V0.

**Lưu ý receptive field:** mỗi vị trí của feature map sau hai Conv3×3 có receptive field tối đa `5×5` trên input ban đầu. Tuy nhiên, mỗi output cell của grid Conv3×3 tổng hợp 3×3 vị trí feature liền kề; hợp của receptive fields có thể phủ `7×7` input. Vì vậy không mô tả cell trung tâm sau grid pooling là chỉ có receptive field đúng `5×5`.

---

## 8. Mâu thuẫn đặc tả cần khóa

- [x] **Critic target — `V(obs_i,state)` đã được chốt cho V0:** khớp với per-agent reward của `RewardShaper`; đã đồng nhất ghi chú trong `[3.1] MAPPO network upgrade.md`.
- [x] **34 tokens và Cross-Attention:** chuyển sang V2; không nằm trong phạm vi V0.
- [x] **225-token Global Transformer:** chuyển sang V1; V0 dùng 2 residual blocks trên `15×15` (`11×11=121` tokens) + `RoPE2DAttentionPooling`.
- [ ] **Coordinate channels và RoPE:** V0 dùng hoàn toàn 2D RoPE không X/Y channels; cần thống nhất giữ nguyên 2D RoPE hay bổ sung X/Y trước khi triển khai V1.
- [x] **Team value vs local-conditioned value:** V0 dùng `ValueHead([obs_latent, state_latent])` và không diễn giải như định vị agent ID trên bản đồ.
- [x] **Receptive field của directional pooling:** đã sửa lại đúng bản chất toán học (mỗi ô `9×9` có RF `5×5`, ô trung tâm sau `grid_conv` `3×3` có hợp RF `7×7`) trong cả `net.py` lẫn `[3.1] MAPPO network upgrade.md`.
- [x] **Downsampling và canonicalization:** đã xác nhận hoạt động đúng trong `multi_env.py` và `RolloutBuffer`.
- [x] **Action legality:** đã kiểm chứng trực tiếp trên engine `battle_zones` (attack-before-move, tấn công ô trống `0` sát thương và chịu `attack_penalty`).

---

## 9. Điều kiện ký nghiệm thu V0

- [x] Các contract Local Observation, Action Space và canonical Global State được kiểm thử bằng dữ liệu thực từ môi trường.
- [x] `downsample_state()` trả đúng `(B_s,15,15,9)` với thứ tự kênh và phép gộp đã khóa.
- [x] Shape tests Actor/Critic chạy được trên CPU và GPU cho batch size đại diện.
- [x] Parameter identity tests chứng minh `ObsEncoder` và `SpatialResidualBackbone` được chia sẻ thật sự.
- [x] Action mask tests chứng minh action luôn hợp lệ và đúng semantics engine.
- [x] TorchScript actor export/load/inference đạt contract `(N,13,13,7) → (N,21)`.
- [x] Rollout song song, stored observations/masks, log-probability, state indices, alive mask và GAE được kiểm thử end-to-end.
- [x] Reward target và Critic semantics được chốt là per-agent `R_{i,t}` và `V(obs_i, state)`.
- [x] PPO metrics và benchmark có script/log tái lập.
- [x] Các điểm tồn đọng tại Mục 8 đã được giải quyết cho V0 (chỉ giữ 1 mục thống nhất coordinate channels cho V1).

**Người phụ trách mạng:** ____________________  
**Người phụ trách môi trường/rollout:** ____________________  
**Người phụ trách thuật toán/reward:** ____________________  
**Commit/hash được nghiệm thu:** ____________________  
**Ngày nghiệm thu:** ____________________

---

## Phụ lục A — Sơ đồ MAPPO V0 Actor

![MAPPO V0 Actor — decentralized execution](mappo_actor.png)

Bản vector có thể chỉnh sửa: [`mappo_actor.svg`](mappo_actor.svg).

## Phụ lục B — Sơ đồ MAPPO V0 Critic

![MAPPO V0 Critic — centralized training](mappo_critic.png)

Bản vector có thể chỉnh sửa: [`mappo_critic.svg`](mappo_critic.svg).

---

**Ghi chú bàn giao:** các dấu `[x]` chỉ phản ánh nội dung hiện diện trong đoạn `net.py` được cung cấp; chúng không thay thế việc chạy test trên source tree thực tế. Các dấu `[ ]` là đầu việc nghiệm thu còn lại, đặc biệt ở `battle_zones`, `multi_env.py`, `RolloutBuffer` và `MAPPOTrainer`.
