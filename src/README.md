# Kiến trúc thư mục `src/` & Bản đồ Module ↔ Notebook

Thư mục `src/` là **nguồn sự thật (source of truth)** được tổ chức thành 2 tầng (`common/` dùng chung cho mọi thuật toán và `algorithms/<algo>/` đặc trưng cho từng thuật toán), sau đó tự động đồng bộ vào các mục `## 5` và `## 6` của từng notebook thông qua [`scripts/sync_notebooks.py`](../scripts/sync_notebooks.py).

> [!IMPORTANT]
> - **Mỗi thuật toán trong `src/algorithms/<algo>/`** chỉ gồm đúng 4 module đặc trưng: `config.py`, `net.py`, `trainer.py`, `train_loop.py`.
> - **Các biến thể Buffer** (như `RolloutBuffer`, `ReplayBuffer`, ...) nằm tại `src/common/buffers/` để từng thuật toán tự ráp buffer phù hợp.
> - **Hạ tầng bất biến** (`utils.py` khớp mục 2 notebook, không chỉnh sửa) và các module dùng chung (`custom_utils.py`, `pfsp_pool.py`, `reward_shaper.py`, `multi_env.py`) nằm trong `src/common/`.

---

## 1. Bản đồ module `src/` ↔ cell notebook (`mappo.v1.ipynb`)

Thứ tự định nghĩa trong notebook (bắt buộc giữ vì các cell chạy tuần tự): `## 5` → `6.A` → `6.B` → `6.C` → `6.D` → `6.E` → `6.F` → `6.G`.

| File `src/` | Notebook | Nội dung |
|---|---|---|
| `algorithms/mappo/net.py` / `algorithms/matrpo/net.py` | `## 5` (cell 11) | `MAPPOActor`, `MAPPOCritic`, `MAPPOModel` / `MATRPOActor`, `MATRPOCritic`, `MATRPOModel`, `save_policy` |
| `common/reward_shaper.py` *(chỉ `RewardShaperConfig`)* + `algorithms/<algo>/config.py` | `6.A` (cell 14) | `RewardShaperConfig`, `MAPPOConfig` / `MATRPOConfig` |
| `common/pfsp_pool.py` | `6.B` (cell 16) | `ScriptedTacticalPolicy`, `PFSPPool` |
| `common/buffers/base.py` + `rollout_buffer.py` *(+ `replay_buffer.py`, `mixed_buffer.py` cho QMIX)* | `6.C` (cell 18) | `BaseBuffer`, `RolloutBuffer`, `ReplayBuffer`, `MixedBuffer` |
| `algorithms/mappo/trainer.py` / `algorithms/matrpo/trainer.py` | `6.D` (cell 20) | `MAPPOTrainer` / `MATRPOTrainer` (CG + FVP + Line Search) |
| `common/reward_shaper.py` *(trừ `RewardShaperConfig`)* | `6.E` (cell 22) | `PreActionContext`, `PostActionContext`, `RewardShaper` |
| `common/custom_utils.py` + `common/multi_env.py` | `6.F` (cell 24) | `stack_obs_into`, `act_policy_batch`, `downsample_state`, `preprocess_dual_state`, `EnvBatch`, `MultiEnv` |
| `algorithms/mappo/train_loop.py` / `algorithms/matrpo/train_loop.py` | `6.G` (cell 26) | `train_one_setting` |

Sơ đồ tương tác

```mermaid
flowchart LR
    BZ["battle_zones"] --> ME["MultiEnv Wrapper"]
    BZ --> NET["Network"]

    RS["RewardShaper"]
    ME
    TR["Trainer"]
    TL["Training Loop"]

    RS --> ME
    PF["PFSPPool"] --> TL

    NET --> TR
    NET --> TL
    BUF["Buffer"] --> TR
    BUF --> TL

    ME --> TL
    TR --> TL
```

---

## 2. Hợp đồng bên ngoài `src/`

1. **Mục 2 của Notebook (`Imports & Utilities`)**: Khớp hoàn toàn với `src/common/utils.py` (tệp bất biến ngoài `## 5` và `## 6`: `DEVICE`, `seed_everything`, `Policy`, `RandomPolicy`, `TorchPolicy`, `load_policy`, `team_names`, `stack_obs`). Mọi tiện ích mở rộng (`stack_obs_into`, `act_policy_batch`, `downsample_state`, `preprocess_dual_state`) đặt tại `src/common/custom_utils.py` và được đồng bộ trực tiếp vào mục `6.F` của notebook.
2. **Mục 3 (`Official Evaluation`, CẤM SỬA)**: `EVAL_SEED = 2026_12_16`, `run_episode`, `evaluate`, `fmt`. Mọi policy xuất ra TorchScript từ `save_policy` phải nhận duy nhất `obs` `float32 (N, 13, 13, 7)` và trả về `logits` `float32 (N, 21)` hữu hạn.
3. **Mục 7–10 của Notebook**: Gọi `train_one_setting(setting, seed, budget_seconds)` trả về `(model, history, episodes)`, trong đó mỗi phần tử `history` có các khóa `iter, env_steps, minutes, episodes, snapshots, loss, actor_loss, critic_loss, entropy, win, death_pct`.

---

## 3. Đồng bộ `src/` → Notebook

Chạy sau khi chỉnh sửa mã trong `src/`:

```bash
python scripts/sync_notebooks.py
python scripts/sync_notebooks.py --check
```

Xem chi tiết cấu hình đồng bộ nhiều notebook tại [`scripts/README.md`](../scripts/README.md).
