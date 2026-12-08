# Nhật ký Phiên chạy: PQN_QMIX — ICLR 2025 (`v1-PQN_QMIX_ICLR2025` — `pqn_qmix.v1-PQN_QMIX_ICLR2025`)

> Tự động trích xuất từ phiên chạy Kaggle (`pqn_qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Nhãn đầy đủ:** `pqn_qmix` (**`PQN_QMIX — ICLR 2025`**, họ `value-based`)
- **Tham chiếu thiết kế:** `pqn_qmix.v1-PQN_QMIX_ICLR2025` (`ADR-008`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1386.84s` | `hard = 1917.35s` | **Tổng = `3304.18s` / `3600s`**
- **Trọng số được xuất:** `easy = ema` | `hard = ema`

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | PQN-QMIX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 108,544 | 22.46 | 696 | 0.02 | 12 | 4,223 | 6,782 | 0.0938 | 0.0219 | 0.0000 | 0.2364 | 0.60 | 63.58% |
| `hard_last` | 157,696 | 31.70 | 957 | 0.02 | 12 | 6,173 | 9,851 | 0.1509 | 0.0467 | 0.0000 | 0.3455 | 0.70 | 58.40% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1638`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `2.01%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `4.4%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `3.16%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `8.24%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
