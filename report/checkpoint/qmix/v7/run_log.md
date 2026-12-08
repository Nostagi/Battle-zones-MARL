# Nhật ký Phiên chạy: OW_QMIX (`v7-True_OW_QMIX` — `qmix.v7-True_OW_QMIX`)

> Tự động trích xuất từ phiên chạy Kaggle (`ow_qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `ow_qmix` (`value-based`)
- **Tham chiếu thiết kế:** `qmix.v7-True_OW_QMIX` (`ADR-007`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1084.09s` | `hard = 2222.39s` | **Tổng = `3306.48s` / `3600s`**
- **Nhà vô địch được xuất (Champion League):** `easy = ema` | `hard = ema`

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | OW-QMIX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 62,000 | 17.33 | 395 | 0.03 | 12 | 4,091 | 7,716 | 0.0826 | 0.0175 | 0.0203 | 0.1473 | 0.40 | 68.89% |
| `hard_last` | 130,000 | 36.25 | 720 | 0.03 | 12 | 8,532 | 16,214 | 0.0249 | 0.0076 | 0.0103 | 0.0231 | 0.50 | 63.21% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `2893`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `4.08%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `0.97%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `2.51%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `3.44%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
