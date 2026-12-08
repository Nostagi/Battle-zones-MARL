# Nhật ký Phiên chạy: OW_QMIX (`v6-True_OW_QMIX` — `qmix.v6-True_OW_QMIX`)

> Tự động trích xuất từ phiên chạy Kaggle (`ow_qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `ow_qmix` (`value-based`)
- **Tham chiếu thiết kế:** `qmix.v6-True_OW_QMIX` (`ADR-006`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1084.84s` | `hard = 2222.21s` | **Tổng = `3307.05s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | OW-QMIX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 96,000 | 17.69 | 539 | 0.03 | 10 | 6,997 | 11,964 | 0.0394 | 0.0043 | 0.0068 | 0.1411 | 0.60 | 65.19% |
| `hard_last` | 198,000 | 36.60 | 1095 | 0.03 | 10 | 14,432 | 24,708 | 0.0747 | 0.0235 | 0.0246 | 0.1332 | 0.50 | 61.36% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `4437`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `6.06%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `7.73%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `10.7%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `17.97%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
