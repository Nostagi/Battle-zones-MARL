# Nhật ký Phiên chạy: MAPPO (`v1_noone` — `v1.0-ADR-001`)

> Dữ liệu trích xuất bổ sung từ nhật ký huấn luyện Kaggle (những thông số chi tiết không có trong `mappo_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-01-12`
- **Thuật toán / Họ:** `mappo` (`policy-based`)
- **Tham chiếu thiết kế:** `v1.0-ADR-001`
- **Phần cứng Kaggle:** `GPU Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1080.16s` | `hard = 2218.93s` | **Tổng = `3299.09s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Iter | Env Steps | Thời gian (phút) | Episodes | Snapshots | Loss | Actor Loss | Critic Loss | Entropy | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 332 | 84,992 | 17.98 | 334 | 9 | 0.0055 | -0.0026 | 0.0274 | 1.86 | 0.70 | 71.98% |
| `hard_last` | 560 | 143,360 | 36.98 | 561 | 10 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.70 | 71.85% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1349`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `1.70%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `8.08%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `6.22%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `8.08%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
