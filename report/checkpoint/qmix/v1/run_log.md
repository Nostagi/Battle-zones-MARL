# Nhật ký Phiên chạy: QMIX (`v1` — `v1.0-ADR-001`)

> Dữ liệu trích xuất bổ sung từ nhật ký huấn luyện Kaggle (những thông số chi tiết không có trong `qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-01-12`
- **Thuật toán / Họ:** `qmix` (`value-based`)
- **Tham chiếu thiết kế:** `v1.0-ADR-001`
- **Phần cứng Kaggle:** `GPU Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1084.40s` | `hard = 2218.76s` | **Tổng = `3303.16s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | Updates | Loss | QMIX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 15,200 | 17.61 | 40 | 0.05 | 8 | 3,761 | 0.0319 | 0.0045 | 0.0549 | 0.40 | 90.49% |
| `hard_last` | 31,200 | 36.24 | 138 | 0.05 | 8 | 7,761 | 0.0723 | 0.0400 | 0.0647 | 0.40 | 79.63% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1764`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `4.93%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `10.77%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `8.64%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `13.30%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
