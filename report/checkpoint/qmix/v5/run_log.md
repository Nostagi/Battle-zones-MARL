# Nhật ký Phiên chạy: RESQMIX (`v5-ResQMIX` — `qmix.v5-ResQMIX`)

> Tự động trích xuất từ phiên chạy Kaggle (`resqmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `resqmix` (`value-based`)
- **Tham chiếu thiết kế:** `qmix.v5-ResQMIX` (`ADR-005`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1067.07s` | `hard = 2198.72s` | **Tổng = `3265.79s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Updates | Loss | ResQMIX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 24,000 | 16.77 | 139 | 0.04 | 10 | 2 | 5,931 | 0.0027 | 0.0004 | 0.0136 | 0.70 | 37.16% |
| `hard_last` | 52,000 | 36.62 | 305 | 0.04 | 10 | 3 | 12,929 | 0.0018 | 0.0003 | 0.0098 | 0.80 | 40.25% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `3424`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `9.05%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `15.6%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `4.87%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `10.77%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
