# Nhật ký Phiên chạy: QPLEX (`v2-QPLEX` — `qplex.v2-QPLEX`)

> Tự động trích xuất từ phiên chạy Kaggle (`qplex_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `qplex` (`value-based`)
- **Tham chiếu thiết kế:** `qplex.v2-QPLEX` (`ADR-005`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1075.25s` | `hard = 2198.68s` | **Tổng = `3273.93s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Updates | Loss | QPLEX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 24,000 | 16.67 | 147 | 0.04 | 10 | 2 | 5,931 | 0.0040 | 0.0004 | 0.0208 | 0.70 | 44.44% |
| `hard_last` | 52,000 | 36.01 | 309 | 0.04 | 10 | 3 | 12,930 | 0.0012 | 0.0002 | 0.0066 | 0.70 | 44.94% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `3214`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `5.63%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `7.03%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `17.57%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `6.54%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
