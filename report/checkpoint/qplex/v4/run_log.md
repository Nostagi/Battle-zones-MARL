# Nhật ký Phiên chạy: QPLEX (`v4-CC_QPLEX` — `qplex.v4-CC_QPLEX`)

> Tự động trích xuất từ phiên chạy Kaggle (`qplex_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `qplex` (`value-based`)
- **Tham chiếu thiết kế:** `qplex.v4-CC_QPLEX` (`ADR-007`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1086.02s` | `hard = 2220.34s` | **Tổng = `3306.36s` / `3600s`**
- **Nhà vô địch được xuất (Champion League):** `easy = online` | `hard = snap_53(w=0.15)`

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | QPLEX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 66,000 | 17.56 | 330 | 0.03 | 12 | 4,391 | 8,217 | 0.0616 | 0.0145 | 0.0205 | 0.0881 | 0.80 | 50.25% |
| `hard_last` | 136,000 | 36.63 | 670 | 0.03 | 12 | 9,079 | 16,964 | 0.0264 | 0.0043 | 0.0025 | 0.0654 | 0.30 | 73.21% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `4344`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `6.93%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `6.95%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `8.94%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `8.33%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
