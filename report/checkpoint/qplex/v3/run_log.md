# Nhật ký Phiên chạy: QPLEX (`v3-CC_QPLEX` — `qplex.v3-CC_QPLEX`)

> Tự động trích xuất từ phiên chạy Kaggle (`qplex_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `qplex` (`value-based`)
- **Tham chiếu thiết kế:** `qplex.v3-CC_QPLEX` (`ADR-006`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1095.83s` | `hard = 2227.09s` | **Tổng = `3322.92s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | QPLEX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 88,000 | 17.70 | 481 | 0.03 | 10 | 5,998 | 10,964 | 0.0544 | 0.0298 | 0.0097 | 0.0743 | 0.30 | 87.04% |
| `hard_last` | 178,000 | 36.79 | 986 | 0.03 | 10 | 11,933 | 22,210 | 0.0676 | 0.0147 | 0.0135 | 0.1977 | 0.70 | 43.70% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `3456`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `12.24%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `3.62%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `5.94%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `3.7%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
