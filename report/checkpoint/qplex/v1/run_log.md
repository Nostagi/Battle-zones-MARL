# Nhật ký Phiên chạy: QPLEX (`v1-QPLEX` — `qplex.v1-QPLEX`)

> Tự động trích xuất từ phiên chạy Kaggle (`qplex_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Họ:** `qplex` (`value-based`)
- **Tham chiếu thiết kế:** `qplex.v1-QPLEX` (`ADR-004`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1076.98s` | `hard = 2210.43s` | **Tổng = `3287.41s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Elite | Updates | Loss | QPLEX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 56,000 | 17.52 | 184 | 0.04 | 10 | 0 | 430 | 4,639 | 0.0137 | 0.0022 | 0.0246 | 0.50 | 56.17% |
| `hard_last` | 116,000 | 36.10 | 353 | 0.04 | 10 | 0 | 740 | 9,639 | 0.0109 | 0.0004 | 0.0109 | 0.60 | 50.00% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1702`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `5.76%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `11.1%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `26.14%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `5.74%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
