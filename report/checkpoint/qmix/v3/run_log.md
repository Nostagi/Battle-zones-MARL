# Nhật ký Phiên chạy: QMIX (`v3` — `v3.0-ADR-003`)

> Tự động trích xuất từ phiên chạy Kaggle (`qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-05`
- **Thuật toán / Họ:** `qmix` (`value-based`)
- **Tham chiếu thiết kế:** `v3.0-ADR-003`
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1073.64s` | `hard = 2207.54s` | **Tổng = `3281.18s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Updates | Loss | QMIX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 56,000 | 17.17 | 198 | 0.04 | 10 | 3 | 4,639 | 0.0047 | 0.0010 | 0.0286 | 0.30 | 69.63% |
| `hard_last` | 122,000 | 36.34 | 557 | 0.04 | 10 | 3 | 10,138 | 0.0060 | 0.0011 | 0.0409 | 0.30 | 82.22% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1914`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `2.61%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `0.52%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `3.15%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `3.36%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
