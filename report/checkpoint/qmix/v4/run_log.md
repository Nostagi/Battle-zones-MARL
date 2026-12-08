# Nhật ký Phiên chạy: OW_RESQMIX (`v4-OW_ResQMIX` — `qmix.v4-OW_ResQMIX`)

> Tự động trích xuất từ phiên chạy Kaggle (`ow_resqmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-05`
- **Thuật toán / Họ:** `ow_resqmix` (`value-based`)
- **Tham chiếu thiết kế:** `qmix.v4-OW_ResQMIX` (`ADR-004`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1073.33s` | `hard = 2213.10s` | **Tổng = `3286.43s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Elite | Updates | Loss | OW-QMIX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 54,000 | 17.35 | 197 | 0.04 | 10 | 0 | 470 | 4,473 | 0.0112 | 0.0003 | 0.0208 | 0.30 | 92.22% |
| `hard_last` | 114,000 | 36.09 | 362 | 0.04 | 10 | 0 | 860 | 9,472 | 0.0024 | 0.0004 | 0.0185 | 0.20 | 74.69% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1877`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `6.23%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `3.09%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `7.51%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `4.45%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
