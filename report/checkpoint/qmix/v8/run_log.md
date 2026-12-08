# Nhật ký Phiên chạy: OW_QMIX — NeurIPS 2020 (`v8-True_OW_QMIX` — `qmix.v8-True_OW_QMIX`)

> Tự động trích xuất từ phiên chạy Kaggle (`ow_qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-06`
- **Thuật toán / Nhãn đầy đủ:** `ow_qmix` (**`OW_QMIX — NeurIPS 2020`**, họ `value-based`)
- **Tham chiếu thiết kế:** `qmix.v8-True_OW_QMIX` (`ADR-008`)
- **Phần cứng Kaggle:** `Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1391.69s` | `hard = 1923.18s` | **Tổng = `3314.88s` / `3600s`**
- **Trọng số được xuất:** `easy = ema` | `hard = ema`

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | EMA Steps | Updates | Loss | OW-QMIX Loss | Critic Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 96,000 | 22.53 | 561 | 0.03 | 12 | 5,165 | 7,977 | 0.0416 | 0.0048 | 0.0067 | 0.1005 | 0.70 | 55.80% |
| `hard_last` | 112,000 | 31.80 | 667 | 0.03 | 12 | 8,134 | 13,966 | 0.0550 | 0.0210 | 0.0126 | 0.0713 | 0.60 | 56.79% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `2355`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `3.35%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `5.01%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `2.85%`
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `6.35%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
