# Nhật ký Phiên chạy: QMIX (`v2` — `v2.0-ADR-002`)

> Dữ liệu trích xuất bổ sung từ nhật ký huấn luyện Kaggle (những thông số chi tiết không có trong `qmix_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-12-05`
- **Thuật toán / Họ:** `qmix` (`value-based`)
- **Tham chiếu thiết kế:** `v2.0-ADR-002` (`ADR-002`)
- **Phần cứng Kaggle:** `GPU Tesla T4` (4 CPU cores, `cuda`)
- **Chế độ chạy:** `Full Run` (`smoke_test = false`)
- **Thời gian huấn luyện:** `easy = 1073.52s` | `hard = 2198.70s` | **Tổng = `3272.22s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Epsilon | Snapshots | HoF | Updates | Loss | QMIX Loss | Ind Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | 30,000 | 16.69 | 65 | 0.04 | 8 | 0 | 7,415 | 0.0164 | 0.0161 | 0.0025 | 0.30 | 71.98% |
| `hard_last` | 68,000 | 36.27 | 201 | 0.04 | 10 | 0 | 16,911 | 0.0491 | 0.0466 | 0.0233 | 0.30 | 83.33% |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`, 5 episodes)

- **Số bước bị thương (`wounded_steps`):** `1183`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `0.76%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `7.78%`
- **Tỷ lệ khỏe mạnh đứng trên `green_zone`:** `—` 
- **Tỷ lệ khỏe mạnh đứng trên `red_zone`:** `—` 
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `100.0%`

## 4. Trạng thái Terminal & Ghi chú Chẩn đoán

```text
Không có lỗi runtime. Phát hiện thoái hóa hành vi ("lao thẳng sang phải + chém 1 ô cận chiến", hof_size=0, thua 99.9% trước SparringTacticalBot và 100% trước base_policy) — chi tiết nguyên nhân và bản sửa lỗi ghi tại ADR-003.
```
