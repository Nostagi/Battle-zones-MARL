# Báo cáo Tổng hợp Checkpoint & Bảng Xếp hạng Thuật toán

> **Tệp được tạo tự động bởi CI** thông qua [`scripts/generate_report.py`](../scripts/generate_report.py). Không chỉnh sửa trực tiếp tệp này; xem quy ước cập nhật tại [`report/ai-guides.md`](./ai-guides.md).

## Bảng Xếp hạng Phiên bản Mới nhất (Đối đầu `base_policy`, ưu tiên `hard_to_hard` → `easy_to_hard` → `easy_to_easy` ↓)

| Hạng | Thuật toán | Họ | Version mới nhất | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | **MAPPO** | `policy-based` | [`v1_noone`](./checkpoint/mappo/v1_noone/) | **100.0%** (K/D 1.51) | **76.0%** (K/D 1.11) | **85.0%** (K/D 1.13) | 55.0 | [JSON](./checkpoint/mappo/v1_noone/mappo_results_A.json) · [Curves](./checkpoint/mappo/v1_noone/mappo_training_curves.png) · [Log](./checkpoint/mappo/v1_noone/run_log.md) |
| 2 | **PQN_QMIX** | `value-based` | [`v1`](./checkpoint/pqn_qmix/v1/) | **96.0%** (K/D 1.33) | **80.0%** (K/D 1.15) | **90.0%** (K/D 1.22) | 55.1 | [JSON](./checkpoint/pqn_qmix/v1/pqn_qmix_results_A.json) · [Curves](./checkpoint/pqn_qmix/v1/pqn_qmix_training_curves.png) · [Log](./checkpoint/pqn_qmix/v1/run_log.md) |
| 3 | **OW_QMIX** | `value-based` | [`v8`](./checkpoint/qmix/v8/) | **70.0%** (K/D 1.16) | **68.0%** (K/D 1.19) | **70.0%** (K/D 1.11) | 55.2 | [JSON](./checkpoint/qmix/v8/ow_qmix_results_A.json) · [Curves](./checkpoint/qmix/v8/ow_qmix_training_curves.png) · [Log](./checkpoint/qmix/v8/run_log.md) |
| 4 | **QPLEX** | `value-based` | [`v4`](./checkpoint/qplex/v4/) | **8.0%** (K/D 0.68) | **72.0%** (K/D 1.40) | **35.0%** (K/D 0.93) | 55.1 | [JSON](./checkpoint/qplex/v4/qplex_results_A.json) · [Curves](./checkpoint/qplex/v4/qplex_training_curves.png) · [Log](./checkpoint/qplex/v4/run_log.md) |

## Quy tắc Xếp hạng & Kiểm định

- **Thứ tự sắp xếp:** Giảm dần theo Win Rate đối đầu `base_policy` theo thứ tự ưu tiên: `hard_to_hard` → `easy_to_hard` → `easy_to_easy` (nếu bằng Win Rate ở cùng mức ưu tiên sẽ xét tiếp `K/D` giảm dần).
- **Chọn phiên bản mới nhất:** Tự động chọn thư mục có số phiên bản cao nhất trong `report/checkpoint/<algorithm>/<version>/`.
- **Kiểm tra local trước khi push:**

```bash
python scripts/generate_report.py --check
```
