# Báo cáo Tổng hợp Checkpoint & Bảng Xếp hạng Thuật toán

> **Tệp được tạo tự động bởi CI** thông qua [`scripts/generate_report.py`](../scripts/generate_report.py). Không chỉnh sửa trực tiếp tệp này; xem quy ước cập nhật tại [`report/ai-guides.md`](./ai-guides.md).

## Leaderboard Toàn bộ Phân loại Thuật toán (Đại diện Version Tốt nhất)

> Lấy phiên bản có thành tích cao nhất làm đại diện cho mỗi phân loại trong `report/checkpoint/` (đối đầu `base_policy`, ưu tiên `hard_to_hard` → `easy_to_hard` → `easy_to_easy` ↓).

| Hạng | Phân loại | Họ | Version tốt nhất | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | **MAPPO** | `policy-based` | [`v2.1`](./checkpoint/mappo/v2.1/) | **100.0%** (K/D 2.19) | **68.0%** (K/D 1.17) | **100.0%** (K/D 1.69) | 55.1 | [JSON](./checkpoint/mappo/v2.1/results_A.json) · [Curves](./checkpoint/mappo/v2.1/mappo_training_curves.png) |
| 2 | **QMIX** | `value-based` | [`v7`](./checkpoint/qmix/v7/) (`ow_qmix`) | **96.0%** (K/D 1.95) | **48.0%** (K/D 0.99) | **20.0%** (K/D 0.81) | 55.1 | [JSON](./checkpoint/qmix/v7/ow_qmix_results_A.json) · [Curves](./checkpoint/qmix/v7/ow_qmix_training_curves.png) · [Log](./checkpoint/qmix/v7/run_log.md) |
| 3 | **PQN_QMIX** | `value-based` | [`v1`](./checkpoint/pqn_qmix/v1/) | **96.0%** (K/D 1.33) | **80.0%** (K/D 1.15) | **90.0%** (K/D 1.22) | 55.1 | [JSON](./checkpoint/pqn_qmix/v1/pqn_qmix_results_A.json) · [Curves](./checkpoint/pqn_qmix/v1/pqn_qmix_training_curves.png) · [Log](./checkpoint/pqn_qmix/v1/run_log.md) |
| 4 | **QPLEX** | `value-based` | [`v3`](./checkpoint/qplex/v3/) | **46.0%** (K/D 0.92) | **78.0%** (K/D 1.59) | **75.0%** (K/D 1.38) | 55.4 | [JSON](./checkpoint/qplex/v3/qplex_results_A.json) · [Curves](./checkpoint/qplex/v3/qplex_training_curves.png) · [Log](./checkpoint/qplex/v3/run_log.md) |

## Bảng Xếp hạng MAPPO (`policy-based` — 5 phiên bản)

| Hạng | Version | Biến thể / Spec | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | [`v2.1`](./checkpoint/mappo/v2.1/) | `mappo` | **100.0%** (K/D 2.19) | **68.0%** (K/D 1.17) | **100.0%** (K/D 1.69) | 55.1 | [JSON](./checkpoint/mappo/v2.1/results_A.json) · [Curves](./checkpoint/mappo/v2.1/mappo_training_curves.png) |
| 2 | [`v1_noone`](./checkpoint/mappo/v1_noone/) | `mappo` · `v1.0-ADR-001` | **100.0%** (K/D 1.51) | **76.0%** (K/D 1.11) | **85.0%** (K/D 1.13) | 55.0 | [JSON](./checkpoint/mappo/v1_noone/mappo_results_A.json) · [Curves](./checkpoint/mappo/v1_noone/mappo_training_curves.png) · [Log](./checkpoint/mappo/v1_noone/run_log.md) |
| 3 | [`v1_baseline`](./checkpoint/mappo/v1_baseline/) | `mappo` | **98.0%** (K/D 2.26) | **80.0%** (K/D 1.51) | **75.0%** (K/D 1.42) | 55.0 | [JSON](./checkpoint/mappo/v1_baseline/results_A.json) · [Curves](./checkpoint/mappo/v1_baseline/mappo_training_curves.png) |
| 4 | [`v0_baseline`](./checkpoint/mappo/v0_baseline/) | `mappo` | **98.0%** (K/D 2.26) | **80.0%** (K/D 1.51) | **75.0%** (K/D 1.42) | 55.0 | [JSON](./checkpoint/mappo/v0_baseline/results_A.json) · [Curves](./checkpoint/mappo/v0_baseline/mappo_training_curves.png) |
| 5 | [`v2.2`](./checkpoint/mappo/v2.2/) | `mappo` | **96.0%** (K/D 1.62) | **78.0%** (K/D 1.33) | **100.0%** (K/D 1.99) | 60.0 | [JSON](./checkpoint/mappo/v2.2/results_A.json) · [Curves](./checkpoint/mappo/v2.2/mappo_training_curves.png) |

## Bảng Xếp hạng QMIX (`value-based` — 8 phiên bản)

| Hạng | Version | Biến thể / Spec | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | [`v7`](./checkpoint/qmix/v7/) | `ow_qmix` · `qmix.v7-True_OW_QMIX` | **96.0%** (K/D 1.95) | **48.0%** (K/D 0.99) | **20.0%** (K/D 0.81) | 55.1 | [JSON](./checkpoint/qmix/v7/ow_qmix_results_A.json) · [Curves](./checkpoint/qmix/v7/ow_qmix_training_curves.png) · [Log](./checkpoint/qmix/v7/run_log.md) |
| 2 | [`v8`](./checkpoint/qmix/v8/) | `ow_qmix` · `qmix.v8-True_OW_QMIX` | **70.0%** (K/D 1.16) | **68.0%** (K/D 1.19) | **70.0%** (K/D 1.11) | 55.2 | [JSON](./checkpoint/qmix/v8/ow_qmix_results_A.json) · [Curves](./checkpoint/qmix/v8/ow_qmix_training_curves.png) · [Log](./checkpoint/qmix/v8/run_log.md) |
| 3 | [`v1`](./checkpoint/qmix/v1/) | `qmix` · `v1.0-ADR-001` | **64.0%** (K/D 1.11) | **30.0%** (K/D 0.93) | **50.0%** (K/D 1.02) | 55.1 | [JSON](./checkpoint/qmix/v1/qmix_results_A.json) · [Curves](./checkpoint/qmix/v1/qmix_training_curves.png) · [Log](./checkpoint/qmix/v1/run_log.md) |
| 4 | [`v6`](./checkpoint/qmix/v6/) | `ow_qmix` · `qmix.v6-True_OW_QMIX` | **50.0%** (K/D 1.09) | **48.0%** (K/D 1.03) | **75.0%** (K/D 1.12) | 55.1 | [JSON](./checkpoint/qmix/v6/ow_qmix_results_A.json) · [Curves](./checkpoint/qmix/v6/ow_qmix_training_curves.png) · [Log](./checkpoint/qmix/v6/run_log.md) |
| 5 | [`v4`](./checkpoint/qmix/v4/) | `ow_resqmix` · `qmix.v4-OW_ResQMIX` | **8.0%** (K/D 0.76) | **0.0%** (K/D 0.68) | **0.0%** (K/D 0.69) | 54.8 | [JSON](./checkpoint/qmix/v4/ow_resqmix_results_A.json) · [Curves](./checkpoint/qmix/v4/ow_resqmix_training_curves.png) · [Log](./checkpoint/qmix/v4/run_log.md) |
| 6 | [`v5`](./checkpoint/qmix/v5/) | `resqmix` · `qmix.v5-ResQMIX` | **2.0%** (K/D 0.51) | **8.0%** (K/D 0.55) | **5.0%** (K/D 0.48) | 54.4 | [JSON](./checkpoint/qmix/v5/resqmix_results_A.json) · [Curves](./checkpoint/qmix/v5/resqmix_training_curves.png) · [Log](./checkpoint/qmix/v5/run_log.md) |
| 7 | [`v2`](./checkpoint/qmix/v2/) | `qmix` · `v2.0-ADR-002` | **0.0%** (K/D 0.58) | **0.0%** (K/D 0.51) | **0.0%** (K/D 0.49) | 54.5 | [JSON](./checkpoint/qmix/v2/qmix_results_A.json) · [Curves](./checkpoint/qmix/v2/qmix_training_curves.png) · [Log](./checkpoint/qmix/v2/run_log.md) |
| 8 | [`v3`](./checkpoint/qmix/v3/) | `qmix` · `v3.0-ADR-003` | **0.0%** (K/D 0.53) | **44.0%** (K/D 0.97) | **95.0%** (K/D 1.47) | 54.7 | [JSON](./checkpoint/qmix/v3/qmix_results_A.json) · [Curves](./checkpoint/qmix/v3/qmix_training_curves.png) · [Log](./checkpoint/qmix/v3/run_log.md) |

## Bảng Xếp hạng PQN_QMIX (`value-based` — 1 phiên bản)

| Hạng | Version | Biến thể / Spec | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | [`v1`](./checkpoint/pqn_qmix/v1/) | `pqn_qmix` · `pqn_qmix.v1-PQN_QMIX_ICLR2025` | **96.0%** (K/D 1.33) | **80.0%** (K/D 1.15) | **90.0%** (K/D 1.22) | 55.1 | [JSON](./checkpoint/pqn_qmix/v1/pqn_qmix_results_A.json) · [Curves](./checkpoint/pqn_qmix/v1/pqn_qmix_training_curves.png) · [Log](./checkpoint/pqn_qmix/v1/run_log.md) |

## Bảng Xếp hạng QPLEX (`value-based` — 4 phiên bản)

| Hạng | Version | Biến thể / Spec | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |
| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | [`v3`](./checkpoint/qplex/v3/) | `qplex` · `qplex.v3-CC_QPLEX` | **46.0%** (K/D 0.92) | **78.0%** (K/D 1.59) | **75.0%** (K/D 1.38) | 55.4 | [JSON](./checkpoint/qplex/v3/qplex_results_A.json) · [Curves](./checkpoint/qplex/v3/qplex_training_curves.png) · [Log](./checkpoint/qplex/v3/run_log.md) |
| 2 | [`v1`](./checkpoint/qplex/v1/) | `qplex` · `qplex.v1-QPLEX` | **36.0%** (K/D 0.91) | **16.0%** (K/D 0.43) | **0.0%** (K/D 0.27) | 54.8 | [JSON](./checkpoint/qplex/v1/qplex_results_A.json) · [Curves](./checkpoint/qplex/v1/qplex_training_curves.png) · [Log](./checkpoint/qplex/v1/run_log.md) |
| 3 | [`v2`](./checkpoint/qplex/v2/) | `qplex` · `qplex.v2-QPLEX` | **22.0%** (K/D 0.73) | **12.0%** (K/D 0.62) | **0.0%** (K/D 0.49) | 54.6 | [JSON](./checkpoint/qplex/v2/qplex_results_A.json) · [Curves](./checkpoint/qplex/v2/qplex_training_curves.png) · [Log](./checkpoint/qplex/v2/run_log.md) |
| 4 | [`v4`](./checkpoint/qplex/v4/) | `qplex` · `qplex.v4-CC_QPLEX` | **8.0%** (K/D 0.68) | **72.0%** (K/D 1.40) | **35.0%** (K/D 0.93) | 55.1 | [JSON](./checkpoint/qplex/v4/qplex_results_A.json) · [Curves](./checkpoint/qplex/v4/qplex_training_curves.png) · [Log](./checkpoint/qplex/v4/run_log.md) |

## Quy tắc Xếp hạng & Kiểm định

- **Thứ tự sắp xếp:** Giảm dần theo Win Rate đối đầu `base_policy` theo thứ tự ưu tiên: `hard_to_hard` → `easy_to_hard` → `easy_to_easy` (nếu bằng Win Rate ở cùng mức ưu tiên sẽ xét tiếp `K/D` giảm dần; nếu vẫn bằng nhau ưu tiên phiên bản cao hơn).
- **Đại diện Leaderboard:** Với mỗi thư mục phân loại `report/checkpoint/<algorithm>/`, tự động chọn phiên bản xếp hạng cao nhất theo quy tắc trên.
- **Bảng xếp hạng từng phân loại:** Mỗi phân loại thuật toán có một mục riêng liệt kê toàn bộ các phiên bản theo thứ tự từ cao xuống thấp.
- **Kiểm tra local trước khi push:**

```bash
python scripts/generate_report.py --check
```
