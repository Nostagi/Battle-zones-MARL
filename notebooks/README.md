# Notebooks

Thư mục chứa các notebook thử nghiệm, huấn luyện và đánh giá các thuật toán MARL trên môi trường `battle_zones`.

## Lưu ý bắt buộc

1. **API môi trường**: Chỉ chạy chế độ **Parallel API**, không sử dụng AEC mode.
2. **Thực thi phi tập trung (CTDE / Decentralized Execution)**: Mỗi tác tử khi thi đấu chỉ được sử dụng quan sát cục bộ trong bán kính 6 ô (`float32 (N, 13, 13, 7)`). Critic (MAPPO) hoặc Mixer (QMIX) có thể sử dụng trạng thái toàn cục `(45, 45, 7)` trong quá trình huấn luyện.
3. **Interface xuất model**: Policy xuất ra dưới dạng TorchScript nhận input `float32 (N, 13, 13, 7)` và trả về logits hữu hạn `float32 (N, 21)` (che hành động bằng `-1e8`, không dùng `-inf`).
4. **Ngân sách thời gian**: Tổng thời gian huấn luyện `Easy + Hard` trong mỗi notebook tối đa **60 phút (`3600s`)**, kiểm soát bằng `time.monotonic()`.
5. **Đối thủ huấn luyện**: Tuyệt đối không sử dụng `base_policy_hard.pt` để khởi tạo trọng số hoặc đưa vào tập đối thủ huấn luyện; file này chỉ dùng cho đánh giá chính thức.

## Danh sách notebook

### A. **Baseline**

| Notebook | Nhánh | Chức năng | Ghi chú phiên bản |
| :--- | :--- | :--- | :--- |
| [`starter_kit.ipynb`](./starter_kit.ipynb) | Khởi đầu (IPPO) | Làm quen môi trường `battle_zones`, baseline IPPO và quy trình đánh giá chuẩn. | Cấu hình gốc cho Kaggle (`/kaggle/input/...`). |
| [`Policy-based/policy-based-baseline.ipynb`](./Policy-based/mappo.ipynb) | Policy-based | Baseline tham khảo MAPPO (`v0.0`). | Đã điều chỉnh để chạy trực tiếp trên máy local. |
| [`Value-based/value-based-baseline.ipynb`](./Value-based/value-based-baseline.ipynb) | Value-based | Baseline tham khảo VDN (`v0.0`). | Tham chiếu gốc nhánh Value-based. |

### B. **Implemented**

| Notebook | Nhánh | Chức năng | Ghi chú phiên bản |
| :--- | :--- | :--- | :--- |
| [`Policy-based/mappo_noone.v1.ipynb`](./Policy-based/mappo_noone.v1.ipynb) | Policy-based | Huấn luyện & đánh giá **MAPPO v1.0** (`SpatialResActor`, `FastCentralCritic`, Zone-HP PBRS, PFSP Self-Play) cho Subtask A & B. | Bản nâng cấp theo `Active Spec v1.0` (`ADR-001`). |
| [`Value-based/qmix.v1.ipynb`](./Value-based/qmix.v1.ipynb) | Value-based | Huấn luyện & đánh giá **Masked Monotonic QMIX v1.0** (`DuelingSpatialAgentQ`, Hypernet Mixer, Hybrid Ind-TD, Zone-HP PBRS, PFSP Self-Play) cho Subtask A & B. | Bản nâng cấp theo `Active Spec v1.0` (`ADR-001`). |

## Hướng dẫn chạy & quản lý đầu ra

1. **Cài đặt môi trường**: Chạy notebook trong virtual environment đã cài đặt dependencies từ [`requirements.txt`](../requirements.txt) và gói [`battle_zones/`](../battle_zones/).
2. **Baseline đối thủ (chỉ dùng đánh giá)**: Đường dẫn chuẩn của `base_policy_hard.pt` trong dự án là [`report/baseline/base_policy_hard.pt`](../report/baseline/base_policy_hard.pt). Nếu chưa có file khi chạy local, phần đánh giá với `base_policy` sẽ ghi nhận trạng thái `pending_base_policy`.
3. **Lưu trữ kết quả đầu ra**: Trong lúc chạy, các file đầu ra tạm (`.pt`, `.json`, `.png`) được sinh tại thư mục làm việc (`./outputs` hoặc `/kaggle/working`). Khi lưu vào repository, không giữ file trọng số `.pt`; các file `.json` và `.png` của từng mô hình được phân tách theo phiên bản tại [`report/checkpoint/`](../report/checkpoint/) (mặc định bản hiện tại là `v1/`).
4. **Tài liệu tham khảo**: Xem kiến trúc backbone tại [`docs/architecture.md`](../docs/architecture.md) và hướng dẫn môi trường tại [`docs/environment/guide.md`](../docs/environment/guide.md).
