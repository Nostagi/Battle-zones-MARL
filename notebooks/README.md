# Notebooks

Thư mục chứa các notebook thử nghiệm, huấn luyện và đánh giá các thuật toán MARL trên môi trường `battle_zones`.

## Lưu ý bắt buộc

1. **API môi trường**: Chỉ chạy chế độ **Parallel API**, không sử dụng AEC mode.
2. **Giới hạn quan sát khi thực thi**: Mỗi tác tử (actor) chỉ được phép sử dụng quan sát cục bộ trong bán kính 6 ô (tensor `(13, 13, 7)`). Critic có thể sử dụng trạng thái toàn cục trong quá trình huấn luyện.
3. **Interface xuất model**: Policy xuất ra dưới dạng TorchScript nhận input `(N, 13, 13, 7)` và trả về logits `(N, 21)`.

## Danh sách notebook

| Notebook | Chức năng | Ghi chú môi trường |
| --- | --- | --- |
| [starter_kit.ipynb](./starter_kit.ipynb) | Hướng dẫn làm quen với môi trường, các baseline mẫu và quy trình đánh giá chuẩn. | Cấu hình gốc cho Kaggle (`/kaggle/input/...`). |
| [Policy-based/mappo.ipynb](./Policy-based/mappo.ipynb) | Huấn luyện và đánh giá baseline MAPPO (Subtask A — Policy-Based MARL) trên 2 mức `easy` và `hard`. | Đã điều chỉnh để chạy trực tiếp trên máy local. |

## Hướng dẫn chạy local

1. **Cài đặt môi trường**: Chạy notebook trong virtual environment đã cài đặt dependencies từ [requirements.txt](../requirements.txt) (hoặc để cell **Environment Setup** trong [mappo.ipynb](./Policy-based/mappo.ipynb) tự động tìm và cài từ [battle_zones/](../battle_zones/)).
2. **Baseline đối thủ (tuỳ chọn)**: Đặt file `base_policy_hard.pt` vào thư mục [out/checkpoints/](../out/checkpoints/) để đánh giá và huấn luyện đối kháng với `base_policy`. Nếu chưa có file này, phần đánh giá với `base_policy` sẽ được ghi nhận trạng thái `pending_base_policy`.
3. **Kết quả đầu ra**: Khi chạy local, các file checkpoint (`.pt`), kết quả (`results_A.json`) và biểu đồ huấn luyện sẽ được lưu tại thư mục `./outputs` tính từ thư mục làm việc hiện tại của Jupyter.
