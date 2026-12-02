# 04. Hướng dẫn Thực thi Chi tiết trên Kaggle Free GPU (Từ A đến Z)

Tài liệu này hướng dẫn từng thao tác chuột trên giao diện Kaggle để chạy thử nghiệm, thu thập log nghiên cứu và xuất bản phiên bản nộp bài chính thức cho `A_policy_based.ipynb` (MAPPO) và `A_value_based.ipynb` (QMIX).

---

## 1. Cấu hình Phần cứng & Hạn ngạch Kaggle Free

Tài khoản Kaggle miễn phí (đã xác minh số điện thoại) cung cấp **30 giờ GPU / tuần**. Khi mở một Notebook trên Kaggle, ở thanh bên phải (**Settings**), thiết lập chính xác như sau:

| Thiết lập trên Kaggle | Lựa chọn Khuyến nghị | Giải thích Kỹ thuật |
| :--- | :--- | :--- |
| **Accelerator** | **GPU T4 x2** hoặc **GPU P100** | Cả hai đều có 16GB VRAM + 4 nhân vCPU + ~29GB RAM. **Ưu tiên GPU P100** (xung nhịp đơn GPU cao cho bài toán batch vừa) hoặc **GPU T4 x2** (code tự dùng `cuda:0` là Tesla T4 16GB, chạy rất mát và nhanh với PyTorch 2.x). |
| **Internet** | **ON (Bật)** | Bắt buộc bật để Cell 1 tải gói `magent2==0.3.4` từ PyPI (~5 giây) và biên dịch engine C++ của `battle_zones` bằng `g++` (~10 giây). |
| **Persistence** | Tùy chọn (`Files only` hoặc `Off`) | Không bắt buộc vì khi nộp bài ta dùng chế độ `Save & Run All (Commit)`. |

---

## 2. Gắn Nguồn Dữ liệu Đầu vào (Inputs) Trên Kaggle

Ở cột bên phải của Kaggle Notebook, bấm nút **+ Add Input** và gắn đủ **2 nguồn chính thức** sau:

1. **Môi trường `battle_zones` (Dataset):**
   - Dán đường dẫn tìm kiếm: `https://www.kaggle.com/datasets/kimanh2002/battle-zones` (hoặc tìm `kimanh2002/battle-zones`).
   - Sau khi gắn, dữ liệu nằm trong `/kaggle/input/.../battle_zones/setup.py`. Cell 1 của notebook sẽ tự động dò tìm, copy sang `/tmp/` và biên dịch C++.
2. **Đối thủ đánh giá `Staff Base Policy` (Model):**
   - Bấm sang tab **Models** trong hộp thoại Add Input, tìm: `https://www.kaggle.com/models/kimanh2002/base-policy` (hoặc tải file `baseline/base_policy_hard.pt` từ máy lên dưới dạng Dataset riêng).
   - Cell Cấu hình (Section 4) sẽ tự động quét toàn bộ `/kaggle/input` để tìm file `base_policy_hard.pt` phục vụ **đánh giá chính thức ở Section 9** (tuyệt đối không đưa vào vòng lặp train).

---

## 3. Quy trình 3 Bước Chạy An toàn (Tránh Tốn Giờ GPU Vô ích)

### Bước 1: Chạy Kiểm thử Đường ống (`SMOKE_TEST = True` — Chỉ tốn ~2 phút)

1. Tải file `notebooks/A_policy_based.ipynb` (hoặc `notebooks/A_value_based.ipynb`) lên Kaggle (**File -> Import Notebook**).
2. Tại **Section 4 (Experiment Configuration)**, đặt:
   ```python
   SMOKE_TEST = True
   ```
3. Bấm **Run All** trực tiếp trong phiên tương tác:
   - Quá trình train mỗi chế độ `easy` và `hard` chỉ chạy thử **20 giây**, sau đó kiểm tra xuất TorchScript `.pt`, chạy thử đánh giá (rút gọn số ván khi smoke test), vẽ biểu đồ và in khối `=== COPY-PASTE LOG SUMMARY ===`.
   - Nếu toàn bộ các cell từ đầu đến cuối đều xanh không lỗi $\Rightarrow$ hạ tầng đã thông suốt 100%.

### Bước 2: Chạy Phiên bản Chính thức (`Save & Run All` — ~60–68 phút cả Đánh giá)

1. Tại **Section 4**, đổi lại:
   ```python
   SMOKE_TEST = False
   RUN_MODE = 'train_and_eval_a'
   EASY_MINUTES = 18.0
   HARD_MINUTES = 37.0
   ```
   *(Tổng thời gian train tối đa là 55 phút < trần 60 phút; thêm ~8–12 phút chạy 240 ván đánh giá chính thức và phân tích hành vi ngoài ngân sách).*
2. Bấm nút **Save Version** ở góc trên bên phải:
   - Chọn **Save & Run All (Commit)** *(Bắt buộc! Không chọn Quick Save)*.
   - Đặt tên Version rõ ràng, ví dụ: `mappo-v1.0-pfsp-full-55min` hoặc `qmix-v1.0-pfsp-full-55min`.
   - Bạn có thể tắt trình duyệt đi làm việc khác; máy chủ Kaggle sẽ tự chạy ngầm cho đến khi xong.

### Bước 3: Thu thập Sản phẩm, Ghi Log Đối chứng & Gộp `results_A.json`

Khi bản Commit báo hoàn tất (**Succeeded**):
1. Mở bản Version vừa chạy xong, kéo xuống cell cuối cùng tìm khung văn bản giữa hai dòng:
   `========== BEGIN KAGGLE RUN LOG ==========` và `========== END KAGGLE RUN LOG ==========`.
2. Copy toàn bộ khối văn bản đó dán vào một file mới trong thư mục `logs/` của repo (theo mẫu `logs/TEMPLATE_RUN_LOG.md`, ví dụ `logs/01_mappo_v1.0_kaggle.md`).
3. Vào tab **Output** của bản Version trên Kaggle, tải về máy tính (đặt vào thư mục `outputs/`):
   - Từ notebook MAPPO: `mappo_easy.pt`, `mappo_hard.pt`, `mappo_results_A.json`, `mappo_training_curves.png`.
   - Từ notebook QMIX: `qmix_easy.pt`, `qmix_hard.pt`, `qmix_results_A.json`, `qmix_training_curves.png`.
4. Chạy lệnh gộp kết quả trên máy local để tạo file `results_A.json` chung cho cả 2 thuật toán (đúng chuẩn nộp bài Subtask A):
   ```powershell
   python scripts/verify_and_merge.py --merge --policy-json outputs/mappo_results_A.json --value-json outputs/qmix_results_A.json --output outputs/results_A.json --nominate mappo_hard.pt
   ```

---

## 4. Cách Chạy Ở Giai đoạn Subtask B (Ngày 09/12 – 12/12/2026)

Khi giảng viên công bố bộ baseline của Subtask B (và code đã bị đóng băng từ 08/12):
1. Gắn Dataset chứa các baseline mới của giảng viên và các file `.pt` đã nộp ở Subtask A vào cột **Input** của notebook đã nộp.
2. **Chỉ sửa duy nhất các biến đường dẫn trong Cell Cấu hình (Section 4)**:
   ```python
   RUN_MODE = 'subtask_b_only'
   NOMINATED_POLICY_PATH = '/kaggle/input/my-subtask-a-models/mappo_hard.pt'
   SUBTASK_B_BASELINES = [
       '/kaggle/input/staff-subtask-b/baseline_1.pt',
       '/kaggle/input/staff-subtask-b/baseline_2.pt',
       # ... điền danh sách đường dẫn file .pt giảng viên cung cấp
   ]
   ```
3. Bấm **Save Version -> Save & Run All (Commit)** để notebook bỏ qua pha train, chạy thẳng đánh giá 50 ván `hard` / baseline, tính điểm xếp hạng $S_B$ và xuất file `results_B.json`.
