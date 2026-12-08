# Quy tắc Vận hành Bắt buộc cho AI Agent — Dự án Battle-Zones MARL

Tệp này được hệ thống tự động nạp vào ngữ cảnh làm việc. Mọi AI Agent hoặc phiên hội thoại mới tham gia dự án BẮT BUỘC tuân thủ nghiêm ngặt các nguyên tắc và quy trình dưới đây.

## 1. Thứ tự Đọc Tài liệu Bắt buộc (Context Onboarding)

Trước khi phân tích, đề xuất giải pháp hoặc chỉnh sửa bất kỳ notebook/tài liệu nào, Agent phải đọc theo thứ tự:
1. `docs/architecture.md` — Kiến trúc hệ thống, backbone thực thi và hợp đồng giao diện.
2. `report/baseline/README.md` — Các ranh giới cấm tuyệt đối và yêu cầu nộp bài của bài tập lớn.
3. `docs/algorithms/[0] ADR.md` — Mục **Thiết kế Hiện hành Mới nhất (Current Active Spec)** và **Nhật ký Tiến hóa Thiết kế (ADR)**.
4. `src/README.md` và `scripts/README.md` — Bản đồ ánh xạ module `src/` sang notebook và công cụ đồng bộ `scripts/sync_notebooks.py`.
5. `report/README.md` và `report/checkpoint/` — Bảng xếp hạng mới nhất, dữ liệu đánh giá (`*_results_A.json`), `run_log.md` và biểu đồ thực tế để dựa trên bằng chứng số liệu (Evidence-Based), tuyệt đối không đoán mò.
6. `report/ai-guides.md` — Quy ước tổ chức `report/checkpoint/`, mẫu `run_log.md`, script sinh bảng xếp hạng và quy trình GitHub Actions CI.

## 2. Năm Lệnh Cấm Tuyệt Đối (Hard Constraints)

1. **CẤM sửa đổi gói môi trường `battle_zones/`**: Không chạm vào mã C++ hay Python trong `battle_zones/`.
2. **CẤM sửa đổi hàm đánh giá chính thức**: Giữ nguyên 100% `EVAL_SEED = 2026_12_16`, `run_episode()`, `evaluate()`, số lượng episodes (20/50/50) và công thức tính điểm.
3. **CẤM dùng `base_policy_hard.pt` trong huấn luyện**: Tệp `report/baseline/base_policy_hard.pt` (Staff Base Policy) CHỈ được dùng để chạy đánh giá (`evaluate()`), phân tích hành vi và chẩn đoán lỗi. Tuyệt đối KHÔNG dùng để khởi tạo trọng số (fine-tune) và KHÔNG đưa vào tập đối thủ huấn luyện (`train_one_setting` / `PFSPPool`).
4. **CẤM vượt ngân sách 60 phút / notebook**: Tổng thời gian huấn luyện cả hai chế độ `easy` + `hard` trong mỗi notebook thuộc `notebooks/Policy-based/*.ipynb` và `notebooks/Value-based/*.ipynb` phải `<= 3600` giây trên Kaggle Free GPU, kiểm soát bằng `time.monotonic()`.
5. **CẤM vi phạm hợp đồng thực thi phi tập trung (Decentralized Execution)**: Mô hình xuất ra định dạng TorchScript (`.pt`) chỉ được nhận duy nhất tensor quan sát cục bộ `float32 (N, 13, 13, 7)` và trả về logits hữu hạn `float32 (N, 21)` (`torch.isfinite(logits).all() == True`, không dùng `-inf` khi che hành động mà phải dùng `-1e8`). Không được dùng `env.state()` lúc suy luận thi đấu.

## 3. Quy trình Thực hiện Chuẩn

### 3.1. Khi Sửa đổi hoặc Tạo mới Notebook (`notebooks/Policy-based/*.ipynb`, `notebooks/Value-based/*.ipynb`)

1. Đọc kỹ `Current Active Spec` và các `ADR` trong `docs/algorithms/[0] ADR.md` cùng số liệu phiên bản gần nhất trong `report/checkpoint/`.
2. Với các notebook đăng ký trong `scripts/sync_notebooks.py` (`NOTEBOOK_CONFIGS`), chỉnh sửa mã tại `src/` rồi chạy `python scripts/sync_notebooks.py` và kiểm tra bằng `python scripts/sync_notebooks.py --check`. Bảo toàn 100% phần hạ tầng đánh giá chính thức (`EVAL_SEED`, `run_episode`, `evaluate`), cơ chế kiểm soát ngân sách `time.monotonic()` và hợp đồng xuất TorchScript.
3. Nếu thay đổi kiến trúc mạng, hàm phần thưởng, siêu tham số hoặc cơ chế Self-Play (**Append-Only ADR Protocol**):
   - **KHÔNG ĐƯỢC XÓA** mô tả thiết kế cũ hay kết quả thất bại trước đó trong `docs/algorithms/[0] ADR.md`.
   - **BẮT BUỘC GHI NỐI TIẾP (Append)** một mục `ADR-00X` mới vào cuối Nhật ký Tiến hóa Thiết kế theo cấu trúc:
     1. Phiên bản trước & Bằng chứng log (trích dẫn tệp trong `report/checkpoint/<algorithm>/<version>/`).
     2. Nguyên nhân gốc rễ khiến thiết kế trước chưa đạt kỳ vọng.
     3. Thay đổi mới đề xuất & Cơ sở lý thuyết MARL.
     4. Cập nhật mục **Current Active Spec** lên phiên bản mới nhất.

### 3.2. Khi Bổ sung hoặc Cập nhật Report / Checkpoint Mới (`report/`)

1. Tuân thủ đúng quy ước tại `report/ai-guides.md`: tạo thư mục `report/checkpoint/<algorithm>/<version>/` (tên phiên bản tăng dần, vd `v1`, `v1.1`, `v2`).
2. Chỉ lưu đúng 1 tệp `*_results_A.json` (bắt buộc), kèm tùy chọn `*_training_curves.png` và `run_log.md` (theo template trong `report/ai-guides.md`). **Tuyệt đối không đưa tệp `*.pt` vào `report/checkpoint/`**.
3. **Không chỉnh sửa tay `report/README.md`**. Sau khi thêm checkpoint, bắt buộc chạy:
   ```powershell
   python scripts/generate_report.py
   python scripts/generate_report.py --check
   ```

## 4. Quy tắc Ngôn ngữ & Kiểm định Trước khi Kết thúc

- Chỉ xác nhận hoàn thành tác vụ khi các lệnh kiểm định liên quan (`python scripts/sync_notebooks.py --check` và `python scripts/generate_report.py --check`) trả về `[PASS]` hoặc đã kiểm tra đầy đủ tính hợp lệ của liên kết/cấu trúc.
- Toàn bộ bình luận mã nguồn, tài liệu `.md` và giải thích cho người dùng sử dụng Tiếng Việt rõ ràng, trực diện, dễ hiểu để phục vụ viết báo cáo IEEE (25%) và phỏng vấn cá nhân (25%).
