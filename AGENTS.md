# Quy tắc Vận hành Bắt buộc cho AI Agent — Dự án Battle-Zones MARL

Tệp này được hệ thống tự động nạp vào ngữ cảnh làm việc. Mọi AI Agent hoặc phiên hội thoại mới tham gia dự án BẮT BUỘC tuân thủ nghiêm ngặt các nguyên tắc dưới đây trước khi phân tích lỗi hoặc chỉnh sửa mã nguồn.

## 1. Thứ tự Đọc Tài liệu Bắt buộc (Context Onboarding)

Trước khi đề xuất giải pháp hoặc sửa bất kỳ notebook/code nào, Agent phải đọc theo thứ tự:
1. `ARCHITECTURE.md` — Kiến trúc hệ thống, luồng C++/Python và hợp đồng giao diện.
2. `docs/project/02_STRICT_RULES_AND_CHECKLIST.md` — Các ranh giới cấm tuyệt đối của bài tập lớn.
3. `docs/project/03_THEORY_AND_DESIGN_EVOLUTION.md` — Đọc mục **Thiết kế Hiện hành Mới nhất (Current Active Spec)** và **Nhật ký Tiến hóa Thiết kế (ADR)** để không lặp lại các hướng đi cũ đã thất bại.
4. Thư mục `logs/` — Xem log chạy thực tế gần nhất để dựa trên bằng chứng số liệu (Evidence-Based), tuyệt đối không đoán mò.

## 2. Năm Lệnh Cấm Tuyệt Đối (Hard Constraints)

1. **CẤM sửa đổi gói môi trường `battle_zones/`**: Không chạm vào mã C++ hay Python trong `battle_zones/`.
2. **CẤM sửa đổi hàm đánh giá chính thức**: Giữ nguyên 100% `EVAL_SEED = 2026_12_16`, `run_episode()`, `evaluate()`, số lượng episodes (20/50/50) và công thức tính điểm.
3. **CẤM dùng `base_policy_hard.pt` trong huấn luyện**: Tệp `baseline/base_policy_hard.pt` (Staff Base Policy) CHỈ được dùng để chạy đánh giá (`evaluate()`), phân tích hành vi và chẩn đoán lỗi. Tuyệt đối KHÔNG dùng để khởi tạo trọng số (fine-tune) và KHÔNG đưa vào tập đối thủ huấn luyện (`train_one_setting` / `PFSPPool`).
4. **CẤM vượt ngân sách 60 phút / notebook**: Tổng thời gian huấn luyện cả hai chế độ `easy` + `hard` trong mỗi notebook (`notebooks/A_policy_based.ipynb` và `notebooks/A_value_based.ipynb`) phải `<= 3600` giây trên Kaggle Free GPU, kiểm soát bằng `time.monotonic()`.
5. **CẤM vi phạm hợp đồng thực thi phi tập trung (Decentralized Execution)**: Mô hình xuất ra định dạng TorchScript (`.pt`) chỉ được nhận duy nhất tensor quan sát cục bộ `float32 (N, 13, 13, 7)` và trả về logits hữu hạn `float32 (N, 21)` (`torch.isfinite(logits).all() == True`, không dùng `-inf` khi che hành động mà phải dùng `-1e8`). Không được dùng `env.state()` lúc suy luận thi đấu.

## 3. Quy tắc Bất biến khi Thay đổi Thiết kế (Append-Only ADR Protocol)

Khi kết quả chạy thực nghiệm trong `logs/` cho thấy cần đổi kiến trúc mạng, hàm phần thưởng, siêu tham số hoặc cơ chế Self-Play:
- **KHÔNG ĐƯỢC XÓA** mô tả thiết kế cũ hay kết quả thất bại cũ trong `docs/project/03_THEORY_AND_DESIGN_EVOLUTION.md`.
- **BẮT BUỘC GHI NỐI TIẾP (Append)** một mục `ADR-00X` mới vào cuối phần Nhật ký Tiến hóa Thiết kế theo cấu trúc:
  1. Phiên bản cũ & Bằng chứng log (trích dẫn file trong `logs/`).
  2. Nguyên nhân gốc rễ khiến cách cũ chưa tốt.
  3. Thay đổi mới đề xuất & Cơ sở lý thuyết MARL.
  4. Cập nhật mục **Current Active Spec** lên phiên bản mới nhất để các phiên làm việc sau nắm bắt ngay.

## 4. Quy trình Kiểm định Trước khi Kết thúc Tác vụ

Sau mỗi lần chỉnh sửa `notebooks/A_policy_based.ipynb`, `notebooks/A_value_based.ipynb` hoặc tài liệu dự án, bắt buộc chạy lệnh kiểm thử tự động:

```powershell
python scripts/verify_and_merge.py --self-test-merge --verify
```

Chỉ xác nhận hoàn thành khi lệnh trên trả về `[PASS]`. Toàn bộ bình luận mã nguồn, tài liệu `.md` và giải thích cho người dùng sử dụng Tiếng Việt rõ ràng, trực diện, dễ hiểu để phục vụ viết báo cáo IEEE (25%) và phỏng vấn cá nhân (25%).
