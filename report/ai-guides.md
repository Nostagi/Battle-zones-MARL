# Hướng dẫn Quản trị `report/` & Quy trình GitHub Actions CI

Tài liệu này quy định chuẩn lưu trữ kết quả thực nghiệm trong `report/checkpoint/`, mẫu ghi nhật ký `run_log.md`, cơ chế script sinh báo cáo tự động và quy trình kiểm định CI trên GitHub Actions dành cho thành viên nhóm và AI Agent.

---

## 1. Cấu trúc & Quy ước Thư mục `report/`

```text
report/
├── README.md                                  # Bảng xếp hạng tự động sinh bởi CI (KHÔNG sửa tay)
├── ai-guides.md                               # Tài liệu hướng dẫn này
├── baseline/                                  # Tài nguyên đề bài công bố (chỉ đọc / đánh giá)
└── checkpoint/
    └── <algorithm>/                           # Tên thuật toán viết thường (vd: mappo, qmix)
        └── <version>/                         # Phiên bản (vd: v1, v1_noone, v1.1, v2)
            ├── <algo>_results_A.json          # [BẮT BUỘC] Đúng 1 tệp JSON kết quả đánh giá
            ├── <algo>_training_curves.png     # [TÙY CHỌN] Biểu đồ quá trình huấn luyện
            └── run_log.md                     # [TÙY CHỌN] Nhật ký train_tail & hành vi chiến thuật

scripts/
├── generate_report.py                         # Script CI kiểm định checkpoint & sinh report/README.md
└── sync_notebooks.py                          # Script CI đồng bộ src/ vào ## 5 và ## 6 của notebook
```

### Quy tắc Bắt buộc đối với `report/checkpoint/`

1. **Cấm tuyệt đối tệp `*.pt`:** Không lưu trọng số mô hình (`.pt`) vào `report/checkpoint/`. CI sẽ **thất bại ngay lập tức** nếu phát hiện bất kỳ tệp `*.pt` nào.
2. **Mỗi phiên bản có đúng 1 tệp JSON:** Thư mục `<version>/` phải chứa duy nhất 1 tệp `*_results_A.json` (hoặc `results_A.json`) hợp lệ, có danh sách `rows` và `training_seconds <= 3602.0`.
3. **Quy ước đặt tên `<version>/`:** Bắt đầu bằng `v<major>` (tùy chọn `.minor`, `.patch` và hậu tố `_<tên>`), ví dụ `v1`, `v1_noone`, `v1.1`, `v2`. Khi có hai phiên bản đồng hạng hoàn toàn về mọi chỉ số, script ưu tiên phiên bản có số lớn hơn.
4. **Nhật ký phiên chạy (`run_log.md`):** Lưu các thông số bổ sung ngoài JSON (`Metadata`, `train_tail`, `tactical_behavior_hard`, trạng thái terminal) theo mẫu chuẩn tại Mục 5 bên dưới.

---

## 2. Script Sinh Báo cáo CI (`scripts/generate_report.py`)

Script chạy bằng Python 3 chuẩn (không cần thư viện ngoài) và thực hiện 3 nhiệm vụ:

1. **Kiểm định toàn bộ `report/checkpoint/`:**
   - Xác nhận không có tệp `*.pt`, mỗi phiên bản có đúng 1 tệp JSON hợp lệ và `training_seconds <= 3602.0`.
2. **Tổng hợp & Xếp hạng:**
   - Tạo **Leaderboard toàn bộ phân loại thuật toán** bằng cách lấy **version tốt nhất** làm đại diện cho từng phân loại trong `report/checkpoint/<algorithm>/`.
   - Sinh **bảng xếp hạng đầy đủ cho từng phân loại** (mỗi phân loại là một mục riêng, liệt kê toàn bộ các version từ cao xuống thấp).
   - Chỉ thống kê kết quả đối đầu `base_policy` cho 3 kịch bản: `hard_to_hard`, `easy_to_hard`, `easy_to_easy`.
   - Sắp xếp bảng từ **Win Rate cao xuống thấp** theo thứ tự ưu tiên: `hard_to_hard` → `easy_to_hard` → `easy_to_easy` (nếu bằng Win Rate ở cùng mức ưu tiên sẽ xét tiếp `K/D` giảm dần).
3. **Sinh hoặc kiểm tra `report/README.md`:**
   - Cập nhật `report/README.md`:
     ```bash
     python scripts/generate_report.py
     ```
   - Kiểm tra đồng bộ cho CI (trả về mã lỗi `1` nếu `report/README.md` bị lệch):
     ```bash
     python scripts/generate_report.py --check
     ```

---

## 3. Quy trình GitHub Actions CI (`.github/workflows/report-ci.yml`)

Workflow kích hoạt khi có thay đổi trong `report/checkpoint/**`, `scripts/generate_report.py`, `report/README.md`, hoặc `.github/workflows/report-ci.yml` (và hỗ trợ chạy thủ công qua `workflow_dispatch`):

- **Trên Pull Request (`pull_request`):** Chạy `python scripts/generate_report.py --check` để đảm bảo `report/README.md` đồng bộ với checkpoint mới và không vi phạm quy tắc `*.pt` / ngân sách thời gian.
- **Trên Push vào `main`/`master` (`push`) hoặc `workflow_dispatch`:** Chạy `generate_report.py` để tự động cập nhật `report/README.md`, chạy lại `--check`, và tự động commit nếu `report/README.md` có thay đổi (`chore(report): update report/README.md [skip ci]`).

---

## 4. Quy trình Bắt buộc khi Bổ sung Checkpoint Mới

1. Tạo thư mục `report/checkpoint/<algorithm>/<version>/` với tên phiên bản tăng dần.
2. Đặt tệp `*_results_A.json` (và tùy chọn `*_training_curves.png`, `run_log.md`) vào thư mục mới; tuyệt đối không đưa file `*.pt` vào.
3. **Không sửa tay `report/README.md`**. Luôn chạy:
   ```bash
   python scripts/generate_report.py
   python scripts/generate_report.py --check
   ```
4. Nếu có thay đổi kiến trúc, hàm thưởng hoặc siêu tham số so với phiên bản trước, ghi nối tiếp mục `ADR-00X` vào [`docs/agents/[0] ADR.md`](../docs/agents/[0] ADR.md).

---

## 5. Template Chuẩn `run_log.md`

Sao chép mẫu dưới đây vào `report/checkpoint/<algorithm>/<version>/run_log.md` khi bổ sung kết quả chạy mới:

```markdown
# Nhật ký Phiên chạy: <ALGORITHM> (`<version>` — `<spec_version>`)

> Dữ liệu trích xuất bổ sung từ nhật ký huấn luyện (những thông số chi tiết không có trong `*_results_A.json`).

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `YYYY-MM-DD`
- **Thuật toán / Họ:** `<algorithm>` (`policy-based` | `value-based`)
- **Tham chiếu thiết kế:** `<spec_version>` (`ADR-00X`)
- **Phần cứng:** `<GPU / CPU>`
- **Chế độ chạy:** `Full Run` | `Smoke Test`
- **Thời gian huấn luyện:** `easy = <X>s` | `hard = <Y>s` | **Tổng = `<Total>s` / `3600s`**

## 2. Chỉ số Huấn luyện Cuối kỳ (`train_tail`)

| Chế độ | Env Steps | Thời gian (phút) | Episodes | Snapshots | Loss | Win | Death % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy_last` | ... | ... | ... | ... | ... | ... | ... |
| `hard_last` | ... | ... | ... | ... | ... | ... | ... |

## 3. Phân tích Hành vi Chiến thuật (`tactical_behavior_hard`)

- **Số bước bị thương (`wounded_steps`):** `...`
- **Tỷ lệ bị thương đứng trên `green_zone`:** `...%`
- **Tỷ lệ bị thương đứng trên `red_zone`:** `...%`
- **Độ chính xác đòn đánh hợp lệ (`valid_attack_precision_pct`):** `...%`

## 4. Trạng thái Terminal

```text
Không có lỗi
```
```
