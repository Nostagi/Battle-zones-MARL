# Thư mục `scripts/` — Công cụ Đồng bộ & CI Tự động

Thư mục này chứa các script Python chuẩn (không cần cài thêm thư viện ngoài) phục vụ kiểm định và đồng bộ tự động qua GitHub Actions.

## 1. Danh sách Script

| Script | Mục đích | Workflow CI tương ứng |
|---|---|---|
| [`generate_report.py`](./generate_report.py) | Kiểm định `report/checkpoint/` (cấm `*.pt`, kiểm tra JSON schema & ngân sách `<= 3602s`) và sinh [`report/README.md`](../report/README.md) | [`.github/workflows/report-ci.yml`](../.github/workflows/report-ci.yml) |
| [`sync_notebooks.py`](./sync_notebooks.py) | Đồng bộ mã nguồn từ `src/` vào các mục `## 5` và `## 6` của notebook dựa trên cấu hình `NOTEBOOK_CONFIGS` | [`.github/workflows/sync-notebooks.yml`](../.github/workflows/sync-notebooks.yml) |

## 2. Cách sử dụng Local

```bash
# Kiểm tra và cập nhật report/README.md
python scripts/generate_report.py
python scripts/generate_report.py --check

# Kiểm tra và đồng bộ src/ -> notebooks/
python scripts/sync_notebooks.py
python scripts/sync_notebooks.py --check
```

## 3. Mở rộng cho Notebook Mới (`NOTEBOOK_CONFIGS`)

Trong [`sync_notebooks.py`](./sync_notebooks.py), chỉ cần thêm một dict mới vào danh sách `NOTEBOOK_CONFIGS` gồm:
- `notebook`: đường dẫn tương đối tới tệp `.ipynb` đích.
- `modules`: danh sách ánh xạ từng mục (`section`, `header`) tới 1 hoặc nhiều `sources` trong `src/` (hỗ trợ `include_defs`, `exclude_defs`, `strip_bases`).

Script tự động cắt AST giữ nguyên decorator/comment gốc, loại bỏ `from src...` và loại bỏ mọi `import` trùng lặp hoặc không dùng tới để notebook chạy độc lập 100%.
