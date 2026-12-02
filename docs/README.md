# Tài liệu Dự án Battle-Zones MARL (`docs/`)

Thư mục `docs/` tập trung toàn bộ tài liệu kỹ thuật, mô tả môi trường, kiến trúc hệ thống và cơ sở lý thuyết các thuật toán MARL của dự án.

> **Quy ước đặt tên file:** Các tài liệu trong `docs/` sử dụng chữ thường phân tách bằng dấu gạch ngang (`kebab-case.md`), ngoại trừ `README.md` ở đầu thư mục.

---

## Mục lục Tài liệu

| Tài liệu | Nội dung chính | Đối tượng / Mục đích sử dụng |
| :--- | :--- | :--- |
| [`architecture.md`](./architecture.md) | Bản đồ cấu trúc repository, kiến trúc CTDE (Train/Export/Eval), backbone thực thi 10 phần, quản trị ngân sách 60 phút và 4 hợp đồng giao diện bất biến. | Đọc đầu tiên để nắm khung hệ thống chung của cả hai nhánh thuật toán. |
| [`environment/guide.md`](./environment/guide.md) | Hướng dẫn chi tiết gói `battle_zones`, luồng thực thi vật lý C++ (`do_attack` $\to$ `starve` $\to$ `do_move`), quy ước tensor `(13, 13, 7)` / `(45, 45, 7)` và bảng ánh xạ 21 hành động `(dx, dy)`. | Tra cứu API môi trường, tọa độ quan sát/hành động và cơ chế vùng hồi máu. |
| [`environment/description.pdf`](./environment/description.pdf) | Tài liệu đặc tả gốc của bài toán MAgent Battle-Zones. | Đối chiếu yêu cầu đề bài và thông số nguyên bản. |
| [`agents/theory-and-adr.md`](./agents/theory-and-adr.md) | Cẩm nang lý thuyết MARL (Dec-POMDP, CTDE, MAPPO, QMIX, IGM, Zone-HP PBRS, PFSP), **Current Active Spec v1.0** và **Nhật ký Tiến hóa Thiết kế (Append-Only ADR)**. | Phục vụ nghiên cứu, nâng cấp thuật toán và viết báo cáo IEEE / vấn đáp. |
| [`agents/ippo.md`](./agents/ippo.md) | Phân tích chi tiết thuật toán **Independent PPO (IPPO)** đối chiếu trực tiếp với `notebooks/starter_kit.ipynb` (phân loại, GAE, PPO-Clip, bảng siêu tham số). | Tham khảo nền tảng thuật toán Policy-based khởi điểm (v0.0). |

---

## Lộ trình Đọc Nhanh

1. **Làm quen hệ thống:** Đọc [`architecture.md`](./architecture.md) $\to$ [`environment/guide.md`](./environment/guide.md).
2. **Hiểu thuật toán & lịch sử cải tiến:** Đọc [`agents/theory-and-adr.md`](./agents/theory-and-adr.md) (kèm [`agents/ippo.md`](./agents/ippo.md) nếu cần ôn kỹ nền tảng PPO/IPPO).
3. **Xem yêu cầu nộp bài, kết quả checkpoint & CI:** Xem thêm [`report/baseline/README.md`](../report/baseline/README.md), [`report/README.md`](../report/README.md) và [`report/ai-guides.md`](../report/ai-guides.md).
