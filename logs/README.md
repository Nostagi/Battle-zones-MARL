# Kho Lưu trữ Log Thực nghiệm & Chẩn đoán Nghiên cứu (`logs/`)

Thư mục này lưu toàn bộ bằng chứng chạy thực tế của các phiên bản thuật toán trên Kaggle (hoặc máy Linux/WSL). Đây là nguồn dữ liệu đối chứng trực tiếp để:
1. Phát hiện lỗi hoặc điểm nghẽn chiến thuật sau mỗi lần chạy để quyết định hướng nâng cấp kế tiếp (`ADR-00X`).
2. Trích xuất bảng số liệu chuẩn xác cho **Báo cáo IEEE 8 trang (25% điểm)** — đặc biệt cho bảng kết quả Subtask A và phần **Ablation Study** (so sánh v0.0 vs. v1.0 vs. v1.1...).

---

## 1. Quy ước Đặt tên File Log

Đặt tên theo thứ tự tăng dần để dễ tra cứu lịch sử tiến hóa:

```text
logs/
├── 00_baseline_empirical_diagnosis.md     # Dữ liệu đối chứng gốc v0.0 (IPPO starter & VDN starter)
├── 01_mappo_v1.0_smoke_or_full.md         # Lần chạy đầu tiên của A_policy_based.ipynb (MAPPO v1.0)
├── 02_qmix_v1.0_smoke_or_full.md          # Lần chạy đầu tiên của A_value_based.ipynb (QMIX v1.0)
├── 03_<algo>_v1.1_<mo_ta_ngan>.md         # Các bản tinh chỉnh tiếp theo (nếu có)
└── TEMPLATE_RUN_LOG.md                    # Biểu mẫu copy ra để điền sau mỗi lần chạy Kaggle
```

---

## 2. Cách Ghi Log Chỉ Trong 30 Giây Sau Mỗi Lần Chạy Kaggle

Cả hai notebook `notebooks/A_policy_based.ipynb` và `notebooks/A_value_based.ipynb` đều đã được lập trình sẵn một **Cell Tổng hợp Log Tự động** ở cuối bài.

Khi Kaggle chạy xong:
1. Nhân bản file `logs/TEMPLATE_RUN_LOG.md` thành tên mới (ví dụ `logs/01_mappo_v1.0_kaggle_t4.md`).
2. Mở notebook đã chạy trên Kaggle, copy nguyên khối văn bản nằm giữa:
   `========== BEGIN KAGGLE RUN LOG ==========` và `========== END KAGGLE RUN LOG ==========`
   rồi dán thẳng vào mục **2. Raw Output Summary** của file log.
3. Gửi file log mới đó cho AI Agent (hoặc tự đọc theo bảng chẩn đoán bên dưới) để phân tích. Nếu quyết định sửa code sang phiên bản mới, bắt buộc ghi nối tiếp một mục `ADR` mới trong `docs/project/03_THEORY_AND_DESIGN_EVOLUTION.md`.

---

## 3. Bảng Đọc Bệnh Nhanh Từ Log Thực Nghiệm

| Triệu chứng trong Log | Nguyên nhân Thường gặp | Hướng Xử lý Kỹ thuật |
| :--- | :--- | :--- |
| Thắng `Random` 100%, nhưng thua `base_policy` > 80% (`death_pct` > 85%, trận kết thúc rất sớm < 120 bước) | Quá khớp với đối thủ yếu hoặc Pool PFSP chuyển sang Self-Play quá muộn / ít đa dạng. | Giảm thời gian warm-up với `Random` (xuống ~10% ngân sách), tăng tần suất lưu snapshot PFSP, kiểm tra hệ số `dead_penalty` (`-1.0 -> -1.5`). |
| Hòa (`draw`) hoặc thắng sát nút ở bước `mean_len = 500`, cả hai bên đều còn > 60 quân | Cả hai bên học thói quen phòng thủ co cụm ở vùng xanh, ngại giao tranh do phạt chết quá nặng. | Tăng nhẹ `approach_coef` hoặc thưởng gây sát thương `attack_opponent_reward` (`0.2 -> 0.25`), giảm nhẹ `dead_penalty`. |
| `Easy -> Easy` thắng cao trước `base_policy`, nhưng `Easy -> Hard (transfer)` tụt thê thảm | Mạng học vẹt vị trí vùng đỏ ở trung tâm bản đồ `easy` thay vì nhìn kênh 5–6 (`red_zone`, `green_zone`). | Kiểm tra lật dọc đối xứng (`VFLIP`) và tăng hệ số `zone_hp_coef` để ép mạng dựa trực tiếp vào kênh vùng cục bộ. |
| Số bước môi trường `env_steps` trong 55 phút quá thấp (< 120,000 bước) | Nghẽn cổ chai CPU/GPU (gọi mạng lắt nhắt hoặc copy dữ liệu qua lại CPU-GPU nhiều lần). | Kiểm tra `NUM_ENVS` (giữ `4` cho MAPPO, `2` cho QMIX) và đảm bảo tensor buffer nằm sẵn trên `DEVICE`. |
| Ở QMIX: `loss` giảm về ~0 rất sớm nhưng `win` dao động ngẫu nhiên | Tín hiệu phần thưởng đội bị loãng hoặc `epsilon` giảm quá chậm / `greedy_logit` bị lệch. | Tăng trọng số `ind_td_coef` (`0.5 -> 0.8`), kiểm tra tốc độ giảm `epsilon_decay_steps` khớp với tổng số bước thực tế trong 18/37 phút. |
