# 02. Các Quy tắc Bắt buộc & Checklist Kiểm tra Trước Khi Nộp Bài

Mọi thành viên và AI Agent phải đối chiếu danh sách này trước mỗi lần commit code hoặc chạy phiên bản nộp bài trên Kaggle. Chỉ một vi phạm nhỏ ở phần cấm cũng có thể dẫn đến hủy kết quả bài tập lớn.

---

## 1. Bảng Phân định Ranh giới: Được Phép vs. Cấm Tuyệt Đối

| Hạng mục | ĐƯỢC PHÉP thay đổi / tùy biến | CẤM TUYỆT ĐỐI |
| :--- | :--- | :--- |
| **Môi trường (`battle_zones`)** | Truyền tham số `reward_args` (`step_reward`, `dead_penalty`, `attack_penalty`, `attack_opponent_reward`) vào `bz.parallel_env()` **chỉ trong lúc train**. | Sửa bất kỳ file C++/Python nào trong `battle_zones/`; thay đổi tốc độ hồi máu, sát thương, tầm nhìn hay kích thước bản đồ. |
| **Quan sát & Trạng thái** | Biến đổi đặc trưng bên trong hàm `forward(obs)` của mạng từ chính tensor `(N, 13, 13, 7)` đầu vào; dùng `env.state()` `(45, 45, 7)` cho Critic/Mixer **trong lúc train**. | Đưa `env.state()`, tọa độ toàn cục hoặc thông tin ngoài tầm nhìn `13x13` vào mạng Actor/AgentQ khi thực thi thi đấu. |
| **Đối thủ Huấn luyện & Trọng số** | Dùng `RandomPolicy`, **Self-Play**, **Prioritized Fictitious Self-Play (PFSP)**, League các checkpoint tự sinh trong cùng phiên chạy 60 phút, Curriculum từ dễ đến khó. | Nạp bất kỳ trọng số đã train sẵn từ bên ngoài notebook. **Theo quy định dự án đã chốt: CẤM dùng `base_policy_hard.pt` để khởi tạo trọng số hoặc làm đối thủ trong lúc train** (chỉ dùng để đánh giá & phân tích lỗi). |
| **Hàm Đánh giá Chính thức** | Viết thêm hàm phân tích phụ trợ riêng ở cell chẩn đoán (ví dụ đo tỷ lệ đứng vùng xanh/đỏ) sau khi đã chạy xong đánh giá chuẩn. | Sửa đổi `EVAL_SEED = 2026_12_16`, `run_episode()`, `evaluate()`, số lượng ván (`20`, `50`, `50`) hoặc công thức tính `win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio`. |
| **Ngân sách Tính toán** | Phân bổ linh hoạt thời gian giữa `easy` và `hard` (ví dụ `18 phút` Easy + `37 phút` Hard = `55 phút`), miễn sao tổng thời gian train $\le 60$ phút. Chạy đánh giá ngoài ngân sách train. | Để tổng thời gian train (`Easy + Hard`) vượt quá **3600 giây (60 phút)** trên Kaggle GPU, hoặc chia việc train ra nhiều notebook/phiên ẩn bên ngoài. |
| **Định dạng Mô hình Xuất** | Bọc mạng Q-network bằng `QToLogits`, hoặc gắn mặt nạ che hành động không hợp lệ bằng hằng số hữu hạn `-1e8` bên trong `forward(obs)`. | Xuất mô hình không nạp được bằng `torch.jit.load()`, sai kích thước `(N, 21)`, hoặc chứa `NaN` / `Inf` / `-Inf` làm gãy `assert torch.isfinite(logits).all()`. |

---

## 2. Quy định Riêng cho Từng Mốc Nộp Bài

### 2.1. Trước Deadline Subtask A (23:59 ngày 08/12/2026)

1. **Bắt buộc chạy bằng `Save Version -> Save & Run All (Commit)` trên Kaggle:**
   - Bản lưu nhanh (*Quick Save*) hoặc link nháp (*Draft*) **không được chấp nhận**.
   - Notebook phải chạy liền mạch từ cell đầu đến cell cuối không báo lỗi, hiển thị rõ log quá trình train, thời gian thực thi của `easy`, `hard` và tổng cộng (`<= 60` phút).
2. **Đủ 8 hạng mục đầu ra của Subtask A:**
   - Link Kaggle Version hoàn tất của `A_value_based` (QMIX).
   - Link Kaggle Version hoàn tất của `A_policy_based` (MAPPO).
   - 4 file mô hình TorchScript: `qmix_easy.pt`, `qmix_hard.pt`, `mappo_easy.pt`, `mappo_hard.pt`.
   - 1 file `results_A.json` tổng hợp kết quả chính thức của **cả 2 thuật toán** (gộp bằng `scripts/verify_and_merge.py --merge`).
   - Tên chính xác của thuật toán và file `.pt` được đề cử thi đấu Subtask B (ví dụ: `MAPPO — mappo_hard.pt`).

### 2.2. Trong Giai đoạn Subtask B (09/12 – 12/12/2026)

- **Tuyệt đối không sửa thuật toán, không fine-tune thêm dù chỉ 1 bước.**
- Chỉ cập nhật danh sách đường dẫn `SUBTASK_B_BASELINES` và cờ `RUN_MODE = 'subtask_b_only'` tại **Cell Cấu hình (Section 4)** để nạp lại file `.pt` đã đóng băng từ Subtask A, đấu 50 ván `hard` với từng baseline và xuất `results_B.json`.

### 2.3. Liêm chính Học thuật & Báo cáo IEEE (16/12/2026)

- Báo cáo định dạng **IEEE PDF, tối đa 8 trang** (chưa kể References và Appendix).
- Phải trích dẫn đầy đủ các bài báo gốc (MAgent, PettingZoo, PPO, MAPPO, VDN, QMIX, PBRS, PopArt, PFSP) và các kho mã nguồn tham khảo (starter kit của môn học, EPyMARL/CleanRL nếu tham khảo ý tưởng).
- **Khai báo minh bạch việc sử dụng công cụ AI hỗ trợ** trong báo cáo theo đúng yêu cầu tại mục 6 của `description.pdf`.

---

## 3. Checklist Tự Kiểm tra Nhanh Trước Khi Commit Kaggle

- [ ] Đã chạy `python scripts/verify_and_merge.py --self-test-merge --verify` và nhận kết quả `[PASS]`.
- [ ] Biến `SMOKE_TEST` trong notebook đã đổi thành `False` (khi chạy nộp bài thật).
- [ ] `RUN_MODE` đang đặt là `'train_and_eval_a'` (cho Subtask A).
- [ ] Đã gắn đủ Dataset `kimanh2002/battle-zones` và Model `kimanh2002/base-policy` vào cột Input của Kaggle Notebook.
- [ ] Đã bật **GPU Accelerator** (T4 x2 hoặc P100) và bật **Internet ON** trên Kaggle.
- [ ] Sau khi chạy xong Commit, kiểm tra mục **Output** của Kaggle có đủ `<algo>_easy.pt`, `<algo>_hard.pt`, `<algo>_results_A.json`, `results_A.json` và hình vẽ đường cong huấn luyện.
