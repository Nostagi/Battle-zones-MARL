# Nhật ký Thiết kế (ADR)

## Phần B. Đặc tả Thiết kế Đang Áp dụng ("Current Active Spec — v1.0")

> Mọi chỉnh sửa code hiện tại phải bám sát cấu hình chuẩn **v1.0** này cho đến khi có mục `ADR` mới ghi đè.

| Thành phần | `notebooks/Policy-based/mappo_noone.v1.ipynb` (**MAPPO v1.0**) | `notebooks/Value-based/qmix.v1.ipynb` (**QMIX v1.0**) |
| :--- | :--- | :--- |
| **Môi trường song song** | `NUM_ENVS = 4` (cùng tiến trình Python, an toàn với CUDA/OpenMP), `rollout_len = 64` $\Rightarrow 20,736$ mẫu/vòng lặp | `NUM_ENVS = 2` (cùng tiến trình Python), bước thu thập xen kẽ cập nhật TD mỗi `train_every = 4` |
| **Ngân sách thời gian** | `EASY_MINUTES = 18.0`, `HARD_MINUTES = 37.0` (Tổng 55/60 phút) | `EASY_MINUTES = 18.0`, `HARD_MINUTES = 37.0` (Tổng 55/60 phút) |
| **Kiến trúc Actor / Q** | `SpatialResActor`: 10 kênh nội suy từ 7 kênh gốc $\to$ Conv `13x13` $\to$ trích đặc trưng tại 21 tọa độ hành động + mặt nạ `-1e8` cho đòn đánh ô trống & tường | `DuelingSpatialAgentQ`: Cùng backbone không gian + tách nhánh $V(o)$ và $A(o,a)$ + mặt nạ `-1e8` + bọc `QToLogits(25.0)` khi xuất `.pt` |
| **Thành phần Tập trung (CTDE)** | `FastCentralCritic`: Pool trạng thái `45x45 -> 15x15` + vector tỷ lệ quân/HP toàn trận, chạy CNN toàn cục **1 lần/env/bước**, kèm `RunningMeanStd` (ValueNorm) | `MaskedQMIXMixer`: Hypernetwork từ trạng thái toàn cục `15x15` + thống kê quân số, trọng số không âm `F.softplus`, nhân `alive_mask / alive_count` + mất mát lai $\mathcal{L}_{\text{QMIX}} + 0.5\,\mathcal{L}_{\text{ind}}$ |
| **Tăng cường dữ liệu** | Lật dọc đối xứng ngẫu nhiên 50% (`y -> 12 - y`, đổi action qua `VFLIP_ACTION`) trong minibatch PPO | Lật dọc đối xứng ngẫu nhiên 50% trên cả `obs`, `next_obs`, `state`, `next_state` và `action` khi lấy mẫu Replay Buffer |
| **Chiến lược Đối thủ** | Khởi động vs `Random` (15% thời gian đầu hoặc tới khi `win >= 0.85`), sau đó bật **PFSP Self-Play Pool** (tối đa 12 snapshots). **Không chạm `base_policy_hard.pt`** | Khởi động vs `Random` (20% thời gian đầu hoặc tới khi `win >= 0.80`), sau đó bật **PFSP Self-Play Pool** (tối đa 10 snapshots). **Không chạm `base_policy_hard.pt`** |
| **Định hình phần thưởng** | `dead=-1.0, atk=-0.02, hit=+0.2, step=0.0` + `15%` team reward + **Zone-HP PBRS** (`c_app=0.04, c_zone=0.08`) + Truncation Bootstrapping | Cùng cấu hình `reward_args` + **Zone-HP PBRS** (`c_app=0.04, c_zone=0.08`) + lưu Replay Buffer nén `float16`/`uint8` (`6000` bước, `batch_size=32`, Polyak $\tau=0.005$) |

> **Cập nhật nhánh MAPPO (`notebooks/Policy-based/mappo.v1.ipynb` — MAPPO Baseline v1.0, xem `ADR-005`):** Nhánh `src/algorithms/mappo/` được thiết kế lại từ đầu theo kiến trúc **Shared Decentralized Actor + Centralized Dual-Value Critic** (`ObsEncoder [B,N,7,13,13]→[B,N,128]` dùng chung, `StateEncoder [B,7,45,45]→[B,128]` dùng AvgPool+MaxPool 3×3 + Residual CNN + GAP, `TeamValueHead(S)` + `IndividualValueHead(S, O_i)`, tách 2 GAE `self`/`team` và kết hợp $\hat{A}_{t,i}=\alpha\hat{A}_{t,i}^{self}+(1-\alpha)\hat{A}_t^{team}$). Lược bỏ toàn bộ thành phần nâng cao (`Transformer`, `2D RoPE`, `Cross-Attention`, `ActionEncoder`, `PopArt`, `Adaptive KL`, `channels_last`, `torch.compile`) để làm mốc baseline sạch trước khi ablation `v1.1–v1.5`.

---

## Phần C. Nhật ký Tiến hóa Thiết kế (Append-Only ADR Log)

> **QUY TẮC BẮT BUỘC:** Tuyệt đối **KHÔNG XÓA** các mục `ADR` bên dưới. Mỗi khi có kết quả chạy mới từ Kaggle dẫn đến việc sửa kiến trúc, hàm thưởng hoặc siêu tham số, hãy thêm nối tiếp `ADR-002`, `ADR-003`... ở cuối tài liệu này.

### ADR-001 — Chuyển đổi từ Starter Baselines (v0.0) sang Kiến trúc Không gian + PFSP MAPPO & Hybrid QMIX (v1.0)
- **Thời điểm:** Trước hạn nộp Subtask A (giai đoạn sau 25/11 – trước 08/12/2026).
- **Trạng thái cũ (v0.0 — Starter Templates) & Bằng chứng thực nghiệm (`logs/00_baseline_empirical_diagnosis.md`):**
  - `starter_kit.ipynb` (IPPO) và `value-based-baseline.ipynb` (VDN) chỉ huấn luyện đơn luồng (1 env) chống lại `RandomPolicy`.
  - Kết quả thực chạy của VDN v0.0 trên GPU Tesla T4 (55 phút): Thắng `RandomPolicy` **100%** ở cả Easy và Hard, nhưng khi đánh giá chính thức trước `base_policy_hard.pt` thì **thua 100% ở Easy (0% win, mất sạch 100% quân chỉ sau 66 bước, K/D = 0.10)** và **thua 98% ở Hard (0% win, 2% draw, K/D = 0.01)**.
- **Nguyên nhân thất bại của v0.0:**
  1. Chỉ đấu với `RandomPolicy` khiến tác tử học chiến thuật "lao thẳng lên chém bừa", hoàn toàn sụp đổ trước đối thủ biết giữ cự ly và tập trung hỏa lực.
  2. Tác tử lãng phí lượng lớn hành động chém vào ô trống trong giai đoạn khám phá và dùng lớp `Flatten` làm mất cấu trúc tọa độ hành động.
  3. Ở nhánh Value-based (VDN), `replay_size = 512` quá nhỏ (chỉ bằng ~1 ván đấu), `batch_size = 8`, không dùng trạng thái toàn cục `s`, và chia trung bình phần thưởng đội cho 81 quân làm triệt tiêu tín hiệu học cá nhân.
  4. Ở nhánh Policy-based (MAPPO starter), `CentralCritic` gọi mạng CNN toàn cục lặp lại 81 lần/bước, thiếu chuẩn hóa giá trị `ValueNorm` và bỏ sót `Truncation Bootstrapping`.
  5. Chưa có cơ chế khuyến khích sử dụng vùng xanh/vùng đỏ trong hàm thế năng PBRS và chưa có cell xuất `results_B.json` cho giai đoạn đóng băng code.
- **Quyết định thay đổi sang v1.0:**
  - Thiết kế mới hoàn toàn `notebooks/A_policy_based.ipynb` (**MAPPO v1.0**) và `notebooks/A_value_based.ipynb` (**QMIX v1.0**) theo đúng bảng **Current Active Spec — v1.0** ở Phần B (Spatial Action Head + Invalid Attack Mask `-1e8` + Zone-HP PBRS + PFSP Self-Play + Multi-Env in-process + lật dọc đối xứng + tích hợp sẵn bộ phân tích hành vi & Subtask B).
- **Chỉ số cần kiểm chứng ở lần chạy Kaggle tiếp theo (`logs/01_...`):**
  - Thời gian chạy tổng `train_seconds_used <= 3400s` (< 3600s).
  - Tỷ lệ thắng trước `RandomPolicy` giữ vững `~100%`, đồng thời tỷ lệ thắng / K/D trước `base_policy_hard.pt` cải thiện vượt bậc so với mốc `0% win` của v0.0 (mà hoàn toàn không dùng `base_policy_hard.pt` trong lúc train).

---

### Mẫu Ghi Chép Cho Các Lần Thay Đổi Tiếp Theo (Copy khối này xuống dưới khi nâng cấp v1.1, v1.2...)

```markdown
### ADR-00X — [Tiêu đề ngắn gọn của thay đổi] (v1.X)
- **Ngày & Người/Agent thực hiện:** YYYY-MM-DD
- **Dựa trên bằng chứng Log số:** `logs/XX_ten_file_log.md` (tóm tắt win rate, K/D, loss, hiện tượng gặp phải).
- **Chẩn đoán nguyên nhân hạn chế của bản trước:** (Vì sao thiết kế trước chưa đạt kỳ vọng?)
- **Nội dung thay đổi & Lý thuyết áp dụng:** (Đã sửa phần nào trong kiến trúc / reward / PFSP / siêu tham số? Tại sao?)
- **Kết quả kỳ vọng & Cách kiểm chứng:** (Sẽ đo chỉ số nào ở lần chạy tiếp theo?)
```
