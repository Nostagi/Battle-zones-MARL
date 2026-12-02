# 03. Cơ sở Lý thuyết MARL (Dễ Hiểu) & Nhật ký Tiến hóa Thiết kế (ADR)

Tài liệu này có **hai vai trò sống còn**:
1. **Dành cho thành viên nhóm:** Giải thích toàn bộ kiến thức lý thuyết từ gốc đến ngọn bằng ngôn ngữ bình dân, trực quan kèm công thức chuẩn để **viết Báo cáo IEEE (25% điểm)** và **trả lời Phỏng vấn cá nhân (25% điểm)** ngay cả khi chưa rành sâu về RL.
2. **Dành cho nghiên cứu & AI Agent:** Lưu giữ **Thiết kế Hiện hành Mới nhất (Current Active Spec)** và **Nhật ký Tiến hóa Thiết kế (Append-Only ADR)** để ghi lại toàn bộ lịch sử *"cách cũ ra sao -> log báo lỗi gì -> tại sao đổi sang cách mới"*, tuyệt đối không xóa bỏ lịch sử thử sai.

---

## Phần A. Cẩm nang Lý thuyết Cốt lõi (Đọc Hiểu Nhanh & Trả lời Vấn đáp)

### 1. Mô hình hóa Bài toán: Dec-POMDP là gì?

- **MDP (Đơn tác tử, thấy hết bản đồ):** Giống chơi cờ vua 1 chọi 1 — nhìn thấy toàn bộ bàn cờ.
- **Dec-POMDP (Đa tác tử, mù cục bộ, điều khiển độc lập):** Chính là `battle_zones`.
  - **Partially Observable (Quan sát một phần - PO):** Mỗi người lính chỉ nhìn thấy ô vuông `13x13` quanh mình (bán kính 6 ô), không biết ở góc kia bản đồ đồng đội đang thắng hay thua, vùng xanh nằm ở đâu.
  - **Decentralized (Phi tập trung - Dec):** Lúc ra trận thi đấu, 81 người lính không được dùng bộ đàm chung hay nhìn bản đồ tổng `45x45`; ai nhìn thấy gì quanh mình thì tự ra quyết định hành động `0..20`.
- **Bộ 8 thành phần toán học (viết vào mục Problem Formulation của báo cáo):**
  $$\mathcal{M} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}, P, \{R_i\}, \{\Omega_i\}, O, \gamma \rangle$$
  với $|\mathcal{N}| = 81$ tác tử, trạng thái toàn cục $s \in \mathbb{R}^{45 \times 45 \times 7}$, quan sát cục bộ $o_i \in \mathbb{R}^{13 \times 13 \times 7}$, hành động $a_i \in \{0, \dots, 20\}$, hệ số chiết khấu $\gamma = 0.99$.

### 2. Khung CTDE & Chia sẻ Tham số (Parameter Sharing)

- **Vấn đề:** Nếu lúc học cũng bắt mỗi người lính "tự bơi" với tầm nhìn hẹp `13x13`, việc học cực kỳ nhiễu vì không hiểu cục diện toàn trận (**Non-Stationarity** — môi trường biến động liên tục do 161 tác tử kia cũng đang di chuyển và thay đổi cách đánh).
- **Giải pháp CTDE (Centralized Training with Decentralized Execution — Huấn luyện Tập trung, Thực thi Phi tập trung):**
  - **Lúc học (Centralized Training):** Cho phép một "Huấn luyện viên trưởng" (Critic trong MAPPO hoặc Mixer trong QMIX) nhìn toàn cảnh bản đồ `45x45` từ trên cao để chấm điểm và chỉ dạy chính xác.
  - **Lúc thi đấu (Decentralized Execution):** Cất "Huấn luyện viên trưởng" đi, chỉ xuất ra bộ não cá nhân (`Actor` hoặc `AgentQ`) nhận đúng `13x13` để đúng luật thi đấu.
- **Parameter Sharing (Chia sẻ tham số):** Thay vì tạo 81 mạng nơ-ron riêng cho 81 người lính (tốn gấp 81 lần bộ nhớ và dữ liệu), cả 81 lính dùng **chung 1 bộ trọng số mạng duy nhất**. Mỗi bước môi trường sinh ra cùng lúc 81 trải nghiệm học tập, giúp tốc độ học nhanh gấp 81 lần! (Dù chung não, mỗi lính đứng ở vị trí khác nhau sẽ có quan sát $o_i$ khác nhau nên vẫn hành động khác nhau).

---

### 3. Nhánh Policy-Based: Từ PPO đến MAPPO Cải tiến

#### 3.1. Trực giác về Actor-Critic, GAE và PPO-Clip
- **Actor ($\pi_\theta(a_i \mid o_i)$):** Người ra đòn — nhìn `13x13` và xuất ra xác suất cho 21 hành động.
- **Critic ($V_\phi(o_i, s)$):** Giám khảo — nhìn cả góc nhìn cá nhân $o_i$ lẫn bản đồ toàn cục $s$ để dự đoán: *"Từ tình huống này đến hết trận, trung bình kiếm được bao nhiêu điểm?"*.
- **Hàm lợi thế (Advantage $A_t$) & GAE($\gamma, \lambda$):**
  - Nếu người lính vừa thực hiện hành động $a_t$ và kết quả thực tế tốt hơn mức Giám khảo dự đoán ($A_t > 0$), ta tăng xác suất chọn hành động đó. Nếu tệ hơn ($A_t < 0$), ta giảm xác suất.
  - **GAE (Generalized Advantage Estimation)** kết hợp sai số từng bước $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ với hệ số $\lambda = 0.95$ để cân bằng giữa **độ chệch thấp** (như tính tổng hết trận Monte Carlo) và **phương sai thấp** (như tính 1 bước TD).
- **Tại sao cần PPO-Clip?**
  - Nếu thấy 1 hành động tốt mà cập nhật trọng số quá mạnh, mạng nơ-ron sẽ bị trượt chân sụp đổ (**Policy Collapse**). PPO đặt "dây an toàn" bằng tỷ số xác suất mới/cũ $r_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}$ và cắt cụt trong đoạn $[1-\epsilon, 1+\epsilon]$ ($\epsilon = 0.2$):
    $$\mathcal{L}^{\text{CLIP}}(\theta) = -\mathbb{E} \left[ \min\big(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big) \right]$$

#### 3.2. Điểm khác biệt giữa IPPO (`starter_kit`) và MAPPO (`A_policy_based.ipynb`)
- **IPPO:** Critic bị mù toàn cục, chỉ nhìn `V(o_i)` (`13x13`).
- **MAPPO:** Critic nhìn toàn bản đồ `V(o_i, s)` (`45x45` + thống kê quân số/máu 2 phe), do đó đánh giá giá trị tình huống chính xác hơn hẳn khi giao tranh quy mô lớn.
- **Running Value Normalization (PopArt-lite):** Khi đấu với các đối thủ mạnh yếu khác nhau trong Self-Play, thang điểm phần thưởng dao động rất mạnh (lúc thắng đậm `+6`, lúc giằng co `-0.5`). Chuẩn hóa mục tiêu của Critic về trung bình `0`, phương sai `1` theo thống kê trượt giúp Critic luôn học ổn định.

---

### 4. Nhánh Value-Based: Từ DQN, VDN đến QMIX Cải tiến

#### 4.1. Trực giác về Hàm Q, Double DQN và Dueling Network
- Thay vì học xác suất, mạng học trực tiếp **điểm kỳ vọng $Q(o_i, a_i)$** của từng hành động trong 21 hành động, rồi chọn hành động điểm cao nhất (`argmax`).
- **Double DQN:** Tách mạng **Online** (dùng để chọn hành động tốt nhất kế tiếp $a^* = \arg\max_a Q_{\text{online}}(o', a)$) và mạng **Target** (dùng để chấm điểm hành động đó $Q_{\text{target}}(o', a^*)$) nhằm chống bệnh **ảo tưởng điểm số (Overestimation Bias)**.
- **Dueling Architecture:** Tách đầu ra thành $Q(o, a) = V(o) + \big(A(o, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(o, a')\big)$. Giúp mạng nhận ra ngay *"đứng ở vùng xanh đầy đồng đội là tốt ($V(o)$ cao)"* bất kể bước tiếp theo nhích sang trái hay phải!

#### 4.2. VDN vs. QMIX và Nguyên lý Đơn điệu IGM (Câu hỏi tủ khi Phỏng vấn!)
- **Bài toán phân bổ công trạng (Credit Assignment):** Cả đội phối hợp giết địch, làm sao từ tổng giá trị cả đội $Q_{\text{tot}}$ suy ra đóng góp của từng cá nhân $Q_i$ mà lúc thi đấu cá nhân tự chọn $\arg\max_{a_i} Q_i$ vẫn khớp với lựa chọn tốt nhất cho cả đội?
- **Điều kiện IGM (Individual-Global-Max):**
  $$\arg\max_{\mathbf{a}} Q_{\text{tot}}(s, \mathbf{a}) = \begin{pmatrix} \arg\max_{a_1} Q_1(o_1, a_1) \\ \vdots \\ \arg\max_{a_N} Q_N(o_N, a_N) \end{pmatrix}$$
- **VDN (Starter baseline):** Giả sử thô sơ rằng giá trị cả đội chỉ là tổng cộng tuyến tính: $Q_{\text{tot}} = \frac{1}{N}\sum_i m_i Q_i$. Nhược điểm: **Không hề sử dụng trạng thái toàn cục $s$**, coi đóng góp mọi người lính ngang nhau trong mọi hoàn cảnh.
- **QMIX (`A_value_based.ipynb`):** Đảm bảo IGM bằng điều kiện đủ phi tuyến: **ép đạo hàm riêng luôn không âm** ($\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0, \forall i$).
  - Cách làm: Dùng một mạng sinh trọng số (**Hypernetwork**) nhận trạng thái toàn cục $s$ (`45x45x7`), sinh ra các ma trận trọng số của mạng trộn (Mixing Network) đi qua hàm dương `softplus` / `abs` ($W_1(s) \ge 0, W_2(s) \ge 0$).
  - Khi đó, QMIX biểu diễn được các tương tác phi tuyến phụ thuộc bối cảnh trận đấu (ví dụ khi đội đang ít quân hơn, giá trị bảo toàn mạng của các cá nhân còn sống được Hypernetwork tự động đẩy trọng số cao hơn) mà vẫn cho phép từng lính chọn `argmax Q_i` độc lập 100% lúc thi đấu!
- **Nâng cấp Hybrid QMIX + Individual TD cho quy mô 81 quân:**
  - Với $N=81$ quân, nếu chỉ học từ 1 con số tổng $Q_{\text{tot}}$ duy nhất, tín hiệu đạo hàm chia cho 81 người lính bị loãng đi 81 lần. Ta cộng thêm hàm mất mát TD cá nhân có mặt nạ sinh tồn ($\mathcal{L} = \mathcal{L}_{\text{QMIX}} + \lambda_{\text{ind}} \mathcal{L}_{\text{ind}}$), giúp mạng cục bộ học kỹ năng vi mô (đánh trúng, né tường, rút về vùng xanh) cực nhanh trong 60 phút, trong khi QMIX Mixer điều phối mục tiêu chung toàn đội.

---

### 5. Ba Kỹ thuật Chiến thuật Chung Tạo Đột phá Trong 60 Phút

1. **Spatial Action-Aligned Head + Invalid Attack Masking (Thiên kiến không gian & Lọc đòn đánh ô trống):**
   - Giữ nguyên bản đồ đặc trưng `13x13` qua các lớp Conv2d (`padding=1`), sau đó đọc trực tiếp vector đặc trưng tại đúng tọa độ `(6+dy, 6+dx)` của từng ô di chuyển và từng ô tấn công thay vì làm phẳng (`Flatten`) mù quáng.
   - Do C++ Engine xử lý **đánh trước, di chuyển sau**, đòn đánh vào ô không có địch (`obs[:, 6+dy, 6+dx, 3] == 0`) **chắc chắn trượt 100%**. Ta gán điểm âm lớn hữu hạn (`-1e8`) cho các đòn đánh vào ô trống ngay trong `forward(obs)`. Tác tử không bao giờ đánh khống ngay từ giây đầu tiên!
2. **Zone-HP Potential-Based Reward Shaping (PBRS — Định lý Ng et al., 1999):**
   - Định lý chứng minh mọi phần thưởng cộng thêm có dạng hiệu thế năng $F(o, o') = \gamma \Phi(o') - \Phi(o)$ **không làm sai lệch chính sách tối ưu** của trò chơi gốc.
   - Ta thiết kế hàm thế năng kết hợp 2 yếu tố:
     $$\Phi(o_i) = c_{\text{app}} \cdot \text{VisibleEnemies}(o_i) + c_{\text{zone}} \cdot (1 - \text{HP}_i) \cdot \big(\mathbb{I}_{\text{green}}(o_i) - \mathbb{I}_{\text{red}}(o_i)\big)$$
   - Ý nghĩa: Khi đầy máu ($\text{HP}_i = 1$), thành phần vùng bằng $0$, lính tập trung tiến lên giao tranh. Khi bị thương nặng ($1 - \text{HP}_i$ lớn), bước vào vùng xanh làm $\Phi(o')$ tăng vọt $\Rightarrow$ thưởng tức thì để học chiến thuật **rút lui hồi máu** và **tránh xa vùng đỏ khi yếu máu**!
3. **Prioritized Fictitious Self-Play (PFSP — Tự đấu Có Ưu tiên từ Lý thuyết Trò chơi):**
   - Nếu chỉ đấu với `RandomPolicy`, mô hình học thói quen lao lên chém bừa và thua trắng 0–100% khi gặp đối thủ biết giữ đội hình.
   - Ta duy trì một **Kho đối thủ lịch sử (Opponent Pool)** lưu các phiên bản chính mình ở các mốc thời gian trước đó (nhờ `mirror_blue=True`, mô hình tự đóng vai quân Xanh).
   - Thay vì bốc thăm đều, PFSP ưu tiên chọn những đối thủ mà mô hình hiện tại còn đang gặp khó khăn với trọng số $(1 - \text{win\_rate})^2$, kết hợp đấu phiên bản mới nhất và một tỷ lệ nhỏ `RandomPolicy` để không quên cách dứt điểm nhanh đối thủ yếu.

---

## Phần B. Đặc tả Thiết kế Đang Áp dụng ("Current Active Spec — v1.0")

> Mọi chỉnh sửa code hiện tại phải bám sát cấu hình chuẩn **v1.0** này cho đến khi có mục `ADR` mới ghi đè.

| Thành phần | `notebooks/A_policy_based.ipynb` (**MAPPO v1.0**) | `notebooks/A_value_based.ipynb` (**QMIX v1.0**) |
| :--- | :--- | :--- |
| **Môi trường song song** | `NUM_ENVS = 4` (cùng tiến trình Python, an toàn với CUDA/OpenMP), `rollout_len = 64` $\Rightarrow 20,736$ mẫu/vòng lặp | `NUM_ENVS = 2` (cùng tiến trình Python), bước thu thập xen kẽ cập nhật TD mỗi `train_every = 4` |
| **Ngân sách thời gian** | `EASY_MINUTES = 18.0`, `HARD_MINUTES = 37.0` (Tổng 55/60 phút) | `EASY_MINUTES = 18.0`, `HARD_MINUTES = 37.0` (Tổng 55/60 phút) |
| **Kiến trúc Actor / Q** | `SpatialResActor`: 10 kênh nội suy từ 7 kênh gốc $\to$ Conv `13x13` $\to$ trích đặc trưng tại 21 tọa độ hành động + mặt nạ `-1e8` cho đòn đánh ô trống & tường | `DuelingSpatialAgentQ`: Cùng backbone không gian + tách nhánh $V(o)$ và $A(o,a)$ + mặt nạ `-1e8` + bọc `QToLogits(25.0)` khi xuất `.pt` |
| **Thành phần Tập trung (CTDE)** | `FastCentralCritic`: Pool trạng thái `45x45 -> 15x15` + vector tỷ lệ quân/HP toàn trận, chạy CNN toàn cục **1 lần/env/bước**, kèm `RunningMeanStd` (ValueNorm) | `MaskedQMIXMixer`: Hypernetwork từ trạng thái toàn cục `15x15` + thống kê quân số, trọng số không âm `F.softplus`, nhân `alive_mask / alive_count` + mất mát lai $\mathcal{L}_{\text{QMIX}} + 0.5\,\mathcal{L}_{\text{ind}}$ |
| **Tăng cường dữ liệu** | Lật dọc đối xứng ngẫu nhiên 50% (`y -> 12 - y`, đổi action qua `VFLIP_ACTION`) trong minibatch PPO | Lật dọc đối xứng ngẫu nhiên 50% trên cả `obs`, `next_obs`, `state`, `next_state` và `action` khi lấy mẫu Replay Buffer |
| **Chiến lược Đối thủ** | Khởi động vs `Random` (15% thời gian đầu hoặc tới khi `win >= 0.85`), sau đó bật **PFSP Self-Play Pool** (tối đa 12 snapshots). **Không chạm `base_policy_hard.pt`** | Khởi động vs `Random` (20% thời gian đầu hoặc tới khi `win >= 0.80`), sau đó bật **PFSP Self-Play Pool** (tối đa 10 snapshots). **Không chạm `base_policy_hard.pt`** |
| **Định hình phần thưởng** | `dead=-1.0, atk=-0.02, hit=+0.2, step=0.0` + `15%` team reward + **Zone-HP PBRS** (`c_app=0.04, c_zone=0.08`) + Truncation Bootstrapping | Cùng cấu hình `reward_args` + **Zone-HP PBRS** (`c_app=0.04, c_zone=0.08`) + lưu Replay Buffer nén `float16`/`uint8` (`6000` bước, `batch_size=32`, Polyak $\tau=0.005$) |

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
