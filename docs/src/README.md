# Kiến trúc Backbone Dùng chung & Quản trị Ngân sách Huấn luyện

Tài liệu này đối chiếu hai notebook baseline đại diện cho hai nhánh thuật toán chính của dự án:

- **Policy-based MARL**: [`notebooks/Policy-based/mappo.ipynb`](../../notebooks/Policy-based/mappo.ipynb) (thuật toán mẫu: **MAPPO**).
- **Value-based MARL**: [`notebooks/Value-based/value-based-baseline.ipynb`](../../notebooks/Value-based/value-based-baseline.ipynb) (thuật toán mẫu: **VDN**).

Ngoại trừ phần cài đặt thư viện phụ thuộc (Section 1), hai notebook chia sẻ chung một **khung xương sống thực thi (System Backbone)**. Khung này cố định cách dữ liệu đi từ môi trường vào mạng nơ-ron, chuẩn hóa giao diện thực thi phi tập trung (*Decentralized Execution*), kiểm soát nghiêm ngặt ngân sách tài nguyên huấn luyện và đảm bảo quy trình đánh giá hoàn toàn công bằng giữa mọi thuật toán.

---

## Mục lục

1. [Tổng quan Đối chiếu Cấu trúc Hai Notebook](#1-tổng-quan-đối-chiếu-cấu-trúc-hai-notebook)
2. [Luồng Điều phối Hệ thống (Execution Pipeline)](#2-luồng-điều-phối-hệ-thống-execution-pipeline)
3. [Chi tiết các Hàm và Lớp Dùng chung (Backbone API)](#3-chi-tiết-các-hàm-và-lớp-dùng-chung-backbone-api)
4. [Cơ chế Quản trị Ngân sách Tài nguyên (Resource & Budget Management)](#4-cơ-chế-quản-trị-ngân-sách-tài-nguyên-resource--budget-management)
5. [Hợp đồng Giao diện cho Lõi Thuật toán (Pluggable Contracts)](#5-hợp-đồng-giao-diện-cho-lõi-thuật-toán-pluggable-contracts)

---

## 1. Tổng quan Đối chiếu Cấu trúc Hai Notebook

Cả hai notebook đều được tổ chức thành 10 phần (22 cell) với ranh giới rõ ràng giữa **phần hạ tầng bất biến** và **phần lõi thuật toán có thể thay thế**:

| Phần (Section) | `mappo.ipynb` (Policy-based) | `value-based-baseline.ipynb` (Value-based) | Mức độ dùng chung & Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- |
| **2. Imports & Utilities** | `DEVICE`, `OUT_DIR`, `seed_everything`, `Policy`, `RandomPolicy`, `TorchPolicy`, `load_policy`, `team_names`, `stack_obs` | Giống hệt 100% | **Backbone cố định**: Chuẩn hóa thiết bị, RNG seed, tensor quan sát cố định slot và wrapper suy luận. |
| **3. Official Evaluation** | `EVAL_SEED`, `run_episode`, `evaluate`, `fmt` | Giống hệt 100% | **Backbone bất biến (`DO NOT MODIFY`)**: Động cơ thi đấu và đo lường hiệu năng chuẩn hóa. |
| **4. Experiment Configuration** | `SMOKE_TEST`, `EASY_MINUTES`, `HARD_MINUTES`, `TRAINING_LIMIT_SECONDS`, `TRAIN_SEEDS`, `make_opponent_sampler`, `allowed_training_seconds` | Giống hệt 100% logic | **Backbone điều phối cấu hình & ngân sách**: Thiết lập kịch bản đối thủ và bộ cấp phát thời gian thực. |
| **5. Network Architecture** | `MAPPOActor`, `CentralCritic`, `MAPPO`, `downsample_state`, `save_policy` | `AgentQ`, `QToLogits`, `vdn_mix`, `save_policy` | **Lõi thuật toán + Hợp đồng chung**: Khác kiến trúc mạng nhưng dùng chung biến `ALG_NAME`, `ALG_FAMILY` và hàm xuất `save_policy(model, path)`. |
| **6. Learning Algorithm** | `MAPPO_CFG` (rollout buffer, GAE, PPO-Clip), `train_one_setting` | `VDN_CFG` (replay buffer, $\epsilon$-greedy, Double-DQN + VDN), `train_one_setting` | **Lõi thuật toán + Hợp đồng chung**: Khác cơ chế tối ưu nhưng dùng chung chữ ký `train_one_setting(...)`, PBRS shaping và cấu trúc log `history`. |
| **7. Train Easy and Hard** | Huấn luyện tuần tự `easy` $\to$ `hard`, đo `time.monotonic()`, lưu `.pt` & `_state.pt` | Giống hệt 100% | **Backbone điều phối huấn luyện**: Thực thi phân bổ ngân sách và lưu trữ trọng số. |
| **8. Policy Export & Validation** | Kiểm tra TorchScript trên CPU với input `(81, 13, 13, 7)` $\to$ `(81, 21)` | Giống hệt 100% | **Backbone kiểm định hợp đồng**: Chốt chặn đảm bảo mô hình xuất ra chạy độc lập không cần global state. |
| **9. Performance Evaluation** | `to_jsonable`, `EVAL_PLAN` (3 kịch bản $\times$ 2 đối thủ), xuất `results_A.json` | Giống hệt 100% | **Backbone tổng hợp kết quả**: Chuẩn hóa đầu ra định lượng phục vụ báo cáo và so sánh chéo. |
| **10. Training Diagnostics** | Vẽ 3 biểu đồ (`win`, `death_pct`, `loss`) theo `env_steps` cho `easy` và `hard` | Giống hệt 100% | **Backbone chẩn đoán học**: Trực quan hóa tiến trình hội tụ từ cấu trúc `history` chung. |

---

## 2. Luồng Điều phối Hệ thống (Execution Pipeline)

Sơ đồ dưới đây mô tả cách các hàm dùng chung liên kết với hai điểm cắm thuật toán (`train_one_setting` và `save_policy`) để tạo thành luồng chạy khép kín:

```mermaid
flowchart TD
    A["Khởi tạo môi trường thực thi: DEVICE, OUT_DIR, seed_everything(0)"] --> B["Cấu hình thực nghiệm & Nạp đối thủ cơ sở: load_policy(BASE_POLICY_PATH)"]
    B --> C["Cấp phát ngân sách Easy: budget = allowed_training_seconds(EASY_BUDGET)"]
    C --> D["train_one_setting('easy', seed=123, budget)"]
    D --> E["Cập nhật train_seconds_used & Xuất mô hình: save_policy(easy_model)"]
    E --> F["Cấp phát ngân sách Hard: budget = allowed_training_seconds(HARD_BUDGET)"]
    F --> G["train_one_setting('hard', seed=456, budget)"]
    G --> H["Cập nhật train_seconds_used, kiểm tra <= 3602s & save_policy(hard_model)"]
    H --> I["Kiểm định TorchScript độc lập trên CPU: (81, 13, 13, 7) -> (81, 21)"]
    I --> J["Nạp lại bằng load_policy() & Đánh giá chính thức qua evaluate() (ngoài ngân sách train)"]
    J --> K["Xuất báo cáo định lượng results_A.json & Biểu đồ chẩn đoán _training_curves.png"]
```

---

## 3. Chi tiết các Hàm và Lớp Dùng chung (Backbone API)

### 3.1. Khởi tạo Hệ thống & Tính tái lập (`Section 2`)

| Thành phần | Chữ ký / Định nghĩa | Chức năng & Cách sử dụng |
| :--- | :--- | :--- |
| `DEVICE` | `torch.device("cuda" if ... else "cpu")` | Tự động định tuyến toàn bộ phép tính mạng nơ-ron và bộ đệm huấn luyện sang GPU (nếu có) để xử lý song song 81 tác tử mỗi bước. |
| `OUT_DIR` | `"/kaggle/working"` hoặc `"./outputs"` | Thư mục đầu ra thống nhất chứa TorchScript policy (`.pt`), PyTorch `state_dict` (`_state.pt`), file `results_A.json` và hình ảnh đồ thị. |
| `seed_everything` | `seed_everything(seed: int) -> None` | Cố định đồng thời `random`, `numpy`, `torch` (CPU & toàn bộ GPU). Được gọi ở đầu notebook (`seed=0`) và gọi lại ngay đầu mỗi lần chạy `train_one_setting` (`easy: 123`, `hard: 456`) để quá trình khởi tạo trọng số và sinh bản đồ có tính tái lập. |

---

### 3.2. Tầng Trừu tượng hóa Chính sách & Suy luận (`Section 2`)

Hệ thống tách biệt hoàn toàn cách một thuật toán **học** khỏi cách thuật toán đó **ra quyết định trong trận đấu** thông qua giao diện `Policy`:

| Lớp / Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng cốt lõi |
| :--- | :--- | :--- | :--- |
| `Policy.act` | `obs: np.ndarray` shape `(B, 13, 13, 7)` | `actions: np.ndarray` shape `(B,)` | Hợp đồng cơ sở cho mọi tác tử khi thi đấu: chỉ nhận quan sát cục bộ, trả về mã hành động nguyên `0..20`. |
| `RandomPolicy` | `n_actions=21, seed=None` | Thực thể `Policy` | Sử dụng bộ sinh độc lập `np.random.default_rng(seed)` (không làm xáo trộn global RNG state) để chọn ngẫu nhiên đều hành động. Dùng làm đối thủ huấn luyện và đối thủ đánh giá chuẩn (`seed=928`). |
| `TorchPolicy` | `module, device=DEVICE, deterministic=False` | Thực thể `Policy` | Chuyển `module` về `.to(device).eval()` và suy luận dưới `@torch.no_grad()`. Xử lý an toàn mảng rỗng (`len(obs) == 0`), tự trích phần tử đầu nếu mô-đun trả về `tuple`/`list`, sau đó chọn hành động qua `argmax` (nếu `deterministic=True`) hoặc lấy mẫu `Categorical(logits=logits).sample()` (mặc định `deterministic=False`). |
| `load_policy` | `path: str, **kw` | `TorchPolicy` | Nạp mô hình TorchScript bằng `torch.jit.load(path, map_location=DEVICE)` và bọc ngay thành `TorchPolicy` sẵn sàng đưa vào `evaluate()` hoặc `make_opponent_sampler()`. |

> **Lưu ý thiết kế quan trọng giữa hai nhánh thuật toán**:  
> Trong đánh giá chính thức, `load_policy(...)` khởi tạo `TorchPolicy` với mặc định `deterministic=False`, tức là hành động được lấy mẫu từ `Categorical(logits=logits)`.  
> - Với **Policy-based (`MAPPO`)**, mạng `MAPPOActor` vốn xuất trực tiếp phân phối logits đã học nên tương thích tự nhiên.  
> - Với **Value-based (`VDN`)**, mạng `AgentQ` xuất ra các giá trị $Q(o, a)$ chưa chuẩn hóa xác suất; nếu đưa thẳng vào `Categorical` sẽ sinh hành động nhiễu sai lệch hoàn toàn với chính sách tham lam. Do đó, `value-based-baseline.ipynb` sử dụng lớp bọc `QToLogits(q_network, greedy_logit=25.0)` khi xuất mô hình để biến hành động `argmax Q` thành vector one-hot nhân `25.0` (xác suất chọn hành động tối ưu $\approx \frac{e^{25}}{e^{25} + 20} \approx 1.0$), giúp thỏa mãn trọn vẹn cơ chế lấy mẫu của `TorchPolicy`.

---

### 3.3. Tầng Chuyển đổi Dữ liệu Môi trường Song song (`Section 2`)

Trong PettingZoo `ParallelEnv`, danh sách `env.agents` và từ điển `obs` co giãn động ở mỗi bước khi có tác tử bị tiêu diệt. Hai hàm tiện ích dưới đây giải quyết bài toán đồng bộ kích thước tensor:

1. **`team_names(env, team: str) -> list[str]`**:
   - Trích xuất danh sách cố định tất cả tên tác tử thuộc một phe từ `env.possible_agents` (`red_0..red_80` hoặc `blue_0..blue_80`, cố định $N = 81$ slot).
2. **`stack_obs(obs_dict, names, live, shape=(13, 13, 7)) -> tuple[np.ndarray, np.ndarray]`**:
   - Chuyển từ điển `obs_dict` thành cặp mảng NumPy kích thước tĩnh theo đúng thứ tự `names`:
     - `x` có kích thước `(N, 13, 13, 7)` (`float32`): chứa quan sát của các tác tử còn trong tập `live`, điền `0.0` cho các tác tử đã bị hạ.
     - `m` có kích thước `(N,)` (`float32`): mặt nạ sinh tồn (*alive mask*), nhận `1.0` nếu tác tử còn sống và `0.0` nếu đã bị loại.
   - **Vai trò kiến trúc**:
     - Cho phép cấp phát trước bộ đệm kích thước cố định `(T, N, ...)` trong MAPPO và lưu trữ mẫu đồng nhất `(N, ...)` trong Replay Buffer của VDN.
     - Mặt nạ `m` được dùng xuyên suốt để: (i) chỉ gửi lệnh điều khiển của tác tử còn sống vào `env.step(actions)` (`if on`), (ii) triệt tiêu phần thưởng và sai số TD/GAE tại các slot đã chết (`r * m`, `buf_m`), và (iii) chuẩn hóa phép cộng giá trị đội trong `vdn_mix(agent_q, alive_mask)`.

---

### 3.4. Bộ Lấy mẫu Đối thủ Huấn luyện (`Section 4`)

Hàm `make_opponent_sampler(seed) -> Callable[[], Policy]` chuẩn hóa cách sinh đối thủ phe xanh (`blue`) trong lúc huấn luyện:

- **Cô lập nguồn ngẫu nhiên**: Tạo hai bộ sinh riêng biệt từ `seed` đầu vào là `rng = np.random.default_rng(seed + 900)` (dùng để tung đồng xu chọn loại đối thủ) và `RandomPolicy(seed=seed + 901)` (dùng để sinh hành động của đối thủ ngẫu nhiên). Cách tách hạt giống này giữ cho chuỗi hành động của đối thủ độc lập với số lần cập nhật gradient của từng thuật toán.
- **Hai chế độ vận hành qua `TRAIN_OPPONENT_MODE`**:
  - `'random'`: Luôn trả về `random_policy` cho mọi trận huấn luyện.
  - `'mixed'`: Kiểm tra sự tồn tại của `base_policy` (`base_policy_hard.pt`, báo lỗi `RuntimeError` nếu thiếu); ở đầu mỗi trận mới (`env.reset()`), hàm trả về `base_policy` với xác suất $50\%$ và `random_policy` với xác suất $50\%$.

---

### 3.5. Động cơ Đánh giá Chuẩn hóa & Xuất Báo cáo (`Section 3` & `Section 9`)

Toàn bộ khối đánh giá được giữ nguyên tuyệt đối giữa hai notebook để mọi chỉ số đầu ra có cùng thước đo:

| Hàm / Biến | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng & Quy tắc sử dụng |
| :--- | :--- | :--- | :--- |
| `EVAL_SEED` | Hằng số `2026_12_16` | `int` | Cố định kịch bản kiểm tra; tập thứ $k$ luôn nhận `seed = EVAL_SEED + k`, đảm bảo bố cục vùng hồi máu sinh ngẫu nhiên ở chế độ `hard` trùng khớp 100% giữa mọi thuật toán. |
| `run_episode` | `env, red_policy, blue_policy, seed, record=False` | `(stats: dict, frames: list \| None)` | Điều khiển trọn vẹn một ván đấu tối đa `max_cycles` bước. Chỉ cung cấp quan sát cục bộ `xr`, `xb` cho hai `Policy`; tùy chọn ghi lại danh sách ảnh RGB qua `bz.render_state(env.state(), cell=6)`. |
| `evaluate` | `red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500` | `metrics: dict` | Tạo môi trường `bz.parallel_env` nguyên bản (không gắn phần thưởng định hình), chạy `n_episodes` ván và tính 7 chỉ số: `win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio`, `mean_len`. |
| `fmt` | `r: dict` | `str` | Định dạng dòng log tóm tắt kết quả một cấu hình đánh giá. |
| `to_jsonable` | `v: Any` | Kiểu dữ liệu chuẩn JSON | Đệ quy ép kiểu các số vô hướng NumPy (`np.generic` như `float32`, `int64`) sang kiểu gốc Python trước khi ghi `results_A.json`. |

Trong **Section 9**, kế hoạch `EVAL_PLAN` kiểm tra 3 kịch bản bắt buộc đối đầu với cả `RandomPolicy(seed=928)` và `base_policy` (nếu thiếu file `base_policy_hard.pt`, dòng kết quả được đánh dấu tường minh `status='pending_base_policy'` thay vì dừng lỗi):

1. **`easy_to_easy`** (`setting='easy'`, `20` episodes): Đánh giá khả năng khai thác bố cục vùng hồi máu cố định.
2. **`hard_to_hard`** (`setting='hard'`, `50` episodes): Đánh giá khả năng thích ứng khi vị trí vùng hồi máu thay đổi ngẫu nhiên mỗi trận (cần 50 trận để giảm phương sai thống kê).
3. **`easy_to_hard`** (`setting='hard'`, dùng `policy_easy`, `50` episodes): Đo lường khả năng tổng quát hóa chéo (*zero-shot transfer*) và phát hiện hiện tượng học vẹt tọa độ bản đồ tĩnh.

---

## 4. Cơ chế Quản trị Ngân sách Tài nguyên (Resource & Budget Management)

Điểm đặc trưng cốt lõi của kiến trúc hệ thống này là **quản lý ngân sách huấn luyện theo thời gian thực (Wall-Clock Time Budget)** thay vì cố định số bước tương tác môi trường (*fixed environment steps*).

### 4.1. Định nghĩa và Cấp phát Ngân sách Thời gian (`Section 4` & `Section 7`)

Các tham số và hàm quản lý ngân sách được thiết lập thống nhất:

- **Trần ngân sách tổng (`TRAINING_LIMIT_SECONDS = 60 * 60`)**: Toàn bộ quá trình huấn luyện cả hai chế độ `easy` và `hard` trong một notebook không được vượt quá **3600 giây (60 phút)**.
- **Phân bổ mặc định có vùng đệm (`EASY_MINUTES = 25.0`, `HARD_MINUTES = 30.0`)**: Ràng buộc `assert EASY_MINUTES + HARD_MINUTES <= 55.0` giữ lại tối thiểu **5 phút dự phòng** dưới trần 60 phút để tránh vi phạm giới hạn do chi phí khởi tạo CUDA, biên dịch JIT hoặc lưu trữ file.
- **Chế độ kiểm thử đường ống (`SMOKE_TEST`)**: Khi đặt `SMOKE_TEST = True`, `EASY_BUDGET` và `HARD_BUDGET` tự động rút xuống `0.25` phút (15 giây/chế độ), cho phép kiểm tra trọn vẹn luồng code và định dạng file xuất trong chưa đầy 1 phút.
- **Bộ cấp phát động `allowed_training_seconds(requested_minutes)`**:
  ```python
  left = TRAINING_LIMIT_SECONDS - train_seconds_used
  if left <= 0: raise RuntimeError('60-minute combined training budget exhausted')
  return min(requested_minutes * 60, left)
  ```
  Biến toàn cục `train_seconds_used` cộng dồn thời gian thực tế chạy `easy` trước khi cấp phát cho `hard`. Nếu pha `easy` kết thúc hơi trễ, pha `hard` sẽ tự động bị co hẹp tương ứng trong giới hạn `left` để không làm nổ tổng ngân sách.

### 4.2. Cơ chế Thực thi Kỷ luật Thời gian 3 Tầng

Hệ thống cưỡng chế giới hạn thời gian thông qua 3 lớp bảo vệ độc lập, toàn bộ đều sử dụng đồng hồ đơn điệu `time.monotonic()` (không bị trôi hoặc nhảy lùi khi hệ điều hành đồng bộ giờ):

1. **Tầng gác cổng bên trong vòng lặp thuật toán (`Section 6`)**:
   - Ngay khi vào `train_one_setting`, thuật toán chốt mốc `deadline = start + budget_seconds`.
   - Do độ hạt (*granularity*) của một bước lặp giữa hai họ thuật toán khác nhau, khoảng đệm dừng sớm trước `deadline` được tinh chỉnh phù hợp:
     - **MAPPO (`while time.monotonic() + 2.0 < deadline`)**: Mỗi vòng lặp phải hoàn tất trọn gói thu thập $T = 128$ bước môi trường cộng với $K = 4$ epochs cập nhật minibatch trên GPU, nên chừa biên an toàn **2.0 giây**.
     - **VDN (`while time.monotonic() + 1.0 < deadline`)**: Vòng lặp tiến từng bước môi trường đơn lẻ và kiểm tra lại điều kiện `time.monotonic() + 1.0 < deadline` ngay trước mỗi lần lấy mẫu Replay Buffer cập nhật trọng số, nên chỉ cần biên **1.0 giây**.
2. **Tầng đo kiểm độc lập bên ngoài (`Section 7`)**:
   - Bộ điều phối ngoài đo trực tiếp khoảng thời gian gọi hàm `train_one_setting`, cộng vào `train_seconds_used` và kiểm tra hậu điều kiện nghiêm ngặt:
     ```python
     assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2, 'Training exceeded total budget'
     ```
     (dung sai `+2` giây dành cho tác vụ đóng môi trường `env.close()` và thu hồi tài nguyên cuối hàm).
3. **Tầng miễn trừ thời gian đánh giá (`Section 3` & `Section 9`)**:
   - Các lần chạy `evaluate()` ở đầu và cuối notebook **tách rời hoàn toàn khỏi `train_seconds_used`**. Nhờ đó, việc đánh giá 240 ván đấu (hoặc kết xuất hình ảnh/biểu đồ) không làm giảm thời gian học của mô hình.

### 4.3. Hệ quả đối với Ngân sách Bộ nhớ (RAM/VRAM) và Thông lượng Tính toán

Việc cố định ngân sách theo **giây thực thi** tạo ra bài toán tối ưu tài nguyên phần cứng trực tiếp cho từng nhánh thuật toán:

| Khía cạnh tài nguyên | Nhánh Policy-based (`MAPPO`) | Nhánh Value-based (`VDN`) |
| :--- | :--- | :--- |
| **Chiến lược bộ nhớ đệm** | Cấp phát tĩnh một lần trên **VRAM (`DEVICE`)**: `buf_o` kích thước `(128, 81, 13, 13, 7)` (`float32`, $\approx 49\text{ MB}$) và `buf_s` `(128, 9, 9, 7)`, ghi đè xoay vòng mỗi iteration, không phát sinh cấp phát bộ nhớ động trên RAM. | Lưu trữ trên **RAM hệ thống** qua `deque(maxlen=512)`: mỗi bước của 81 tác tử khá nặng nên phải ép kiểu quan sát `x`, `xn` sang **`np.float16`** và hành động sang **`np.uint8`** để giới hạn dung lượng Replay Buffer, chỉ ép ngược lên `float32` trên GPU cho minibatch nhỏ (`batch_size=8`). |
| **Đặc trưng thông lượng vs. cập nhật** | Gom lô lớn $128 \times 81 = 10{,}368$ bước tác tử rồi cập nhật tập trung bằng minibatch lớn (`2048`) qua 4 epochs, tận dụng tối đa khả năng tính toán ma trận song song của GPU cho cả Actor lẫn Centralized Critic. | Chạy từng bước với mạng `AgentQ` gọn nhẹ và cập nhật TD mỗi `train_every=4` bước (`batch_size=8`), đạt thông lượng bước môi trường rất cao (~200k–240k bước trong 25–30 phút trên GPU T4). |

---

## 5. Hợp đồng Giao diện cho Lõi Thuật toán (Pluggable Contracts)

Khi phát triển thuật toán mới trong dự án (ví dụ nâng cấp MAPPO lên HAPPO/COMA, hoặc nâng cấp VDN lên QMIX/QPLEX), chỉ cần thay đổi **Section 5** và **Section 6** nhưng bắt buộc phải giữ nguyên **4 hợp đồng giao diện** sau để không làm gãy backbone:

### 5.1. Hợp đồng Định danh (`Section 5`)

```python
ALG_NAME = '...'    # Chuỗi định danh ngắn (vd: 'mappo', 'vdn', 'qmix') dùng đặt tên file xuất
ALG_FAMILY = '...'  # Nhóm thuật toán ('policy-based' hoặc 'value-based') ghi vào results_A.json
```

### 5.2. Hợp đồng Hàm Xuất Chính sách (`Section 5` & `Section 8`)

```python
def save_policy(model, path: str) -> str: ...
```

- Phải xuất ra file **TorchScript** lưu tại `path` sao cho khi nạp lại bằng `torch.jit.load(path, map_location='cpu').eval()`:
  - **Chỉ nhận đầu vào duy nhất** là tensor quan sát cục bộ `obs` kiểu `float32` kích thước `(N, 13, 13, 7)` (tuyệt đối không phụ thuộc vào `env.state()`, Critic hay Mixer ở thời điểm suy luận).
  - **Trả về đầu ra** là tensor `logits` kiểu `float32` kích thước `(N, 21)` thỏa mãn `torch.isfinite(logits).all()`, tương thích với bộ lấy mẫu `Categorical(logits=logits)` của `TorchPolicy`.
  - Khôi phục lại thiết bị gốc `model.to(DEVICE)` sau khi trace trên CPU để không gây lỗi thiết bị ở các bước sau.

### 5.3. Hợp đồng Hàm Huấn luyện Đơn Chế độ (`Section 6`)

```python
def train_one_setting(setting: str, seed: int, budget_seconds: float, cfg: dict = ...) -> tuple[nn.Module, list[dict], list[dict]]: ...
```

- **Tuân thủ thời gian**: Không vượt quá `budget_seconds` (sử dụng `time.monotonic()`).
- **Quy ước định hình phần thưởng dùng chung (tùy chọn sửa trong `cfg`)**: Cả hai baseline đều khởi tạo môi trường với `reward_args=dict(step_reward=0., dead_penalty=-1., attack_penalty=-0.02)` và áp dụng **Potential-Based Reward Shaping (PBRS)** theo tổng kênh kẻ địch nhìn thấy (`x[..., 3].sum((1, 2))`, hệ số `approach_coef = 0.05`) để dẫn hướng giao tranh mà vẫn bảo toàn chính sách tối ưu khi đánh giá trên môi trường gốc.
- **Đầu ra bắt buộc `(model, history, episodes)`**:
  - `model`: Đối tượng `nn.Module` (hỗ trợ `.state_dict()` và tương thích với `save_policy(model, path)`).
  - `episodes`: Danh sách các dictionary từ `env.get_stats()` (bổ sung khóa `'return'`).

### 5.4. Hợp đồng Lịch sử Chẩn đoán `history` (`Section 6` & `Section 10`)

Để cell trực quan hóa ở **Section 10** tự động vẽ được đồ thị so sánh cho cả hai chế độ `easy` và `hard`, mỗi phần tử dictionary trong danh sách `history` trả về từ `train_one_setting` cần cung cấp tối thiểu các khóa chuẩn:

| Khóa trong `history[i]` | Kiểu dữ liệu | Ý nghĩa hiển thị trên biểu đồ chẩn đoán |
| :--- | :--- | :--- |
| `'env_steps'` | `int` | Trục hoành (*Environment steps*) của cả 3 khung biểu đồ. |
| `'win'` | `float` | Tỷ lệ thắng của đội đỏ tính trượt trên 10 trận hoàn thành gần nhất (`episodes[-10:]`). |
| `'death_pct'` | `float` | Tỷ lệ phần trăm quân đỏ bị tiêu diệt trung bình trong 10 trận gần nhất. |
| `'loss'` | `float` | Giá trị hàm mất mát tối ưu hóa hiện hành (tổng loss PPO ở MAPPO hoặc Smooth L1 TD loss ở VDN). |
| `'minutes'`, `'episodes'` | `float`, `int` | Thời gian đã trôi qua (phút) và tổng số tập chơi đã hoàn thành (phục vụ theo dõi/log bổ sung). |
