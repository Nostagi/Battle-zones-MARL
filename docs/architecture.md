# Kiến trúc Hệ thống & Backbone Thực thi (`architecture.md`)

Tài liệu này định nghĩa cấu trúc thư mục dự án, kiến trúc khung xương sống **CTDE (Centralized Training with Decentralized Execution)**, cơ chế quản trị ngân sách thời gian thực và 4 hợp đồng giao diện bất biến dùng chung giữa hai nhánh thuật toán:

- **Policy-based MARL**: [`notebooks/Policy-based/mappo.ipynb`](../notebooks/Policy-based/mappo.ipynb) (baseline v0.0) và [`notebooks/Policy-based/mappo_noone.v1.ipynb`](../notebooks/Policy-based/mappo_noone.v1.ipynb) (MAPPO v1.0).
- **Value-based MARL**: [`notebooks/Value-based/value-based-baseline.ipynb`](../notebooks/Value-based/value-based-baseline.ipynb) (VDN baseline v0.0) và [`notebooks/Value-based/qmix.v1.ipynb`](../notebooks/Value-based/qmix.v1.ipynb) (QMIX v1.0).

---

## Mục lục

1. [Bản đồ Cấu trúc Repository](#1-bản-đồ-cấu-trúc-repository)
2. [Kiến trúc Khung Xương sống CTDE (Train / Export / Eval)](#2-kiến-trúc-khung-xương-sống-ctde-train--export--eval)
3. [Đối chiếu Cấu trúc 10 Phần & Luồng Thực thi Chung](#3-đối-chiếu-cấu-trúc-10-phần--luồng-thực-thi-chung)
4. [Chi tiết các Hàm và Lớp Dùng chung (Backbone API)](#4-chi-tiết-các-hàm-và-lớp-dùng-chung-backbone-api)
5. [Cơ chế Quản trị Ngân sách Tài nguyên (Resource & Budget Management)](#5-cơ-chế-quản-trị-ngân-sách-tài-nguyên-resource--budget-management)
6. [Bốn Hợp đồng Giao diện Bất biến (Pluggable Contracts)](#6-bốn-hợp-đồng-giao-diện-bất-biến-pluggable-contracts)

---

## 1. Bản đồ Cấu trúc Repository

```text
Game-MARL/
├── AGENTS.md                                      # Quy tắc vận hành bắt buộc cho AI Agent
├── README.md                                      # Giới thiệu dự án & hướng dẫn cài đặt
├── requirements.txt                               # Danh sách thư viện Python phụ thuộc
├── battle_zones/                                  # Gói môi trường gốc (CẤM SỬA ĐỔI)
│   └── battle_zones/
│       ├── csrc/                                  # MAgent2 C++ engine đã patch recover_map
│       ├── engine.py                              # Tự biên dịch g++ -> libmagent_zones.so
│       ├── env.py                                 # BattleZonesParallelEnv (PettingZoo API)
│       ├── zones.py                               # Sinh vùng hồi máu easy (tĩnh) / hard (ngẫu nhiên)
│       └── render.py                              # Xuất khung hình RGB & GIF
├── docs/                                          # Tài liệu kiến trúc, môi trường & thuật toán
│   ├── README.md                                  # Mục lục và hướng dẫn đọc tài liệu
│   ├── architecture.md                            # Kiến trúc hệ thống & backbone dùng chung (file này)
│   ├── environment/
│   │   ├── description.pdf                        # Đề bài & đặc tả gốc của môi trường
│   │   └── guide.md                               # Hướng dẫn API, luồng vật lý C++ & ánh xạ hành động
│   └── agents/
│       ├── theory-and-adr.md                      # Lý thuyết MARL, Current Active Spec & Nhật ký ADR
│       └── ippo.md                                # Phân tích chi tiết thuật toán IPPO từ starter_kit
├── notebooks/                                     # Các notebook huấn luyện & thử nghiệm
│   ├── README.md                                  # Quy ước notebook & hướng dẫn chạy
│   ├── starter_kit.ipynb                          # Notebook hướng dẫn làm quen gốc
│   ├── Policy-based/
│   │   ├── mappo.ipynb                            # Baseline tham khảo Policy-based (v0.0)
│   │   └── mappo_noone.v1.ipynb                   # MAPPO cải tiến (v1.0)
│   └── Value-based/
│       ├── value-based-baseline.ipynb             # Baseline tham khảo Value-based (VDN v0.0)
│       └── qmix.v1.ipynb                          # Masked Monotonic QMIX cải tiến (v1.0)
└── report/                                        # Tài nguyên phục vụ đánh giá, CI & báo cáo
    ├── README.md                                  # Bảng xếp hạng thuật toán tự động sinh bởi CI
    ├── ai-guides.md                               # Hướng dẫn quy ước report & GitHub Actions CI
    ├── baseline/                                  # Tài nguyên công bố đề bài (CHỈ ĐỌC / ĐÁNH GIÁ)
    │   ├── README.md                              # Yêu cầu nộp bài Subtask A & học thuật
    │   ├── base_policy_hard.pt                    # Staff Base Policy (CẤM dùng trong train)
    │   └── figures/                               # Hình minh họa bản đồ easy, hard, 7 kênh obs
    ├── checkpoint/                                # Lưu kết quả (.json, .png, run_log.md) theo từng phiên bản
    │   ├── mappo/
    │   │   └── v1_noone/                          # Kết quả, đồ thị & run_log MAPPO v1_noone
    │   └── qmix/
    │       └── v1/                                # Kết quả, đồ thị & run_log QMIX v1
    └── scripts/
        ├── generate_report_readme.py              # Script CI kiểm định checkpoint & sinh report/README.md
        └── verify_and_merge.py                    # Kiểm thử TDD & gộp results_A.json
```

---

## 2. Kiến trúc Khung Xương sống CTDE (Train / Export / Eval)

Cả hai nhánh thuật toán đều tuân theo kiến trúc phân tách **CTDE (Centralized Training with Decentralized Execution)**:

```mermaid
flowchart TD
    subgraph TRAIN["Pha Huấn luyện (<= 60 phút tổng Easy + Hard, kiểm soát bằng time.monotonic())"]
        VEC["Đa môi trường trong cùng tiến trình<br/>(In-process Multi-Env, tránh lỗi fork+CUDA)"]
        PFSP["PFSP Self-Play Opponent Pool<br/>(Random + Snapshots lịch sử, CẤM dùng base_policy)"]
        SHAPING["Zone-HP PBRS + Team/Individual Reward<br/>(Bất biến chính sách tối ưu)"]
        CT["Centralized Learner (GPU)<br/>MAPPO: CentralCritic + ValueNorm<br/>QMIX: Monotonic Hypernet Mixer + Aux Ind-TD"]
        VEC <--> PFSP
        VEC --> SHAPING --> CT --> VEC
    end

    subgraph EXPORT["Hợp đồng Xuất Mô hình (TorchScript)"]
        ACT_ONLY["Chỉ trích xuất mạng Actor / QToLogits<br/>obs: float32 (N,13,13,7) -> logits: float32 (N,21)<br/>(Kèm Action Mask hữu hạn -1e8 bên trong forward)"]
    end

    subgraph EVAL["Pha Đánh giá & Phân tích (Ngoài ngân sách 60 phút)"]
        EV_A["Subtask A: 240 ván chuẩn (EVAL_SEED = 2026_12_16)<br/>Easy->Easy (20x2), Hard->Hard (50x2), Easy->Hard (50x2)"]
        DIAG["Chẩn đoán Hành vi Chiến thuật<br/>(Tỷ lệ dùng vùng Green/Red khi yếu máu, K/D, Curves)"]
        EV_B["Subtask B Ready Cell<br/>(Chỉ đổi list đường dẫn SUBTASK_B_BASELINES -> xuất results_B.json)"]
    end

    CT --> ACT_ONLY
    ACT_ONLY --> EV_A --> DIAG --> EV_B
```

---

## 3. Đối chiếu Cấu trúc 10 Phần & Luồng Thực thi Chung

Ngoại trừ phần cài đặt thư viện phụ thuộc (Section 1), các notebook chia sẻ chung một **khung xương sống thực thi (System Backbone)** gồm 10 phần với ranh giới rõ ràng giữa **hạ tầng bất biến** và **lõi thuật toán có thể thay thế**:

| Phần (Section) | Nhánh Policy-based (`MAPPO`) | Nhánh Value-based (`VDN` / `QMIX`) | Mức độ dùng chung & Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- |
| **2. Imports & Utilities** | `DEVICE`, `OUT_DIR`, `seed_everything`, `Policy`, `RandomPolicy`, `TorchPolicy`, `load_policy`, `team_names`, `stack_obs` | Giống hệt 100% | **Backbone cố định**: Chuẩn hóa thiết bị, RNG seed, tensor quan sát cố định slot và wrapper suy luận. |
| **3. Official Evaluation** | `EVAL_SEED`, `run_episode`, `evaluate`, `fmt` | Giống hệt 100% | **Backbone bất biến (`DO NOT MODIFY`)**: Động cơ thi đấu và đo lường hiệu năng chuẩn hóa. |
| **4. Experiment Configuration** | `SMOKE_TEST`, `EASY_MINUTES`, `HARD_MINUTES`, `TRAINING_LIMIT_SECONDS`, `TRAIN_SEEDS`, `make_opponent_sampler`, `allowed_training_seconds` | Giống hệt 100% logic | **Backbone điều phối cấu hình & ngân sách**: Thiết lập kịch bản đối thủ và bộ cấp phát thời gian thực. |
| **5. Network Architecture** | `MAPPOActor` / `SpatialResActor`, `CentralCritic`, `save_policy` | `AgentQ` / `DuelingSpatialAgentQ`, `QToLogits`, Mixer, `save_policy` | **Lõi thuật toán + Hợp đồng chung**: Khác kiến trúc mạng nhưng dùng chung `ALG_NAME`, `ALG_FAMILY` và hàm xuất `save_policy(model, path)`. |
| **6. Learning Algorithm** | Rollout buffer, GAE, PPO-Clip, `train_one_setting` | Replay buffer, $\epsilon$-greedy, Double-DQN + Mixer, `train_one_setting` | **Lõi thuật toán + Hợp đồng chung**: Khác cơ chế tối ưu nhưng dùng chung chữ ký `train_one_setting(...)`, PBRS shaping và cấu trúc log `history`. |
| **7. Train Easy and Hard** | Huấn luyện tuần tự `easy` $\to$ `hard`, đo `time.monotonic()`, lưu `.pt` & `_state.pt` | Giống hệt 100% | **Backbone điều phối huấn luyện**: Thực thi phân bổ ngân sách và lưu trữ trọng số. |
| **8. Policy Export & Validation** | Kiểm tra TorchScript trên CPU với input `(81, 13, 13, 7)` $\to$ `(81, 21)` | Giống hệt 100% | **Backbone kiểm định hợp đồng**: Chốt chặn đảm bảo mô hình xuất ra chạy độc lập không cần global state. |
| **9. Performance Evaluation** | `to_jsonable`, `EVAL_PLAN` (3 kịch bản $\times$ 2 đối thủ), xuất `results_A.json` | Giống hệt 100% | **Backbone tổng hợp kết quả**: Chuẩn hóa đầu ra định lượng phục vụ báo cáo và so sánh chéo. |
| **10. Training Diagnostics** | Vẽ đồ thị (`win`, `death_pct`, `loss`) theo `env_steps` cho `easy` và `hard` | Giống hệt 100% | **Backbone chẩn đoán học**: Trực quan hóa tiến trình hội tụ từ cấu trúc `history` chung. |

### Sơ đồ Luồng Điều phối Hệ thống (Execution Pipeline)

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

## 4. Chi tiết các Hàm và Lớp Dùng chung (Backbone API)

### 4.1. Khởi tạo Hệ thống & Tính tái lập (`Section 2`)

| Thành phần | Chữ ký / Định nghĩa | Chức năng & Cách sử dụng |
| :--- | :--- | :--- |
| `DEVICE` | `torch.device("cuda" if ... else "cpu")` | Tự động định tuyến toàn bộ phép tính mạng nơ-ron và bộ đệm huấn luyện sang GPU (nếu có) để xử lý song song 81 tác tử mỗi bước. |
| `OUT_DIR` | `"/kaggle/working"` hoặc `"./outputs"` | Thư mục đầu ra tạm thời chứa TorchScript policy (`.pt`), PyTorch `state_dict` (`_state.pt`), file JSON và hình ảnh đồ thị khi chạy notebook. |
| `seed_everything` | `seed_everything(seed: int) -> None` | Cố định đồng thời `random`, `numpy`, `torch` (CPU & toàn bộ GPU). Được gọi ở đầu notebook (`seed=0`) và gọi lại ngay đầu mỗi lần chạy `train_one_setting` (`easy: 123`, `hard: 456`) để quá trình khởi tạo trọng số và sinh bản đồ có tính tái lập. |

### 4.2. Tầng Trừu tượng hóa Chính sách & Suy luận (`Section 2`)

Hệ thống tách biệt hoàn toàn cách một thuật toán **học** khỏi cách thuật toán đó **ra quyết định trong trận đấu** thông qua giao diện `Policy`:

| Lớp / Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng cốt lõi |
| :--- | :--- | :--- | :--- |
| `Policy.act` | `obs: np.ndarray` shape `(B, 13, 13, 7)` | `actions: np.ndarray` shape `(B,)` | Hợp đồng cơ sở cho mọi tác tử khi thi đấu: chỉ nhận quan sát cục bộ, trả về mã hành động nguyên `0..20`. |
| `RandomPolicy` | `n_actions=21, seed=None` | Thực thể `Policy` | Sử dụng bộ sinh độc lập `np.random.default_rng(seed)` (không làm xáo trộn global RNG state) để chọn ngẫu nhiên đều hành động. Dùng làm đối thủ huấn luyện và đối thủ đánh giá chuẩn (`seed=928`). |
| `TorchPolicy` | `module, device=DEVICE, deterministic=False` | Thực thể `Policy` | Chuyển `module` về `.to(device).eval()` và suy luận dưới `@torch.no_grad()`. Xử lý an toàn mảng rỗng (`len(obs) == 0`), tự trích phần tử đầu nếu mô-đun trả về `tuple`/`list`, sau đó chọn hành động qua `argmax` (nếu `deterministic=True`) hoặc lấy mẫu `Categorical(logits=logits).sample()` (mặc định `deterministic=False`). |
| `load_policy` | `path: str, **kw` | `TorchPolicy` | Nạp mô hình TorchScript bằng `torch.jit.load(path, map_location=DEVICE)` và bọc ngay thành `TorchPolicy` sẵn sàng đưa vào `evaluate()` hoặc đánh giá chéo. |

> **Lưu ý thiết kế giữa hai nhánh thuật toán**:  
> Trong đánh giá chính thức, `load_policy(...)` khởi tạo `TorchPolicy` với mặc định `deterministic=False`, tức là hành động được lấy mẫu từ `Categorical(logits=logits)`.  
> - Với **Policy-based (`MAPPO`)**, mạng Actor vốn xuất trực tiếp phân phối logits đã học nên tương thích tự nhiên.  
> - Với **Value-based (`VDN` / `QMIX`)**, mạng `AgentQ` xuất ra giá trị $Q(o, a)$ chưa chuẩn hóa xác suất; do đó phải dùng lớp bọc `QToLogits(q_network, greedy_logit=25.0)` khi xuất mô hình để biến hành động `argmax Q` thành vector one-hot nhân `25.0` (xác suất chọn hành động tối ưu $\approx \frac{e^{25}}{e^{25} + 20} \approx 1.0$).

### 4.3. Tầng Chuyển đổi Dữ liệu Môi trường Song song (`Section 2`)

Trong PettingZoo `ParallelEnv`, danh sách `env.agents` và từ điển `obs` co giãn động ở mỗi bước khi có tác tử bị tiêu diệt. Hai hàm tiện ích giải quyết bài toán đồng bộ kích thước tensor:

1. **`team_names(env, team: str) -> list[str]`**: Trích xuất danh sách cố định tất cả tên tác tử thuộc một phe từ `env.possible_agents` (`red_0..red_80` hoặc `blue_0..blue_80`, cố định $N = 81$ slot).
2. **`stack_obs(obs_dict, names, live, shape=(13, 13, 7)) -> tuple[np.ndarray, np.ndarray]`**:
   - `x` có kích thước `(N, 13, 13, 7)` (`float32`): chứa quan sát của các tác tử còn trong tập `live`, điền `0.0` cho các tác tử đã bị hạ.
   - `m` có kích thước `(N,)` (`float32`): mặt nạ sinh tồn (*alive mask*), nhận `1.0` nếu tác tử còn sống và `0.0` nếu đã bị loại.
   - Mặt nạ `m` được dùng xuyên suốt để: (i) chỉ gửi lệnh điều khiển của tác tử còn sống vào `env.step(actions)`, (ii) triệt tiêu phần thưởng và sai số TD/GAE tại các slot đã chết, và (iii) chuẩn hóa phép trộn giá trị đội trong VDN/QMIX.

### 4.4. Bộ Lấy mẫu Đối thủ Huấn luyện (`Section 4`)

- Trong cấu hình baseline v0.0 (`mappo.ipynb`, `value-based-baseline.ipynb`), hàm `make_opponent_sampler(seed)` cô lập `rng = np.random.default_rng(seed + 900)` và `RandomPolicy(seed=seed + 901)` để sinh đối thủ phe xanh.
- Trong cấu hình nâng cấp **v1.0** (`mappo_noone.v1.ipynb`, `qmix.v1.ipynb`), việc huấn luyện **TUYỆT ĐỐI KHÔNG sử dụng `base_policy_hard.pt`** mà dùng **PFSP Self-Play Opponent Pool** kết hợp `RandomPolicy` (chi tiết trong [`docs/agents/theory-and-adr.md`](./agents/theory-and-adr.md)).

### 4.5. Động cơ Đánh giá Chuẩn hóa & Xuất Báo cáo (`Section 3` & `Section 9`)

Toàn bộ khối đánh giá được giữ nguyên tuyệt đối giữa các notebook để mọi chỉ số đầu ra có cùng thước đo:

| Hàm / Biến | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng & Quy tắc sử dụng |
| :--- | :--- | :--- | :--- |
| `EVAL_SEED` | Hằng số `2026_12_16` | `int` | Cố định kịch bản kiểm tra; tập thứ $k$ luôn nhận `seed = EVAL_SEED + k`, đảm bảo bố cục vùng hồi máu sinh ngẫu nhiên ở chế độ `hard` trùng khớp 100% giữa mọi thuật toán. |
| `run_episode` | `env, red_policy, blue_policy, seed, record=False` | `(stats: dict, frames: list \| None)` | Điều khiển trọn vẹn một ván đấu tối đa `max_cycles` bước. Chỉ cung cấp quan sát cục bộ `xr`, `xb` cho hai `Policy`; tùy chọn ghi lại danh sách ảnh RGB qua `bz.render_state(env.state(), cell=6)`. |
| `evaluate` | `red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500` | `metrics: dict` | Tạo môi trường `bz.parallel_env` nguyên bản (không gắn phần thưởng định hình), chạy `n_episodes` ván và tính 7 chỉ số: `win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio`, `mean_len`. |
| `fmt` | `r: dict` | `str` | Định dạng dòng log tóm tắt kết quả một cấu hình đánh giá. |
| `to_jsonable` | `v: Any` | Kiểu dữ liệu chuẩn JSON | Đệ quy ép kiểu các số vô hướng NumPy (`np.generic` như `float32`, `int64`) sang kiểu gốc Python trước khi ghi JSON kết quả. |

Trong **Section 9**, kế hoạch `EVAL_PLAN` kiểm tra 3 kịch bản bắt buộc đối đầu với cả `RandomPolicy(seed=928)` và `base_policy` (`240` episodes/thuật toán):

1. **`easy_to_easy`** (`setting='easy'`, `20` episodes): Đánh giá khả năng khai thác bố cục vùng hồi máu cố định.
2. **`hard_to_hard`** (`setting='hard'`, `50` episodes): Đánh giá khả năng thích ứng khi vị trí vùng hồi máu thay đổi ngẫu nhiên mỗi trận.
3. **`easy_to_hard`** (`setting='hard'`, dùng `policy_easy`, `50` episodes): Đo lường khả năng tổng quát hóa chéo (*zero-shot transfer*) và phát hiện hiện tượng học vẹt tọa độ bản đồ tĩnh.

---

## 5. Cơ chế Quản trị Ngân sách Tài nguyên (Resource & Budget Management)

Điểm đặc trưng cốt lõi của hệ thống là **quản lý ngân sách huấn luyện theo thời gian thực (Wall-Clock Time Budget)** thay vì cố định số bước tương tác môi trường.

### 5.1. Định nghĩa và Cấp phát Ngân sách (`Section 4` & `Section 7`)

- **Trần ngân sách tổng (`TRAINING_LIMIT_SECONDS = 60 * 60`)**: Toàn bộ quá trình huấn luyện cả hai chế độ `easy` và `hard` trong một notebook không được vượt quá **3600 giây (60 phút)**.
- **Phân bổ mặc định có vùng đệm**: Ràng buộc `assert EASY_MINUTES + HARD_MINUTES <= 55.0` (ở v1.0 dùng `EASY_MINUTES = 18.0`, `HARD_MINUTES = 37.0`) giữ lại tối thiểu **5 phút dự phòng** dưới trần 60 phút để tránh vi phạm giới hạn do chi phí khởi tạo CUDA, biên dịch JIT hoặc lưu trữ file.
- **Chế độ kiểm thử đường ống (`SMOKE_TEST`)**: Khi đặt `SMOKE_TEST = True`, ngân sách rút xuống `0.25` phút/chế độ để kiểm tra luồng code và định dạng file xuất trong chưa đầy 1 phút.
- **Bộ cấp phát động `allowed_training_seconds(requested_minutes)`**: Cộng dồn `train_seconds_used` sau pha `easy` và giới hạn ngân sách pha `hard` theo phần thời gian còn lại `left = TRAINING_LIMIT_SECONDS - train_seconds_used`.

### 5.2. Thực thi Kỷ luật Thời gian 3 Tầng (`time.monotonic()`)

1. **Tầng gác cổng bên trong vòng lặp thuật toán (`Section 6`)**: Chốt `deadline = start + budget_seconds` và dừng sớm trước hạn (`while time.monotonic() + buffer < deadline`).
2. **Tầng đo kiểm độc lập bên ngoài (`Section 7`)**: Đo tổng `train_seconds_used` và hậu kiểm `assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2`.
3. **Tầng miễn trừ thời gian đánh giá (`Section 3` & `Section 9`)**: Các lần chạy `evaluate()` tách rời hoàn toàn khỏi `train_seconds_used`.

### 5.3. Hệ quả đối với Bộ nhớ (RAM/VRAM) và Thông lượng

| Khía cạnh tài nguyên | Nhánh Policy-based (`MAPPO`) | Nhánh Value-based (`VDN` / `QMIX`) |
| :--- | :--- | :--- |
| **Chiến lược bộ nhớ đệm** | Cấp phát trên VRAM (`DEVICE`) theo từng rollout và ghi đè xoay vòng mỗi iteration, không tích lũy trên RAM. | Lưu trữ trên RAM hệ thống qua Replay Buffer ép kiểu quan sát sang `np.float16` và hành động sang `np.uint8` để tiết kiệm bộ nhớ, chỉ ép lên `float32` trên GPU theo minibatch. |
| **Đặc trưng thông lượng vs. cập nhật** | Gom lô rollout lớn từ đa môi trường rồi cập nhật tập trung qua nhiều epochs bằng minibatch GPU. | Thu thập song song và cập nhật TD định kỳ mỗi `train_every` bước từ Replay Buffer. |

---

## 6. Bốn Hợp đồng Giao diện Bất biến (Pluggable Contracts)

Khi phát triển hoặc nâng cấp thuật toán trong **Section 5** và **Section 6**, bắt buộc phải giữ nguyên **4 hợp đồng giao diện** sau:

1. **Hợp đồng Định danh (`Section 5`)**:
   - `ALG_NAME`: chuỗi định danh ngắn (`'mappo'`, `'vdn'`, `'qmix'`) dùng đặt tên file xuất.
   - `ALG_FAMILY`: `'policy-based'` hoặc `'value-based'`.
2. **Hợp đồng `save_policy(model, path: str) -> str` (`Section 5` & `Section 8`)**:
   - Lưu file **TorchScript** bằng `torch.jit.trace` trên CPU, sau đó đưa `model` trở lại `DEVICE`.
   - Khi nạp lại bằng `torch.jit.load(path, map_location='cpu').eval()`:
     - Chỉ nhận đầu vào duy nhất là tensor quan sát cục bộ `obs` kiểu `float32 (N, 13, 13, 7)` (tuyệt đối không phụ thuộc `env.state()`, Critic hay Mixer).
     - Trả về `logits` kiểu `float32 (N, 21)` thỏa mãn `torch.isfinite(logits).all()` (che đòn đánh ô trống bằng `-1e8`, tuyệt đối không dùng `-inf`).
3. **Hợp đồng `train_one_setting(setting, seed, budget_seconds, cfg)` (`Section 6`)**:
   - Tuân thủ nghiêm ngặt `budget_seconds` bằng `time.monotonic()`.
   - Trả về bộ ba `(model, history, episodes)` tương thích với `save_policy` và quy trình tổng hợp kết quả.
4. **Hợp đồng `history` & Đầu ra (`Section 6`, `Section 9`, `Section 10`)**:
   - Mỗi phần tử `history[i]` chứa các khóa chuẩn: `'env_steps'`, `'win'`, `'death_pct'`, `'loss'`, `'minutes'`, `'episodes'`.
   - Mỗi notebook xuất `<algo>_easy.pt`, `<algo>_hard.pt`, `<algo>_results_A.json`, đồ thị `_training_curves.png`, và sẵn sàng xuất `results_B.json` cho Subtask B. Dùng [`report/scripts/verify_and_merge.py`](../report/scripts/verify_and_merge.py) (`--merge`) để gộp kết quả 2 thuật toán thành `results_A.json` tổng hợp khi nộp bài.
