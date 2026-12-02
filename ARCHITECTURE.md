# Kiến trúc Hệ thống Dự án Battle-Zones MARL (`ARCHITECTURE.md`)

Tài liệu này định nghĩa cấu trúc thư mục, luồng dữ liệu vật lý từ engine C++ lên tầng huấn luyện MARL và các hợp đồng giao diện bất biến giữa các thành phần trong dự án.

---

## 1. Bản đồ Cấu trúc Repository

```text
Battle-zones-MARL/
├── AGENTS.md                                      # Luật vận hành tự động nạp cho AI Agent
├── ARCHITECTURE.md                                # Tài liệu kiến trúc hệ thống (file này)
├── baseline/                                      # Tài nguyên công bố ngày 25/11 (CHỈ ĐỌC / ĐÁNH GIÁ)
│   ├── README.md                                  # Yêu cầu nộp bài Subtask A & học thuật
│   ├── base_policy_hard.pt                        # Staff Base Policy (CẤM dùng trong train)
│   └── figures/                                   # Hình minh họa bản đồ easy, hard, 7 kênh obs
├── battle_zones/                                  # Gói môi trường gốc (CẤM SỬA ĐỔI)
│   └── battle_zones/
│       ├── csrc/                                  # MAgent2 C++ engine đã patch recover_map
│       ├── engine.py                              # Tự biên dịch g++ -> libmagent_zones.so
│       ├── env.py                                 # BattleZonesParallelEnv (PettingZoo API)
│       ├── zones.py                               # Sinh vùng hồi máu easy (tĩnh) / hard (ngẫu nhiên)
│       └── render.py                              # Xuất khung hình RGB & GIF
├── docs/
│   ├── enviroment/                                # Tài liệu gốc của môn học (description.pdf, guide.md)
│   ├── agents/ippo/                               # Lý thuyết tham khảo IPPO từ starter_kit
│   ├── src/                                       # Phân tích khung xương sống starter
│   └── project/                                   # Tài liệu trung tâm phục vụ nghiên cứu & báo cáo
│       ├── 01_PROJECT_OVERVIEW.md                 # Tổng quan bài toán & cách tính điểm cho người mới
│       ├── 02_STRICT_RULES_AND_CHECKLIST.md       # Luật chơi, điều cấm & checklist nộp bài
│       ├── 03_THEORY_AND_DESIGN_EVOLUTION.md      # Lý thuyết MARL dễ hiểu + Nhật ký ADR tiến hóa
│       └── 04_KAGGLE_EXECUTION_GUIDE.md           # Hướng dẫn chạy trên Kaggle Free GPU từ A-Z
├── logs/                                          # Lưu trữ log chạy thực nghiệm & chẩn đoán lỗi
│   ├── README.md                                  # Quy trình ghi log
│   ├── TEMPLATE_RUN_LOG.md                        # Mẫu điền log từ Kaggle
│   └── 00_baseline_empirical_diagnosis.md         # Chẩn đoán baseline v0.0 (IPPO & VDN starter)
├── notebooks/
│   ├── starter_kit.ipynb                          # Notebook hướng dẫn làm quen gốc
│   ├── Policy-based/mappo.ipynb                   # Starter tham khảo ngày 25/11 (giữ làm mốc v0.0)
│   ├── Value-based/value-based-baseline.ipynb     # Starter tham khảo ngày 25/11 (giữ làm mốc v0.0)
│   ├── A_policy_based.ipynb                       # [SẢN PHẨM CHÍNH] MAPPO tự huấn luyện (Subtask A & B)
│   └── A_value_based.ipynb                        # [SẢN PHẨM CHÍNH] QMIX tự huấn luyện (Subtask A & B)
└── scripts/
    └── verify_and_merge.py                        # Kiểm thử TDD & gộp results_A.json cho 2 thuật toán
```

---

## 2. Luồng Thực thi Vật lý Bên trong Môi trường (`battle_zones`)

```mermaid
flowchart LR
    ACT["Dict hành động đồng thời<br/>red_0..80, blue_0..80<br/>(int 0..20)"] --> MIR["Lật ngang hành động Blue<br/>(nếu mirror_blue=True)"]
    MIR --> STEP1["1. C++ do_attack()<br/>Đánh 8 ô lân cận (-2 HP/hit)<br/>Đánh TRƯỚC khi di chuyển"]
    STEP1 --> STEP2["2. C++ starve(mult)<br/>Hồi máu theo ô đang đứng:<br/>Red=0, Thường=+0.1, Green=+0.2"]
    STEP2 --> STEP3["3. C++ do_move()<br/>Di chuyển bán kính 2<br/>(13 hướng, 6 = đứng yên)"]
    STEP3 --> OBS["Trích xuất Obs cục bộ (13,13,7)<br/>& lật ngang Obs đội Blue"]
    OBS --> STATE["Global State (45,45,7)<br/>(CHỈ dùng lúc Train CTDE)"]
```

### Quy ước Tensor Bất biến

1. **Observation cục bộ `obs[agent]` — `float32 (13, 13, 7)` (layout `[row=y, col=x, c]`, tâm `(6, 6)`):**
   - `c=0`: `obstacle` (tường bao quanh bản đồ).
   - `c=1`: `my_team` (`1.0` nếu có đồng đội).
   - `c=2`: `my_team_hp` (máu chuẩn hóa `[0, 1]`, tối đa `1.0` ứng với 10 HP).
   - `c=3`: `enemy` (`1.0` nếu có quân địch).
   - `c=4`: `enemy_hp` (máu quân địch chuẩn hóa `[0, 1]`).
   - `c=5`: `red_zone` (`1.0` nếu là ô đỏ — không hồi máu, ưu tiên đè lên ô xanh).
   - `c=6`: `green_zone` (`1.0` nếu là ô xanh — hồi máu x2 = `+0.2 HP/step`).
2. **Global State `env.state(team="red")` — `float32 (45, 45, 7)`:**
   - Kênh: `[obstacle, red_presence, red_hp, blue_presence, blue_hp, red_zone, green_zone]`.
   - Khi truyền `team="blue"`, bản đồ được lật ngang và đảo kênh đội xanh lên trước (`[0, 3, 4, 1, 2, 5, 6]`).
3. **Ánh xạ Không gian Hành động `Discrete(21)` (theo `(dx, dy)` tính từ tâm `(x=6, y=6)`):**
   - `0..12` (`MOVE_OFFSETS`): `[(0,-2), (-1,-1), (0,-1), (1,-1), (-2,0), (-1,0), (0,0), (1,0), (2,0), (-1,1), (0,1), (1,1), (0,2)]` (`6` = đứng yên `(0,0)`).
   - `13..20` (`ATTACK_OFFSETS`): `[(-1,-1), (0,-1), (1,-1), (-1,0), (1,0), (-1,1), (0,1), (1,1)]`.
   - Tọa độ trên lưới `obs` của vector `(dx, dy)` luôn là **`row = 6 + dy`, `col = 6 + dx`**.

---

## 3. Kiến trúc Khung Xương sống (Backbone) của 2 Notebook Nộp bài

Cả `notebooks/A_policy_based.ipynb` (**MAPPO**) và `notebooks/A_value_based.ipynb` (**QMIX**) bắt buộc tuân theo kiến trúc phân tách **CTDE (Centralized Training with Decentralized Execution)**:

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

## 4. Bốn Hợp đồng Giao diện Không Được Phá Vỡ

1. **Định danh thuật toán:**
   - `A_policy_based.ipynb`: `ALG_NAME = 'mappo'`, `ALG_FAMILY = 'policy-based'`
   - `A_value_based.ipynb`: `ALG_NAME = 'qmix'`, `ALG_FAMILY = 'value-based'`
2. **Hợp đồng `save_policy(model, path)`:**
   - Lưu file TorchScript bằng `torch.jit.trace` trên CPU, sau đó đưa `model` trở lại `DEVICE`.
   - Khi nạp bằng `load_policy(path)` (`TorchPolicy` mặc định `deterministic=False`, lấy mẫu qua `Categorical(logits=logits)`):
     - Với **MAPPO**: xuất thẳng logits đã che đòn đánh ô trống bằng `-1e8`.
     - Với **QMIX**: bọc qua `QToLogits(q_net, greedy_logit=25.0)` sau khi che đòn đánh ô trống để biến hành động `argmax Q` thành phân phối gần tất định ($p \approx 1.0$).
3. **Hợp đồng Ngân sách Thời gian (`TRAINING_LIMIT_SECONDS = 3600`):**
   - Tổng `EASY_MINUTES + HARD_MINUTES <= 55.0` phút (chừa 5 phút đệm an toàn).
   - Mọi vòng lặp học kiểm tra `time.monotonic()` trước `deadline` và hậu kiểm `assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2`.
4. **Hợp đồng Đầu ra Nộp bài:**
   - Mỗi notebook tự xuất `<algo>_easy.pt`, `<algo>_hard.pt`, `<algo>_results_A.json`, `results_A.json`, ảnh đồ thị học, và sẵn sàng xuất `results_B.json` khi kích hoạt cờ Subtask B.
   - Dùng `scripts/verify_and_merge.py --merge` để gộp `mappo_results_A.json` và `qmix_results_A.json` thành file `results_A.json` tổng hợp cho cả 2 thuật toán khi nộp Subtask A.
