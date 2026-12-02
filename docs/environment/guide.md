# Hướng dẫn sử dụng môi trường `battle_zones`

`battle_zones` là gói môi trường chiến đấu đa tác tử (MARL) tuân theo chuẩn PettingZoo (`ParallelEnv` / `AEC`), mở rộng từ `magent2` với cơ chế vùng hồi máu (`red`: không hồi máu, `green`: hồi máu x2) và cơ chế phản chiếu đối xứng cho đội `blue`.

---

## 1. Cấu trúc Package

```text
battle_zones/
│
├── env.py
│   ├── class: BattleZonesParallelEnv
│   ├── def:   parallel_env, easy_env, hard_env, raw_env
│   └── const: N_ACTIONS, MIRROR_ACTION
│
├── zones.py
│   ├── class: Zone
│   ├── class: HardZoneDistribution
│   └── def:   easy_layout, mirror_complete, rasterize
│
└── engine.py
    └── def:   load_engine
```

*(Các chức năng render hình ảnh/GIF trong `render.py` được lược bỏ khỏi tài liệu này, ngoại trừ cấu hình `render_mode` khi khởi tạo để hiển thị game.)*

---

## 2. Luồng Thực thi Vật lý Bên trong Engine C++

```mermaid
flowchart LR
    ACT["Dict hành động đồng thời<br/>red_0..80, blue_0..80<br/>(int 0..20)"] --> MIR["Lật ngang hành động Blue<br/>(nếu mirror_blue=True)"]
    MIR --> STEP1["1. C++ do_attack()<br/>Đánh 8 ô lân cận (-2 HP/hit)<br/>Đánh TRƯỚC khi di chuyển"]
    STEP1 --> STEP2["2. C++ starve(mult)<br/>Hồi máu theo ô đang đứng:<br/>Red=0, Thường=+0.1, Green=+0.2"]
    STEP2 --> STEP3["3. C++ do_move()<br/>Di chuyển bán kính 2<br/>(13 hướng, 6 = đứng yên)"]
    STEP3 --> OBS["Trích xuất Obs cục bộ (13,13,7)<br/>& lật ngang Obs đội Blue"]
    OBS --> STATE["Global State (45,45,7)<br/>(CHỈ dùng lúc Train CTDE)"]
```

---

## 3. Luồng tương tác cơ bản & Quy ước Tensor

```python
import battle_zones

# Khởi tạo môi trường (thêm render_mode="rgb_array" nếu cần lấy frame hiển thị)
env = battle_zones.parallel_env("easy", seed=0, render_mode="rgb_array")
obs, infos = env.reset(seed=0)

while env.agents:
    # Lấy global state nếu dùng centralized critic
    global_state = env.state(team="red")

    # Chọn action (0..20) cho từng agent còn sống trong env.agents
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}

    # Thực thi một bước tương tác
    obs, rewards, terminations, truncations, infos = env.step(actions)

    # Lấy khung hình nếu đã bật render_mode="rgb_array"
    frame = env.render()

stats = env.get_stats()
env.close()
```

### Quy ước Dữ liệu & Không gian Hành động Bất biến

1. **Observation cục bộ `obs[agent]` — `float32 (13, 13, 7)` (layout `[row=y, col=x, c]`, tâm `(6, 6)`):**
   - `c=0`: `obstacle` (tường bao quanh bản đồ).
   - `c=1`: `my_team` (`1.0` nếu có đồng đội).
   - `c=2`: `my_team_hp` (máu chuẩn hóa `[0, 1]`, tối đa `1.0` ứng với `10 HP`).
   - `c=3`: `enemy` (`1.0` nếu có quân địch).
   - `c=4`: `enemy_hp` (máu quân địch chuẩn hóa `[0, 1]`).
   - `c=5`: `red_zone` (`1.0` nếu là ô đỏ — không hồi máu, ưu tiên đè lên ô xanh).
   - `c=6`: `green_zone` (`1.0` nếu là ô xanh — hồi máu x2 = `+0.2 HP/step`).
2. **Global State `env.state(team="red")` — `float32 (map_size, map_size, 7)` (mặc định `45 x 45 x 7`):**
   - 7 kênh theo thứ tự: `[obstacle, red_presence, red_hp, blue_presence, blue_hp, red_zone, green_zone]`.
   - Khi truyền `team="blue"`, bản đồ được lật ngang và đảo kênh đội xanh lên trước (`[0, 3, 4, 1, 2, 5, 6]`).
3. **Ánh xạ Không gian Hành động `Discrete(21)` (theo `(dx, dy)` tính từ tâm `(x=6, y=6)`):**
   - `0..12` (`MOVE_OFFSETS`): `[(0,-2), (-1,-1), (0,-1), (1,-1), (-2,0), (-1,0), (0,0), (1,0), (2,0), (-1,1), (0,1), (1,1), (0,2)]` (`6` = đứng yên `(0, 0)`).
   - `13..20` (`ATTACK_OFFSETS`): `[(-1,-1), (0,-1), (1,-1), (-1,0), (1,0), (-1,1), (0,1), (1,1)]`.
   - Tọa độ trên lưới `obs` của vector `(dx, dy)` luôn là **`row = 6 + dy`, `col = 6 + dx`**.
4. **Một số thông số & phương thức bổ trợ:**
   - **`reset(options)`**: Hỗ trợ `options={"zones": Sequence[Zone]}` để chỉ định layout vùng riêng cho episode.
   - **`get_stats()`**: Trả về `red_alive`, `blue_alive`, `red_kills`, `red_deaths`, `blue_kills`, `blue_deaths`, `n_red`, `n_blue`, `frames`, và `winner` (`"red" | "blue" | "draw"`).
   - **Cơ chế chiến đấu & tầm nhìn**: HP tối đa là `10`, mỗi step hồi `+0.1 HP` ở ô thường, `+0.2 HP` ở `green_zone`, `0 HP` ở `red_zone`. Sát thương `2 HP/hit` đánh vào 8 ô lân cận **trước khi di chuyển** nên không bị trượt do mục tiêu né. Tầm nhìn tối đa bán kính 6 ô (các góc xa của cửa sổ `13x13` bị che bằng `0`).

---

## 4. Chi tiết Package và Class

### 4.1. Module `battle_zones.env`

#### 4.1.1. Class `BattleZonesParallelEnv`

- **Kế thừa**: `magent2.environments.magent_env.magent_parallel_env`, `gymnasium.utils.EzPickle`
- **Mô tả**: Môi trường chiến đấu đa tác tử theo chuẩn PettingZoo `ParallelEnv` trên bản đồ lưới `map_size × map_size`. Khi `mirror_blue=True`, quan sát và hành động của đội `blue` được phản chiếu theo trục ngang để một policy dùng chung có thể điều khiển cả hai đội từ góc nhìn xuất phát bên trái.
- **Các hàm chính**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `__init__` | `setting: "easy" \| "hard", map_size: int, max_cycles: int, mirror_blue: bool, zone_distribution: HardZoneDistribution?, zones: Sequence[Zone]?, seed: int?, render_mode: "rgb_array"?, **reward_args` | `env: BattleZonesParallelEnv` | Khởi tạo môi trường, vùng hồi máu và chế độ hiển thị game. |
| `reset` | `seed: int?, options: dict?` | `observations: Dict[str, ndarray], infos: Dict[str, dict]` | Đặt lại ván đấu, sinh đội hình đối xứng và trả về quan sát ban đầu. |
| `step` | `actions: Dict[str, int]` | `observations: Dict[str, ndarray], rewards: Dict[str, float], terminations: Dict[str, bool], truncations: Dict[str, bool], infos: Dict[str, dict]` | Thực thi đồng thời hành động của các agent và chuyển sang bước tiếp theo. |
| `state` | `team: "red" \| "blue"` | `state: ndarray` | Trả về trạng thái toàn cục phục vụ centralized critic (CTDE). |
| `alive_counts` | `—` | `counts: List[int]` | Lấy số lượng agent còn sống `[red_alive, blue_alive]`. |
| `get_stats` | `—` | `stats: dict` | Trả về thống kê kết quả trận đấu tới thời điểm hiện tại. |
| `render` | `—` | `frame: ndarray?` | Xuất khung hình RGB hiện tại nếu bật `render_mode="rgb_array"`. |

- **Các hàm khởi tạo public**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `parallel_env` | `setting: "easy" \| "hard", **kwargs` | `env: BattleZonesParallelEnv` | Tạo môi trường theo chuẩn PettingZoo Parallel API. |
| `easy_env` | `**kwargs` | `env: BattleZonesParallelEnv` | Tạo nhanh môi trường chế độ `"easy"` (layout cố định). |
| `hard_env` | `**kwargs` | `env: BattleZonesParallelEnv` | Tạo nhanh môi trường chế độ `"hard"` (layout ngẫu nhiên mỗi episode). |
| `raw_env` | `setting: "easy" \| "hard", **kwargs` | `env: parallel_to_aec_wrapper` | Tạo môi trường theo chuẩn tuần tự PettingZoo AEC API. |

> **Note:** Môi trường Parallel API xét các tác tử hành động cùng một lúc, có thể xảy ra xung đột hành động. Trong khi chuẩn AEC API xét các hành động nối chuỗi nhau, các tác tử hành động lần lượt.

---

### 4.2. Module `battle_zones.zones`

#### 4.2.1. Class `Zone`

- **Mô tả**: Đại diện cho một vùng hình vuông ảnh hưởng tới tốc độ hồi máu trên bản đồ (`"red"` = không hồi máu, `"green"` = hồi máu 2x) với gốc tọa độ ở góc trên-trái `(x, y)` và độ dài cạnh `size`. Nếu vùng đỏ và xanh chồng lấn, vùng đỏ được ưu tiên.
- **Các hàm chính**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `mirrored` | `map_size: int` | `zone: Zone` | Trả về `Zone` đối xứng qua trục dọc giữa bản đồ. |

#### 4.2.2. Class `HardZoneDistribution`

- **Mô tả**: Định nghĩa phân phối xác suất sinh ngẫu nhiên danh sách `Zone` ở đầu mỗi episode trong chế độ `"hard"`, gồm số lượng vùng đỏ `n_red`, vùng xanh `n_green`, kích thước cạnh `size` và cờ đối xứng `symmetric`.
- **Các hàm chính**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `sample` | `rng: np.random.Generator, map_size: int` | `zones: List[Zone]` | Sinh ngẫu nhiên một tập hợp vùng cho một episode. |
| `to_dict` | `—` | `config: dict` | Chuyển cấu hình phân phối hiện tại thành dictionary. |

- **Các hàm public khác**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `easy_layout` | `map_size: int` | `zones: List[Zone]` | Trả về layout cố định mặc định của chế độ `"easy"`. |
| `mirror_complete` | `zones: Sequence[Zone], map_size: int` | `zones: List[Zone]` | Bổ sung bản sao đối xứng trục dọc cho từng vùng trong danh sách. |
| `rasterize` | `zones: Sequence[Zone], map_size: int` | `red_mask: ndarray, green_mask: ndarray, recover_mult: ndarray` | Chuyển danh sách `Zone` thành ma trận mask và hệ số hồi máu (`0.0`, `1.0`, `2.0`). |

---

### 4.3. Module `battle_zones.engine`

- `load_engine`: `verbose: bool` → `lib: ctypes.CDLL` — Nạp engine mô phỏng đã patch và gắn vào `magent2` (tự động gọi khi import `battle_zones`).
