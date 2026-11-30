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
│   │
│   ├── class: HardZoneDistribution
│   │
│   └── def easy_layout, mirror_complete, rasterize
│
└── engine.py
    └── def load_engine
```

*(Các chức năng render hình ảnh/GIF trong `render.py` được lược bỏ khỏi tài liệu này, ngoại trừ cấu hình `render_mode` khi khởi tạo để hiển thị game.)*

---

## 2. Luồng tương tác cơ bản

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

### Quy ước dữ liệu tương tác

- **Action (int `0..20`)**:
  - `0..12`: Di chuyển trong phạm vi bán kính 2 (`6` là đứng yên).
  - `13..20`: Tấn công 8 ô xung quanh.
- **Observation (matrix `(13, 13, 7)`)** (`float32`, layout `[y, x, c]` - row, col, channel):
  - 7 kênh theo thứ tự: `obstacle`, `my_presence`, `my_hp`, `other_presence`, `other_hp`, `red_zone`, `green_zone`.
- **Global State (matrix `(map_size, map_size, 7)`)** (`float32`, layout `[y, x, c]`):
  - 7 kênh theo thứ tự: `obstacle` (vật cản, phe thứ 3), `red_presence`, `red_hp`, `blue_presence`, `blue_hp`, `red_zone`, `green_zone` (khi `team="blue"`, bản đồ được lật ngang và hoán đổi kênh `blue` lên trước).
- **`reset(options)`**: Hỗ trợ `options={"zones": Sequence[Zone]}` để chỉ định layout vùng riêng cho episode.
- **`get_stats()`**: Trả về `red_alive`, `blue_alive`, `red_kills`, `red_deaths`, `blue_kills`, `blue_deaths`, `n_red`, `n_blue`, `frames`, và `winner` (`"red" | "blue" | "draw"`).

- Một số setting khác:
  - HP tối đa là 10. Mỗi step sẽ tự hồi 0.1 HP ở mức chuẩn. Bị tiêu diệt khi HP về 0. Tuy nhiên, kết quả trả về đã chuẩn hóa (scaling) về [0, 1.0] thay vì mức nguyên bản.
  - Tầm đánh tối đa 2 ô lân cận (hình thoi-tròn, đánh thẳng xa hơn đánh chéo). Sát thương 2 HP/hit (đánh trước khi di chuyển, nên không có miss hitting).
  - Tầm nhìn tối đa 6 ô lân cận (quay bán kính tương tự tầm đánh). Giải thích cho observation `13 x 13` (hình vuông), thì tất nhiên, các góc của tầm nhìn hình vuông đó (ô ở xa) sẽ bị che đi (default = 0).

---

## 3. Chi tiết Package và Class

### 3.1. Module `battle_zones.env`

#### 3.1.1. Class `BattleZonesParallelEnv`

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

> **Note:** Môi trường Parallel API xét các tác tử hành động cùng một lúc, sẽ có xảy ra conflict trong hành động. Trong khi chuẩn AEC API xét các hành động nối chuỗi nhau, các tác tử hành động lần lượt.

---

### 3.2. Module `battle_zones.zones`

#### 3.2.1 Class `Zone`

- **Mô tả**: Đại diện cho một vùng hình vuông ảnh hưởng tới tốc độ hồi máu trên bản đồ (`"red"` = không hồi máu, `"green"` = hồi máu 2x) với gốc tọa độ ở góc trên-trái `(x, y)` và độ dài cạnh `size`. Nếu vùng đỏ và xanh chồng lấn, vùng đỏ được ưu tiên.
- **Các hàm chính**:

| Hàm | Đầu vào (`Input`) | Đầu ra (`Output`) | Chức năng |
| --- | --- | --- | --- |
| `mirrored` | `map_size: int` | `zone: Zone` | Trả về `Zone` đối xứng qua trục dọc giữa bản đồ. |

#### 3.2.2. Class `HardZoneDistribution`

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

### 3.3. Module `battle_zones.engine`

- `load_engine`: `verbose: bool` → `lib: ctypes.CDLL` - Nạp engine mô phỏng đã patch và gắn vào `magent2` (tự động gọi khi import `battle_zones`).
