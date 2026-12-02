# 01. Tổng quan Bài toán & Yêu cầu Dự án Battle-Zones MARL

Tài liệu này giúp thành viên mới nắm trọn vẹn bài toán, cơ chế vật lý của trò chơi, tiến độ nộp bài và công thức chấm điểm mà không cần đọc lại toàn bộ mã nguồn C++/Python.

---

## 1. Bối cảnh Bài toán

Trong môi trường **MAgent Battle-Zones**, hai đạo quân đối xứng — **Đội Đỏ (`red_0..red_80`, xuất phát bên trái)** và **Đội Xanh (`blue_0..blue_80`, xuất phát bên phải)** — giao chiến trên bản đồ lưới kích thước `45 x 45` (vòng ngoài cùng là tường, vùng đi lại được từ tọa độ `1` đến `43`).

Điểm khác biệt cốt lõi so với `magent2.battle_v4` gốc là sự xuất hiện của **các vùng địa hình ảnh hưởng tới tốc độ hồi máu**:
- **Ô thường ($\mu = 1$):** Tác tử còn sống tự hồi **+0.1 HP/bước** (tối đa 10 HP).
- **Vùng Đỏ (`red_zone`, $\mu = 0$):** Vùng tử địa — tác tử bị thương đứng tại đây **không thể hồi máu (0 HP/bước)**. Nếu vùng đỏ và vùng xanh đè lên nhau, vùng đỏ được ưu tiên.
- **Vùng Xanh (`green_zone`, $\mu = 2$):** Vùng hồi phục — tác tử đứng tại đây hồi máu **nhanh gấp đôi (+0.2 HP/bước)** (chỉ cần 50 bước để hồi đầy từ 0 lên 10 HP).

Các vùng này **không cản di chuyển** và **không cộng/trừ điểm thưởng trực tiếp**; tác động của chúng hoàn toàn thông qua lượng máu sinh tồn của đội quân trong giao tranh kéo dài.

---

## 2. Hai Chế độ Địa hình (`easy` và `hard`)

### 2.1. Chế độ `easy` — Bản đồ cố định (Huấn luyện == Đánh giá)

Sử dụng duy nhất 1 bố cục đối xứng cố định:
- **1 vùng đỏ `7 x 7`** nằm ngay khu vực trung tâm giữa hai đội (`x, y` từ `19` đến `25`).
- **4 vùng xanh `5 x 5`** nằm ở hai cánh phía sau lưng mỗi đội (góc trên-trái tại `(9,4)`, `(31,4)`, `(9,36)`, `(31,36)`).

![Bản đồ chế độ Easy](../../baseline/figures/easy_map.png)

### 2.2. Chế độ `hard` — Bản đồ sinh ngẫu nhiên mỗi ván

Mỗi khi gọi `env.reset()`, một bố cục địa hình mới được rút ngẫu nhiên độc lập:
- Số vùng ở nửa trái: $n_{\text{red}} \sim \mathcal{U}\{1, 2, 3\}$ và $n_{\text{green}} \sim \mathcal{U}\{1, 2, 3\}$.
- Cạnh hình vuông: $s_k \sim \mathcal{U}\{3, \dots, 9\}$.
- Mỗi hình vuông ở nửa trái đều được **lấy đối xứng gương qua trục dọc giữa bản đồ** ($x \mapsto 44 - x$) để đảm bảo công bằng tuyệt đối cho hai đội (tổng cộng 2–6 vùng đỏ và 2–6 vùng xanh mỗi trận).

![Các bản đồ mẫu ở chế độ Hard](../../baseline/figures/hard_maps.png)

---

## 3. Cơ chế Quan sát, Hành động và Thứ tự Xử lý Mỗi Bước

### 3.1. Quan sát Cục bộ của Từng Tác tử (`(13, 13, 7)`)

Mỗi tác tử chỉ nhìn thấy bán kính **6 ô** quanh mình (lưới `13 x 13`, bản thân đứng ở tâm `(6, 6)`, các ô góc nằm ngoài hình tròn bán kính 6 có giá trị `0`). Gồm 7 kênh theo thứ tự:
`[0: obstacle, 1: my_team, 2: my_team_hp, 3: enemy, 4: enemy_hp, 5: red_zone, 6: green_zone]` (giá trị HP đã chia cho 10 về đoạn `[0, 1]`).

![7 kênh quan sát của tác tử tiền tuyến](../../baseline/figures/obs_channels.png)

- **Trạng thái toàn cục `env.state()` (`(45, 45, 7)`):** Chứa toàn bộ bản đồ, **chỉ được phép dùng trong lúc huấn luyện** (cho Centralized Critic của MAPPO hoặc Mixing Network của QMIX).
- **Đối xứng Đội Xanh (`mirror_blue=True`):** Môi trường tự động lật ngang quan sát của quân Xanh và lật ngược lại lệnh điều khiển. Nhờ đó, **mọi tác tử của cả hai phe đều nhìn thế giới như thể đội mình xuất phát từ bên trái**, cho phép dùng chung 1 mạng nơ-ron để tự đấu (**Self-Play**) hoặc đấu chéo ở Subtask B.

### 3.2. Không gian Hành động (`Discrete(21)`) & Thứ tự C++ Engine

- **21 hành động rời rạc:**
  - `0..12`: Di chuyển tới 13 ô trong đĩa bán kính 2 (`6` là đứng yên tại chỗ).
  - `13..20`: Tấn công 8 ô sát cạnh xung quanh (gây **2 HP sát thương/đòn**; đánh nhầm đồng đội không gây sát thương).
- **Thứ tự thực thi vật lý trong 1 bước (`env.step`):**
  1. **Tấn công trước (`do_attack`):** Nếu ô cạnh bên đang có địch ở đầu bước, đòn đánh **chắc chắn trúng**; nếu ô trống, đòn đánh **chắc chắn trượt**.
  2. **Hồi máu (`starve`):** Cộng máu theo loại ô đang đứng (`0`, `+0.1` hoặc `+0.2` HP).
  3. **Di chuyển (`do_move`):** Tác tử còn sống bước sang ô mới.
- **Kết thúc ván đấu:** Khi một đội bị tiêu diệt hết hoặc chạm mốc `max_cycles = 500` bước. Đội còn nhiều quân sống sót hơn **thắng** (`win`), bằng nhau là **hòa** (`draw`).
- **Phần thưởng gốc của môi trường (Stock Rewards):** `+5` khi hạ 1 địch, `+0.2` khi đánh trúng địch, `-0.1` mỗi lần ra đòn đánh, `-0.005` mỗi bước thời gian, `-0.1` khi bị tiêu diệt. *(Lưu ý: Lúc train được phép định hình lại phần thưởng — Reward Shaping — nhưng lúc đánh giá luôn tính bằng kết quả thắng/thua và mạng hạ gục thực tế).*

---

## 4. Lộ trình 2 Giai đoạn và Cơ cấu Chấm điểm

### 4.1. Hai Giai đoạn Thực hiện

1. **Subtask A (18/11/2026 – 23:59 ngày 08/12/2026 — Code Freeze):**
   - Xây dựng, huấn luyện từ đầu và so sánh **2 họ thuật toán MARL**:
     - **Value-based:** chọn **QMIX** (`notebooks/A_value_based.ipynb`).
     - **Policy-based:** chọn **MAPPO** (`notebooks/A_policy_based.ipynb`).
   - Mỗi notebook được cấp **tối đa 60 phút GPU trên Kaggle** cho tổng thời gian huấn luyện cả `easy` + `hard` (không tính thời gian chạy đánh giá).
   - Chạy đủ **240 ván đánh giá chính thức / thuật toán** (tổng 480 ván cho 2 thuật toán):
     - `Easy -> Easy`: đấu `Random` (20 ván) + đấu `Staff Base Policy` (20 ván).
     - `Hard -> Hard`: đấu `Random` (50 ván) + đấu `Staff Base Policy` (50 ván).
     - `Easy -> Hard (Zero-shot Transfer)`: dùng policy học ở `easy` đem sang bản đồ `hard` đấu `Random` (50 ván) + `Staff Base Policy` (50 ván).
   - **Đóng băng code (Code Freeze):** Sau 23:59 ngày 08/12, không được sửa code hay huấn luyện lại. Đề cử **1 file policy tốt nhất** để thi đấu Subtask B.
2. **Subtask B (09/12/2026 – 23:59 ngày 12/12/2026):**
   - Giảng viên tung ra bộ các baseline mạnh đã huấn luyện kỹ ($\mathcal{B}$) trên chế độ `hard`.
   - Chỉ được điền đường dẫn các file baseline vào ô cấu hình của notebook đã nộp và bấm chạy đánh giá (50 ván/baseline, mô hình của nhóm cầm quân Đỏ, baseline cầm quân Xanh) để xuất `results_B.json`.
3. **Báo cáo & Phỏng vấn (16/12/2026 và sau đó):**
   - Báo cáo PDF chuẩn **IEEE tối đa 8 trang** (chưa tính tài liệu tham khảo & phụ lục).
   - Vấn đáp từng cá nhân để chấm mức độ nắm vững code và lý thuyết.

### 4.2. Trọng số Điểm Tổng kết & Công thức $S_B$

- **Báo cáo khoa học (Report):** 25%
- **Chất lượng mã nguồn (Code base):** 25%
- **Điểm thi đấu Subtask B:** 25% (tính bằng $25 \times S_B$)
- **Phỏng vấn cá nhân (Interview):** 25%

Trong đó, điểm thi đấu trước tập đối thủ $\mathcal{B}$ ở Subtask B được tính bởi:

$$S_B = \frac{1}{|\mathcal{B}|} \sum_{b \in \mathcal{B}} \left[ 0.8 (W_b + 0.5 D_b) + 0.2 \frac{k_b - d_b + 100}{200} \right] \in [0, 1]$$

với $W_b, D_b \in [0, 1]$ là tỷ lệ thắng và hòa, còn $k_b, d_b \in [0, 100]$ là phần trăm quân địch bị tiêu diệt và phần trăm quân ta bị mất. Như vậy, **80% điểm Subtask B nằm ở kết quả Thắng/Hòa** và **20% nằm ở hiệu số tiêu diệt – tổn thất ($k_b - d_b$)**.
