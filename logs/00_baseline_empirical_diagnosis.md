# Log Đối chứng 00: Phân tích Thực nghiệm Starter Kit & Staff Starter Baselines (v0.0)

Bản log này tổng hợp nguyên vẹn số liệu đã chạy thực tế có sẵn trong kho mã nguồn ban đầu (`starter_kit.ipynb` và `value-based-baseline.ipynb`), kết hợp đối chiếu mã nguồn `Policy-based/mappo.ipynb`. Đây là **mốc cơ sở (Baseline v0.0)** dùng để:
1. Đối chứng mức cải thiện của **MAPPO v1.0** và **QMIX v1.0** trong báo cáo IEEE.
2. Nhận diện trước toàn bộ lỗi thiết kế và bẫy huấn luyện của v0.0 để không lặp lại.

---

## 1. Dữ liệu Thực chạy số 1 — `notebooks/starter_kit.ipynb` (IPPO vs. Random)

- **Cấu hình chạy:** Thuật toán IPPO (Critic cục bộ `13x13`), 10 phút `easy` + 10 phút `hard` trên GPU RTX 4060 Ti, đối thủ huấn luyện: `RandomPolicy`.
- **Thông lượng đạt được:** `152,320 env_steps` trong `10.0 phút` ($\approx 254\text{ env steps/s} \approx 20,560\text{ agent transitions/s}$).

### Trích xuất Log Huấn luyện & Đánh giá Chính thức (chỉ đấu với `RandomPolicy`)

```text
[easy] it   10 |   0.1 min | steps    1280 | eps    2 | win 1.00 | kill   4.3% | death   1.2% | ret  -1.88 | ent 2.89
[easy] it   50 |   0.5 min | steps    6400 | eps   12 | win 0.10 | kill   6.2% | death  18.8% | ret   0.10 | ent 2.57
[easy] it  120 |   1.0 min | steps   15360 | eps   33 | win 1.00 | kill  99.0% | death   6.4% | ret   5.68 | ent 2.46
[easy] it 1190 |  10.0 min | steps  152320 | eps 1963 | win 1.00 | kill 100.0% | death   0.9% | ret   5.86 | ent 1.03

[hard] it   10 |   0.1 min | steps    1280 | eps    2 | win 0.50 | kill   5.6% | death   3.1% | ret  -1.67 | ent 2.90
[hard] it   50 |   0.4 min | steps    6400 | eps   12 | win 0.00 | kill   1.9% | death  15.3% | ret  -0.24 | ent 2.49
[hard] it  120 |   1.0 min | steps   15360 | eps   33 | win 1.00 | kill  98.6% | death   4.2% | ret   5.60 | ent 2.48
[hard] it 1190 |  10.0 min | steps  152320 | eps 2058 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.66

--- Đánh giá chính thức với RandomPolicy ---
easy/ippo_easy               [easy] win 100.0% | draw   0.0% | loss   0.0% | kill  99.9% | death   0.6% | K/D 161.90 | len 82
hard/ippo_hard               [hard] win 100.0% | draw   0.0% | loss   0.0% | kill  99.9% | death   0.2% | K/D 404.50 | len 82
hard/ippo_easy (transfer)    [hard] win 100.0% | draw   0.0% | loss   0.0% | kill 100.0% | death   0.5% | K/D 202.50 | len 79
```

**Nhận xét quan trọng từ Log 1:**
- Chỉ mất **đúng 1.0 phút (~15,000 bước)** là IPPO đã diệt sạch 99% `RandomPolicy`! Toàn bộ **9 phút còn lại** chỉ là bão hòa vô ích trên một đối thủ đứng yên chịu trận, hoàn toàn không học thêm được kỹ năng chiến thuật nào (như giữ đội hình hay rút về vùng xanh hồi máu — ván đấu kết thúc chỉ sau 33–82 bước nên cơ chế hồi máu thậm chí chưa kịp phát huy tác dụng!).

---

## 2. Dữ liệu Thực chạy số 2 — `notebooks/Value-based/value-based-baseline.ipynb` (VDN Starter trên Kaggle Tesla T4)

- **Cấu hình chạy:** Thuật toán VDN (`replay_size=512`, `batch_size=8`, `train_every=4`), chạy `EASY_MINUTES = 25.0` + `HARD_MINUTES = 30.0` (55 phút) trên **Kaggle GPU Tesla T4**, đối thủ huấn luyện: `RandomPolicy`.
- **Đánh giá:** Có gắn đầy đủ `base_policy_hard.pt` (`kimanh2002/base-policy`).

### Trích xuất Nguyên văn Kết quả Đánh giá Subtask A của VDN v0.0

```text
Device: cuda Tesla T4
Staff base policy: /kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1/base_policy_hard.pt

PASS TorchScript interface easy (81, 21)
PASS TorchScript interface hard (81, 21)

easy_to_easy random      [easy] win 100.0% | draw   0.0% | loss   0.0% | kill  85.8% | death   0.8% | K/D 106.92 | len 500
easy_to_easy base_policy [easy] win   0.0% | draw   0.0% | loss 100.0% | kill  10.1% | death 100.0% | K/D 0.10   | len 66
hard_to_hard random      [hard] win 100.0% | draw   0.0% | loss   0.0% | kill  72.6% | death   5.0% | K/D 14.48  | len 500
hard_to_hard base_policy [hard] win   0.0% | draw   2.0% | loss  98.0% | kill   0.9% | death  95.4% | K/D 0.01   | len 360
easy_to_hard random      [hard] win 100.0% | draw   0.0% | loss   0.0% | kill  71.6% | death   1.0% | K/D 70.68  | len 500
(easy_to_hard base_policy: bị cắt hiển thị cuối dòng stream, cùng xu hướng thua áp đảo)
```

---

## 3. Tổng hợp 6 Lỗi & Nguyên nhân Thất bại Cốt lõi của Baseline v0.0

| STT | Lỗi / Hạn chế trong v0.0 | Hậu quả Quan sát được | Cách Khắc phục Đã Đưa Vào v1.0 (`MAPPO` & `QMIX`) |
| :-: | :--- | :--- | :--- |
| **1** | **Chỉ train với `RandomPolicy`** | Đạt 100% win trước `Random` nhưng **0% win trước `base_policy_hard.pt`**, quân ta bị quét sạch 100% chỉ trong **66 bước** ở Easy! | Dùng `Random` làm bước khởi động ngắn (~2–3 phút đầu), sau đó tự động chuyển sang **PFSP Self-Play Pool** (tự đấu với các phiên bản chính mình ở nhiều mốc kỹ năng, tuyệt đối không vi phạm luật cấm dùng `base_policy`). |
| **2** | **VDN chia loãng phần thưởng `team_r / 81` & không dùng trạng thái toàn cục** | Ở Log VDN (`steps=1000..7000`), `loss = 0.0000 - 0.0002` cực nhỏ; mạng học rất chậm, thậm chí đánh với `Random` hết 500 bước vẫn chưa diệt hết địch (`kill 72.6%, len 500`). | Nâng cấp lên **Masked Monotonic QMIX** (có Hypernetwork nhận trạng thái toàn cục `s`) kết hợp **Auxiliary Individual TD Loss** ($\mathcal{L}_{\text{QMIX}} + 0.5\,\mathcal{L}_{\text{ind}}$) để từng tác tử nhận tín hiệu học sắc nét ngay lập tức. |
| **3** | **`replay_size = 512` & `batch_size = 8` ở Value-based** | 512 bước chỉ tương đương **1 ván đấu duy nhất**! Mạng Q liên tục học đi học lại trên đúng 1 ván vừa diễn ra, gây tương quan mẫu nặng nề và quên ngay chiến thuật cũ. | Nén quan sát bằng `float16` + hành động `uint8`, nâng `replay_size` lên **`6,000` bước** (~15–40 ván đa dạng) và tăng `batch_size = 32` kèm cập nhật mềm Polyak ($\tau = 0.005$). |
| **4** | **Lỗi thiếu Truncation Bootstrapping & lặp 81 lần `global_net` ở `Policy-based/mappo.ipynb`** | Khi ván đấu chạm 500 bước (`trunc=True`), `mappo.ipynb` gán giá trị tương lai bằng `0` thay vì $\gamma V(s_T)$, làm méo ước lượng Critic ở các trận giằng co dài hơi; đồng thời gọi CNN toàn cục dư thừa 81 lần/bước. | Khôi phục đầy đủ **Partial-Episode Truncation Bootstrapping**, bổ sung **Running ValueNorm (PopArt-lite)** và tối ưu `FastCentralCritic` chỉ tính đặc trưng toàn cục **1 lần/env/bước**. |
| **5** | **Đánh khống vào ô trống & Kiến trúc `Flatten` mù không gian** | Tác tử tốn rất nhiều thời gian đầu để tránh tự trừ điểm `-0.02` khi chém vào không khí; lớp `Linear` phẳng khó liên kết vị trí kẻ địch ít máu với hướng đòn đánh. | Giữ bản đồ `13x13`, trích đặc trưng trực tiếp tại tọa độ 21 hành động (**Spatial Action-Aligned Head**) và gắn **Invalid Attack Mask (`-1e8`)** ngay trong `forward(obs)`. |
| **6** | **PBRS v0.0 chỉ thưởng "lao về phía địch" (`approach_coef`)** | Dù còn 1 giọt máu hay đang đứng giữa vùng Đỏ không hồi máu, lính vẫn bị PBRS thúc lao vào chỗ đông địch dẫn tới nướng quân (`death 100%`). | Bổ sung **Zone-HP PBRS** bất biến chính sách: khi mất máu, thưởng thế năng khi tiến vào **vùng Xanh (`green_zone`)** và phạt thế năng khi nán lại **vùng Đỏ (`red_zone`)**. |
