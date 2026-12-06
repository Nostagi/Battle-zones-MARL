# Battle-zones MARL

## 1. Giới thiệu dự án

Dự án nghiên cứu và huấn luyện các tác tử học tăng cường đa tác tử (Multi-Agent Reinforcement Learning - MARL) trong môi trường trò chơi chiến đấu theo đội:

- **Game / Environment (`battle_zones`)**: Môi trường mô phỏng chiến đấu đa tác tử phát triển trên nền tảng MAgent2, bổ sung cơ chế các vùng hồi máu (HP-regeneration zones) với các cấu hình độ khó khác nhau.
- **RL Agents (`agents`)**: Triển khai các thuật toán MARL (như MAPPO, QMIX, v.v.) cùng kiến trúc mạng, replay buffer và các interface chuẩn hóa để huấn luyện và đánh giá tác tử trong môi trường.

Để tìm hiểu chi tiết hơn về môi trường và các thuật toán, vui lòng tham khảo thư mục [`docs/`](./docs/).

## 2. Cấu trúc thư mục

Một số thư mục nền tảng chính của dự án:

```text
Game-MARL/
├── battle_zones/         # Environment huấn luyện (CẤM sửa đổi)
├── docs/                 # Tài liệu hệ thống, môi trường & thuật toán RL
│   ├── architecture.md   # Kiến trúc CTDE, backbone thực thi & hợp đồng giao diện
│   ├── environment/      # Tài liệu mô tả và hướng dẫn môi trường game
│   └── algorithms/       # Cơ sở lý thuyết MARL, Spec & nhật ký ADR
├── src/                  # Mã nguồn chuẩn hóa (common + algorithms) đồng bộ sang notebooks
├── notebooks/            # Các notebook hướng dẫn, cài đặt và thử nghiệm
├── scripts/              # Script CI kiểm định report và đồng bộ src -> notebooks
└── report/               # Tài nguyên đánh giá, kết quả checkpoint & báo cáo CI
```

## 3. Hướng dẫn cài đặt

Cài đặt các thư viện cần thiết từ file [`requirements.txt`](./requirements.txt):

```bash
# Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate.bat

# Dependencies (all-at-once)
pip install -r requirements.txt

# Trong trường hợp cần thiết, pytorch cuda vers.13.2
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

Xem thêm hướng dẫn cài đặt và chạy thử chi tiết tại thư mục [`notebooks/`](./notebooks/).

## x. Contributors

- 23021686 - [Nguyễn Trường Sơn](https://github.com/Nostagi)
- 23021702 - [Ngô Anh Tú](https://github.com/noone9725)
