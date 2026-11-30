# Thuật toán Independent Proximal Policy Optimization (IPPO)

Tài liệu này trình bày cơ sở lý thuyết, hệ thống phân loại thuật toán, kiến trúc mạng nơ-ron và quy trình huấn luyện chi tiết của thuật toán **Independent Proximal Policy Optimization (IPPO)** trong bối cảnh **Multi-Agent Reinforcement Learning (MARL)** — học tăng cường đa tác tử. Toàn bộ phân tích kỹ thuật và quy trình thực thi được đối chiếu trực tiếp với bản cài đặt tham chiếu trong [`notebooks/starter_kit.ipynb`](../../../notebooks/starter_kit.ipynb) trên môi trường mô phỏng chiến đấu `battle_zones`.

---

## Mục lục

1. [Tổng quan và Đặt bài toán](#1-tổng-quan-và-đặt-bài-toán)
2. [Phân loại thuật toán IPPO](#2-phân-loại-thuật-toán-ippo)
3. [Cơ sở lý thuyết nền tảng](#3-cơ-sở-lý-thuyết-nền-tảng)
4. [Kiến trúc và Kỹ thuật Cài đặt trong `starter_kit.ipynb`](#4-kiến-trúc-và-kỹ-thuật-cài-đặt-trong-starter_kitipynb)
5. [Quy trình thuật toán và Mã giả](#5-quy-trình-thuật-toán-và-mã-giả)
6. [Bảng siêu tham số và Ý nghĩa thực nghiệm](#6-bảng-siêu-tham-số-và-ý-nghĩa-thực-nghiệm)
7. [Hạn chế của IPPO và Hướng mở rộng](#7-hạn-chế-của-ippo-và-hướng-mở-rộng)
8. [Tài liệu tham khảo](#8-tài-liệu-tham-khảo)

---

## 1. Tổng quan và Đặt bài toán

### 1.1. Từ đơn tác tử đến đa tác tử: Mô hình Dec-POMDP

Trong học tăng cường đơn tác tử (*Single-Agent Reinforcement Learning*), môi trường thường được mô hình hóa bằng một **Markov Decision Process (MDP)** — quá trình quyết định Markov, nơi một tác tử duy nhất quan sát đầy đủ trạng thái $s_t$ của hệ thống. Tuy nhiên, trong môi trường chiến đấu `battle_zones`, có đồng thời $N = 81$ tác tử phe đỏ (`red_0..red_80`) phối hợp chống lại 81 tác tử phe xanh (`blue_0..blue_80`), và mỗi tác tử chỉ quan sát được một vùng cục bộ quanh vị trí của mình.

Bài toán này được hình thức hóa chặt chẽ bằng một **Decentralized Partially Observable Markov Decision Process (Dec-POMDP)** — quá trình quyết định Markov quan sát bộ phận phi tập trung, định nghĩa bởi bộ tám thành phần:

$$\mathcal{M} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{N}}, P, \{R_i\}_{i \in \mathcal{N}}, \{\Omega_i\}_{i \in \mathcal{N}}, O, \gamma \rangle$$

Ánh xạ trực tiếp các thành phần toán học vào môi trường `battle_zones`:

| Ký hiệu | Thuật ngữ tiếng Anh | Giải thích & Ánh xạ trong `battle_zones` |
| :--- | :--- | :--- |
| $\mathcal{N}$ | *Set of Agents* | Tập hợp các tác tử đang học; trong `starter_kit.ipynb`, $\mathcal{N} = \{\text{red}_0, \dots, \text{red}_{80}\}$ với $|\mathcal{N}| = 81$. |
| $\mathcal{S}$ | *Global State Space* | Không gian trạng thái toàn cục của bản đồ, biểu diễn bởi tensor `env.state()` kích thước $(45, 45, 7)$. |
| $\mathcal{A}_i$ | *Action Space* | Không gian hành động rời rạc của tác tử $i$: `Discrete(21)` gồm 13 hành động di chuyển (bao gồm đứng yên `stay = 6`) và 8 hành động tấn công. Hành động chung (*joint action*) là $\mathbf{a} = (a_1, \dots, a_N)$. |
| $P(s' \mid s, \mathbf{a})$ | *State Transition Function* | Hàm xác suất chuyển trạng thái toàn cục khi tất cả tác tử thực thi đồng thời hành động chung $\mathbf{a}$ (tuân theo giao thức `ParallelEnv`). |
| $R_i(s, \mathbf{a})$ | *Reward Function* | Hàm phần thưởng cá nhân cho tác tử $i$ tại mỗi bước thời gian $t$, ký hiệu $r_{i,t}$. |
| $\Omega_i$ | *Observation Space* | Không gian quan sát cục bộ của tác tử $i$: tensor $o_i \in \mathbb{R}^{13 \times 13 \times 7}$ ứng với tầm nhìn bán kính 6 ô (7 kênh: `obstacle`, `my_team`, `my_hp`, `enemy`, `enemy_hp`, `red_zone`, `green_zone`). |
| $O(o_i \mid s, i)$ | *Observation Function* | Hàm trích xuất quan sát cục bộ $o_i$ từ trạng thái toàn cục $s$ cho tác tử $i$. |
| $\gamma \in [0, 1)$ | *Discount Factor* | Hệ số chiết khấu đánh giá trọng số của phần thưởng tương lai so với phần thưởng hiện tại ($\gamma = 0.99$). |

Mục tiêu của mỗi tác tử $i$ là tìm một **Policy** (chính sách) $\pi_i(a_i \mid o_i)$ sao cho tối đa hóa kỳ vọng tổng phần thưởng chiết khấu (*expected discounted return*):

$$J(\pi_i) = \mathbb{E}_{\tau \sim \pi} \left[ \sum_{t=0}^{H-1} \gamma^t r_{i,t} \right]$$

trong đó $\tau$ là quỹ đạo tương tác (*trajectory*) và $H$ là độ dài tối đa của một tập chơi (*episode*, `max_cycles = 500`).

### 1.2. Ý tưởng cốt lõi của IPPO

**Independent Proximal Policy Optimization (IPPO)** (de Witt et al., 2020) là phương pháp mở rộng trực tiếp thuật toán **Proximal Policy Optimization (PPO)** (Schulman et al., 2017) sang miền MARL theo hướng **Independent Learning** (học độc lập):

1. Mỗi tác tử $i$ xem toàn bộ phần còn lại của hệ thống — bao gồm cả đồng đội lẫn đối thủ — như một phần của môi trường xung quanh.
2. Chính sách hành động (**Actor**) $\pi_\theta(a_i \mid o_i)$ và hàm ước lượng giá trị (**Critic**) $V_\phi(o_i)$ của tác tử $i$ **đều chỉ sử dụng quan sát cục bộ $o_i$**, hoàn toàn không sử dụng trạng thái toàn cục $s$.
3. Trong môi trường có các tác tử đồng nhất (*homogeneous agents*) như `battle_zones`, IPPO thường kết hợp với kỹ thuật **Parameter Sharing (PS)** — chia sẻ tham số: tất cả 81 tác tử phe đỏ sử dụng chung một bộ trọng số mạng $(\theta, \phi)$, giúp tăng hiệu quả mẫu (*sample efficiency*) lên gấp $N$ lần và đảm bảo khả năng mở rộng (*scalability*).

---

## 2. Phân loại thuật toán IPPO

Để định vị chính xác IPPO trong bản đồ lý thuyết học tăng cường, bảng dưới đây tổng hợp phân loại theo các tiêu chuẩn kinh điển, kèm phân tích chi tiết ở các tiểu mục kế tiếp.

| Tiêu chí phân loại | Phân loại của IPPO | Đặc điểm cốt lõi trong `starter_kit.ipynb` |
| :--- | :--- | :--- |
| **Chính sách thu thập vs. cập nhật** | **On-policy** *(near on-policy trong mỗi iteration)* | Thu thập rollout bằng $\pi_{\theta_{\text{old}}}$, cập nhật $\pi_\theta$ qua $K=4$ epochs với clipping, sau đó **hủy bỏ** buffer. |
| **Chế độ tương tác môi trường** | **Online Learning** | Liên tục tương tác trực tiếp với môi trường `battle_zones` xen kẽ giữa thu thập dữ liệu và tối ưu hóa. |
| **Phương pháp ước lượng giá trị/lợi thế** | **Lai giữa TD và MC (via GAE)** | Sử dụng GAE với $\lambda = 0.95$ trên rollout hữu hạn $T=128$ có bootstrapping ở biên. |
| **Sử dụng mô hình môi trường** | **Model-free** | Không ước lượng hàm chuyển trạng thái $P(s' \mid s, \mathbf{a})$ hay hàm phần thưởng $R$. |
| **Cấu trúc tối ưu hóa** | **Policy-based / Actor-Critic** | Tối ưu trực tiếp chính sách $\pi_\theta$ (Actor) có hỗ trợ của hàm giá trị $V_\phi$ (Critic) làm baseline. |
| **Mô hình huấn luyện MARL** | **Independent Learning + PS (CTDE)** | Critic cục bộ $V_\phi(o_i)$; gom dữ liệu tập trung để cập nhật chung, triển khai Actor độc lập. |

### 2.1. On-policy hay Off-policy?

IPPO thuộc nhóm thuật toán **On-policy** (học trên chính sách hiện hành).

- **Khái niệm**: Trong học tăng cường, **Behavior Policy** ($\pi_{\text{behavior}}$) là chính sách dùng để tương tác với môi trường và sinh dữ liệu, còn **Target Policy** ($\pi_{\text{target}}$) là chính sách đang được tối ưu hóa. Thuật toán là *On-policy* khi $\pi_{\text{behavior}} = \pi_{\text{target}}$, ngược lại là *Off-policy* khi $\pi_{\text{target}}$ có thể học từ dữ liệu sinh ra bởi các chính sách cũ hơn hoặc khác biệt (lưu trữ trong **Experience Replay Buffer** — bộ đệm phát lại trải nghiệm, như ở **Deep Q-Network (DQN)** hoặc **QMIX**).
- **Cơ chế trong IPPO (`starter_kit.ipynb`)**:
  - Tại mỗi vòng lặp (*iteration*), các tác tử dùng chính sách hiện tại $\pi_{\theta_{\text{old}}}$ để thu thập đúng $T = 128$ bước môi trường vào bộ đệm tạm (`buf_obs`, `buf_act`, `buf_logp`, ...).
  - Trong pha cập nhật, PPO tái sử dụng lô dữ liệu này cho $K = 4$ vòng lặp (*epochs*) bằng **Importance Sampling (IS)** — lấy mẫu có trọng số tỷ số xác suất $r_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}$. Ngay sau epoch đầu tiên, $\pi_\theta$ đã lệch nhẹ khỏi $\pi_{\theta_{\text{old}}}$; vì vậy xét về mặt toán học chặt chẽ, PPO vận hành theo cơ chế *near on-policy* (gần trên chính sách), trong đó hàm cắt cụt (*clipping*) buộc $\pi_\theta$ không được rời xa $\pi_{\theta_{\text{old}}}$.
  - Ngay khi hoàn tất $K = 4$ epochs, toàn bộ bộ đệm rollout bị **xóa/ghi đè hoàn toàn** ở vòng lặp kế tiếp. Chính sách mới bắt buộc phải tự thu thập dữ liệu mới. Do đó, ở cấp độ thuật toán, IPPO được phân loại là **On-policy**.

### 2.2. Online Learning hay Offline Learning?

IPPO là thuật toán **Online Learning** (học trực tuyến).

- **Khái niệm**:
  - **Online Learning**: Tác tử tương tác liên tục với môi trường thực hoặc môi trường mô phỏng trong suốt quá trình huấn luyện. Dữ liệu mới liên tục được sinh ra theo chính sách đang cải thiện.
  - **Offline Learning** (hay *Batch Reinforcement Learning*): Tác tử chỉ học từ một tập dữ liệu tĩnh $\mathcal{D}$ đã được thu thập sẵn trước đó, hoàn toàn không được phép tương tác thêm với môi trường trong lúc huấn luyện.
- **Cơ chế trong IPPO**: Trong `train_ippo`, vòng lặp `while time.time() - t_start < budget` luân phiên trực tiếp giữa gọi `env.step(actions)` để thu thập quỹ đạo mới và cập nhật trọng số `ac`. Vì mang bản chất On-policy, IPPO bắt buộc phải chạy ở chế độ Online Learning.

### 2.3. Temporal Difference (TD) hay Monte Carlo (MC)?

IPPO không thuần túy là **Temporal Difference (TD)** hay **Monte Carlo (MC)**, mà sử dụng **Generalized Advantage Estimation (GAE)** — một cơ chế nội suy liên tục giữa TD và MC nhằm kiểm soát **Bias–Variance Trade-off** (sự đánh đổi giữa độ chệch và phương sai).

- **Monte Carlo (MC)**: Ước lượng giá trị trả về (*return*) bằng tổng phần thưởng thực tế cho đến cuối tập chơi: $G_t = \sum_{k=0}^{H-1-t} \gamma^k r_{t+k}$. Phương pháp này **không chệch** (*unbiased*), nhưng có **phương sai rất cao** (*high variance*) do tích lũy ngẫu nhiên của mọi bước hành động trong tương lai — đặc biệt nghiêm trọng trong môi trường dài 500 bước và hỗn loạn như `battle_zones`.
- **Temporal Difference (TD)** (cụ thể là 1-step TD / TD(0)): Ước lượng giá trị mục tiêu bằng phần thưởng tức thời cộng với giá trị dự đoán của trạng thái kế tiếp (**Bootstrapping**): $\hat{G}_t^{(1)} = r_t + \gamma V_\phi(o_{t+1})$. Phương pháp này có **phương sai thấp** (*low variance*), nhưng mang **độ chệch** (*bias*) vì phụ thuộc vào độ chính xác của mạng Critic $V_\phi$.
- **GAE($\gamma, \lambda$) trong IPPO**:
  - Định nghĩa sai số TD 1 bước (*1-step TD residual*):
    $$\delta_t = r_t + \gamma V_\phi(o_{t+1}) - V_\phi(o_t)$$
  - GAE tổng hợp có trọng số mũ các sai số TD tương lai với tham số suy giảm $\lambda \in [0, 1]$:
    $$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$
  - **Hai trường hợp giới hạn**:
    - Khi $\lambda = 0$: $\hat{A}_t^{\text{GAE}(\gamma, 0)} = \delta_t$ $\implies$ thuần **1-step TD** (phương sai tối thiểu, độ chệch cao nhất).
    - Khi $\lambda = 1$: $\hat{A}_t^{\text{GAE}(\gamma, 1)} = \sum_{l=0}^{\infty} \gamma^l r_{t+l} - V_\phi(o_t)$ $\implies$ tương đương **MC** có trừ baseline (độ chệch tối thiểu, phương sai cao nhất).
  - **Lưu ý thực nghiệm trong `starter_kit.ipynb`**: Bộ cài đặt chọn $\lambda = 0.95$ và cắt đoạn rollout ở độ dài hữu hạn $T = 128$, sử dụng giá trị bootstrap `next_v = V(o_T)` ở bước cuối rollout. Do đó, ngay cả khi $\lambda$ gần 1, ước lượng lợi thế và mục tiêu giá trị (`ret = adv + buf_val`, tương đương $TD(\lambda)$ truncated) vẫn có yếu tố **bootstrapping kiểu TD** tại biên rollout và tại các tập chơi bị cắt bởi giới hạn thời gian (*truncation*).

### 2.4. Vai trò của CTDE trong IPPO

**Centralized Training with Decentralized Execution (CTDE)** — huấn luyện tập trung, thực thi phi tập trung — là mô hình chuẩn mực trong MARL:

- **Decentralized Execution (Thực thi phi tập trung)**: Khi triển khai đánh giá hoặc thi đấu, mỗi tác tử $i$ chỉ nhận quan sát cục bộ $o_i$ và tự quyết định hành động $a_i \sim \pi_\theta(\cdot \mid o_i)$ mà không cần truyền thông tin hay biết trạng thái toàn cục.
- **Centralized Training (Huấn luyện tập trung)**: Trong quá trình huấn luyện, một bộ học trung tâm (*central learner*) tổng hợp dữ liệu chuyển trạng thái của toàn bộ $N = 81$ tác tử để tính toán gradient và cập nhật bộ tham số dùng chung $\theta, \phi$.

> **Lưu ý học thuật**: Trong tài liệu MARL, đôi khi IPPO được gọi là **DTDE** (*Decentralized Training with Decentralized Execution*) nếu mỗi tác tử có mạng riêng và không chia sẻ thông tin. Tuy nhiên, khi áp dụng **Parameter Sharing** (như trong `starter_kit.ipynb`), quá trình gom lô dữ liệu của cả đội để cập nhật chung một mạng Actor-Critic vận hành theo khuôn khổ CTDE, điểm khác biệt duy nhất so với **Multi-Agent PPO (MAPPO)** là Critic của IPPO chỉ nhận quan sát cục bộ $V_\phi(o_i)$ thay vì trạng thái toàn cục $V_\phi(s)$.

---

## 3. Cơ sở lý thuyết nền tảng

### 3.1. Policy Gradient và Kiến trúc Actor-Critic

Các phương pháp **Policy Gradient (PG)** — đạo hàm chính sách — tham số hóa trực tiếp chính sách bằng mạng nơ-ron $\pi_\theta(a \mid o)$ và tối ưu hóa hàm mục tiêu $J(\theta)$ bằng phương pháp tăng gradient (*gradient ascent*). Theo **Policy Gradient Theorem** (Sutton et al., 2000):

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(a_t \mid o_t) \, A^{\pi_\theta}(o_t, a_t) \right]$$

trong đó **Advantage Function** (hàm lợi thế) được định nghĩa là:

$$A^{\pi}(o_t, a_t) = Q^{\pi}(o_t, a_t) - V^{\pi}(o_t)$$

- **Ý nghĩa trực quan**: $V^\pi(o_t)$ là giá trị kỳ vọng trung bình tại quan sát $o_t$ (**Baseline**), còn $Q^\pi(o_t, a_t)$ là giá trị khi chọn hành động cụ thể $a_t$. Nếu $A(o_t, a_t) > 0$, hành động $a_t$ tốt hơn mức trung bình nên gradient sẽ làm **tăng xác suất** $\pi_\theta(a_t \mid o_t)$; ngược lại nếu $A(o_t, a_t) < 0$, xác suất của $a_t$ sẽ bị **giảm xuống**. Việc trừ đi baseline $V^\pi(o_t)$ giúp giảm mạnh phương sai của ước lượng gradient mà không làm thay đổi giá trị kỳ vọng của nó.
- **Kiến trúc Actor-Critic (AC)**: Thay vì chỉ dùng một mạng chính sách, ta duy trì đồng thời hai thành phần:
  - **Actor** $\pi_\theta(a \mid o)$: đưa ra phân phối xác suất hành động.
  - **Critic** $V_\phi(o)$: ước lượng hàm giá trị trạng thái để tính toán hàm lợi thế $\hat{A}_t$, qua đó "phê bình" chất lượng hành động của Actor.

### 3.2. Từ Policy Gradient đến Proximal Policy Optimization (PPO-Clip)

Một nhược điểm nghiêm trọng của Policy Gradient cổ điển là tính nhạy cảm với kích thước bước cập nhật (*step size*): nếu bước cập nhật quá nhỏ, quá trình học diễn ra rất chậm; nếu bước cập nhật quá lớn, chính sách có thể thay đổi đột ngột sang vùng hoạt động kém (**Policy Collapse**), dẫn đến dữ liệu thu thập ở bước sau bị hỏng và mô hình không thể phục hồi.

**Trust Region Policy Optimization (TRPO)** (Schulman et al., 2015) giải quyết vấn đề này bằng cách áp đặt ràng buộc phân kỳ KL (*Kullback–Leibler divergence*) giữa chính sách cũ và mới, nhưng đòi hỏi tính toán ma trận Hessian bậc hai rất tốn kém. **PPO-Clip** (Schulman et al., 2017) đạt được hiệu quả tương đương chỉ bằng tối ưu bậc nhất (*first-order optimization*) thông qua **Clipped Surrogate Objective** (hàm mục tiêu đại diện có cắt cụt).

Đặt tỷ số xác suất (*probability ratio* hay hệ số **Importance Sampling**) giữa chính sách mới $\pi_\theta$ và chính sách cũ $\pi_{\theta_{\text{old}}}$ là:

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)} = \exp\Big(\log \pi_\theta(a_t \mid o_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid o_t)\Big)$$

Hàm mục tiêu của PPO-Clip được định nghĩa (dưới dạng hàm mất mát cần tối thiểu hóa, thêm dấu trừ so với bài toán cực đại hóa):

$$\mathcal{L}^{\text{CLIP}}(\theta) = -\mathbb{E}_t \left[ \min\Big( r_t(\theta)\hat{A}_t,\; \text{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big)\hat{A}_t \Big) \right]$$

với $\epsilon$ là ngưỡng cắt cụt (*clipping parameter*, thường chọn $\epsilon = 0.2$). Cơ chế bảo vệ vùng tin cậy hoạt động theo hai trường hợp:

1. **Khi hành động có lợi ($\hat{A}_t > 0$)**: Mục tiêu muốn tăng $r_t(\theta)$ (tăng xác suất chọn $a_t$). Tuy nhiên, khi $r_t(\theta) > 1 + \epsilon$, thành phần cắt cụt giữ giá trị trần ở $(1 + \epsilon)\hat{A}_t$, làm đạo hàm theo $\theta$ bằng $0$. Do đó, thuật toán không thưởng thêm cho việc thay đổi chính sách quá mức.
2. **Khi hành động bất lợi ($\hat{A}_t < 0$)**: Mục tiêu muốn giảm $r_t(\theta)$ (giảm xác suất chọn $a_t$). Khi $r_t(\theta) < 1 - \epsilon$, hàm $\min$ chọn $(1 - \epsilon)\hat{A}_t$ (vì $\hat{A}_t < 0$, số âm lớn hơn về trị tuyệt đối sẽ nhỏ hơn), làm bão hòa gradient và ngăn không cho xác suất của $a_t$ bị ép về $0$ quá nhanh.

### 3.3. Generalized Advantage Estimation (GAE)

Để tính $\hat{A}_t$ trên một đoạn rollout độ dài $T$, GAE (Schulman et al., 2016) sử dụng công thức truy hồi ngược (*backward recursion*) từ $t = T - 1$ về $0$:

$$\delta_t = r_t + \gamma V_{\phi_{\text{old}}}(o_{t+1}) (1 - d_t) - V_{\phi_{\text{old}}}(o_t)$$

$$\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$$

với điều kiện biên $\hat{A}_T = 0$ và $d_t \in \{0, 1\}$ là cờ kết thúc (*done flag*): nếu tác tử kết thúc tập chơi tại bước $t$ ($d_t = 1$), giá trị tương lai bị ngắt hoàn toàn ($1 - d_t = 0$) để tránh rò rỉ giá trị giữa hai tập chơi liên tiếp.

Từ lợi thế $\hat{A}_t$, giá trị mục tiêu (*value target*) để huấn luyện Critic được suy ra trực tiếp:

$$\hat{R}_t = \hat{A}_t + V_{\phi_{\text{old}}}(o_t)$$

### 3.4. Hàm mất mát tổng hợp và Entropy Regularization

Trong kiến trúc chia sẻ mạng trích xuất đặc trưng (*shared trunk*) giữa Actor và Critic, hàm mất mát tổng hợp của PPO gồm 3 thành phần:

$$\mathcal{L}(\theta, \phi) = \mathcal{L}^{\text{CLIP}}(\theta) + c_{\text{vf}} \mathcal{L}^{\text{VF}}(\phi) - c_{\text{ent}} \mathcal{H}\big(\pi_\theta(\cdot \mid o_t)\big)$$

Trong đó:
- **Value Function Loss** ($\mathcal{L}^{\text{VF}}$): Sai số bình phương trung bình (**Mean Squared Error — MSE**) giữa dự đoán của Critic và giá trị mục tiêu:
  $$\mathcal{L}^{\text{VF}}(\phi) = \mathbb{E}_t \left[ \big(V_\phi(o_t) - \hat{R}_t\big)^2 \right]$$
- **Entropy Bonus** ($\mathcal{H}$): **Shannon Entropy** của phân phối hành động rời rạc:
  $$\mathcal{H}\big(\pi_\theta(\cdot \mid o_t)\big) = -\sum_{a \in \mathcal{A}} \pi_\theta(a \mid o_t) \log \pi_\theta(a \mid o_t)$$
  Kỹ thuật **Entropy Regularization** (điều chuẩn entropy) cộng trừ dấu âm của entropy vào hàm mất mát nhằm khuyến khích phân phối chính sách duy trì độ ngẫu nhiên hợp lý, ngăn ngừa hiện tượng hội tụ sớm vào cực trị địa phương (*premature convergence*) và cân bằng **Exploration–Exploitation** (khám phá và khai thác).
- $c_{\text{vf}} = 0.5$ và $c_{\text{ent}} = 0.01$ là các hệ số trọng số điều chỉnh tương quan độ lớn giữa 3 thành phần mất mát.

### 3.5. Tính không dừng (Non-Stationarity) trong MARL và Lý do IPPO hiệu quả

Trong Dec-POMDP, khi nhiều tác tử cùng cập nhật chính sách $\pi_1, \dots, \pi_N$ đồng thời, phân phối chuyển trạng thái hiệu dụng từ góc nhìn của tác tử $i$:

$$P_i(s' \mid s, a_i) = \sum_{\mathbf{a}_{-i}} P(s' \mid s, a_i, \mathbf{a}_{-i}) \prod_{j \neq i} \pi_j(a_j \mid o_j)$$

thay đổi liên tục theo thời gian huấn luyện. Hiện tượng này gọi là **Non-Stationarity** (tính không dừng), làm vi phạm giả thiết Markov tĩnh của học tăng cường đơn tác tử.

Tuy nhiên, nghiên cứu của de Witt et al. (2020) chỉ ra rằng IPPO vẫn đạt hiệu năng rất cạnh tranh (thậm chí ngang bằng hoặc vượt các phương pháp tập trung phức tạp trên nhiều benchmark) nhờ hai yếu tố then chốt:
1. **Cơ chế cắt cụt của PPO**: Ràng buộc thay đổi chính sách của từng tác tử trong mỗi bước cập nhật là nhỏ, qua đó giữ cho sự dịch chuyển của môi trường đối với các tác tử khác diễn ra chậm rãi và ổn định.
2. **Parameter Sharing**: Việc đồng bộ hóa một mạng chung trên toàn đội giúp giảm độ bất định chiến thuật giữa các đồng đội và khuếch đại số lượng mẫu huấn luyện mỗi iteration (lên tới $81 \times 128 = 10,368$ chuyển trạng thái).

---

## 4. Kiến trúc và Kỹ thuật Cài đặt trong `starter_kit.ipynb`

Phần này phân tích các quyết định thiết kế kỹ thuật quan trọng trong bản cài đặt IPPO tại [`notebooks/starter_kit.ipynb`](../../../notebooks/starter_kit.ipynb).

### 4.1. Kiến trúc mạng `ActorCritic` và cơ chế xuất mô hình `Actor`

Vì quan sát cục bộ $o_i$ là một lưới không gian 2 chiều có cấu trúc ảnh $(13, 13, 7)$, `starter_kit.ipynb` sử dụng kiến trúc **Convolutional Neural Network (CNN)** (mạng nơ-ron tích chập) dùng chung làm bộ trích xuất đặc trưng (`trunk`), sau đó phân nhánh thành hai đầu tuyến tính cho Actor (`pi`) và Critic (`v`):

```text
Input obs: (B, 13, 13, 7)
   │  permute(0, 3, 1, 2)
   ▼
(B, 7, 13, 13)
   │  Conv2d(7 → 32, kernel_size=3, stride=1, padding=0) + ReLU
   ▼
(B, 32, 11, 11)
   │  Conv2d(32 → 32, kernel_size=3, stride=1, padding=0) + ReLU
   ▼
(B, 32, 9, 9)
   │  Flatten() → 32 × 9 × 9 = 2592
   │  Linear(2592 → 256) + ReLU
   ▼
Latent feature z: (B, 256)
   ├──► Actor head (pi):  Linear(256 → 21) [Orthogonal init, gain=0.01] ──► logits (B, 21)
   └──► Critic head (v):  Linear(256 → 1)                               ──► value  (B,)
```

**Các chi tiết cài đặt đáng chú ý**:
- **Orthogonal Initialization với hệ số nhỏ (`gain = 0.01`) cho lớp `pi`**: Đảm bảo các *logits* ban đầu rất gần $0$, khiến phân phối `Categorical(logits=logits)` lúc mới khởi tạo gần như đồng đều (*uniform*) trên cả 21 hành động. Điều này tối đa hóa khả năng khám phá ở giai đoạn đầu huấn luyện.
- **Tách biệt triển khai (`export_actor`)**: Khi xuất chính sách ra định dạng **TorchScript** (`torch.jit.trace`), lớp bọc `Actor` chỉ giữ lại `trunk` và `pi`, loại bỏ hoàn toàn đầu Critic `v`. Điều này đảm bảo đúng nguyên tắc thực thi phi tập trung nhẹ và thống nhất giao diện `obs (N, 13, 13, 7) -> logits (N, 21)`.

### 4.2. Potential-Based Reward Shaping (PBRS)

Trong `battle_zones`, khi huấn luyện chống lại đối thủ ngẫu nhiên (*random policy*), phần thưởng mặc định gặp hai bẫy kinh điển:
1. **Bẫy tự sát (*Suicide Loophole*)**: Với `step_reward = -0.005` và `dead_penalty = -0.1`, sống sót hết 500 bước chịu phạt tổng cộng $-2.5$, tệ hơn nhiều so với việc chết sớm ($-0.1$). Tác tử sẽ học cách lao vào để bị tiêu diệt nhanh nhất có thể.
2. **Bẫy phần thưởng thưa (*Sparse Reward Idling*)**: Nếu bỏ phạt theo bước (`step_reward = 0`), tín hiệu hạ gục đối thủ quá thưa thớt ở giai đoạn đầu khiến tác tử có xu hướng đứng yên không giao tranh.

Để khắc phục mà **không làm biến đổi chính sách tối ưu** của bài toán gốc, `starter_kit.ipynb` áp dụng **Potential-Based Reward Shaping (PBRS)** (Ng et al., 1999). Định lý PBRS chứng minh rằng nếu ta cộng thêm hàm phần thưởng định hình có dạng:

$$F(o_t, o_{t+1}) = c \cdot \Big( \gamma \Phi(o_{t+1}) - \Phi(o_t) \Big)$$

thì tập các chính sách tối ưu của MDP mới hoàn toàn **bất biến** (*policy invariance*) so với MDP ban đầu. Trong `starter_kit.ipynb`:
- Cấu hình phần thưởng huấn luyện: `step_reward = 0.0`, `dead_penalty = -1.0`, `attack_penalty = -0.02`.
- Hàm thế năng (*potential function*) $\Phi(o)$ được chọn là **số lượng kẻ địch nhìn thấy trong khung quan sát $13 \times 13$** (tổng kênh thứ 3 `enemy`):
  $$\Phi(o) = \sum_{y=0}^{12} \sum_{x=0}^{12} o[y, x, 3]$$
  với quy ước $\Phi(o_{t+1}) = 0$ nếu tác tử bị tiêu diệt (`term == True`) và hệ số $c = 0.05$ (`approach_coef`).
- **Tác dụng**: Tạo tín hiệu dẫn hướng dày đặc (*dense reward*) khuyến khích các tác tử di chuyển tiến lại gần vùng có kẻ địch thay vì đứng yên. Việc đánh giá kết quả cuối cùng hoàn toàn không dùng phần thưởng định hình mà chỉ xét tỷ lệ thắng/thua và chỉ số hạ gục/hy sinh (*win/draw/loss*, *kill/death*).

### 4.3. Phân biệt Termination và Truncation (Time-Limit Bootstrapping)

Một lỗi phổ biến khi cài đặt RL là đồng nhất hai loại kết thúc tập chơi:
- **Termination (`term = True`)**: Trạng thái kết thúc thực sự theo luật môi trường (ví dụ: tác tử hết HP và bị tiêu diệt). Giá trị trạng thái kế tiếp thực sự bằng $0$.
- **Truncation (`trunc = True`, `term = False`)**: Tập chơi bị ngắt nhân tạo do chạm giới hạn bước tối đa (`max_cycles = 500`), trong khi tác tử vẫn còn sống và lẽ ra vẫn tiếp tục nhận phần thưởng nếu trận đấu chưa dừng.

Nếu gán $V(o_T) = 0$ khi bị truncation, bài toán trở nên phụ thuộc thời gian ẩn (*time-aware*) và làm sai lệch hàm giá trị Critic. Do đó, `starter_kit.ipynb` xử lý theo kỹ thuật **Partial-Episode Bootstrapping** (Pardo et al., 2018):

```python
tr = [i for i, n in enumerate(R) if trunc.get(n, False) and not term.get(n, False)]
if tr:
    with torch.no_grad():
        _, v_last = ac(torch.as_tensor(np.stack([obs[R[i]] for i in tr]), device=DEVICE))
    r[tr] += cfg["gamma"] * v_last.cpu().numpy()
```

Sau khi cộng bù $\gamma V_\phi(o_T)$ vào $r_t$, cờ `buf_done[t]` vẫn được đặt là `1.0` để ngắt đệ quy GAE sang tập chơi mới tiếp theo.

### 4.4. Xử lý tác tử bị tiêu diệt bằng Alive Masking (`buf_mask`)

Trong một trận đấu 81 vs 81, số lượng tác tử còn sống giảm dần theo thời gian. Để tận dụng tối đa tính toán song song trên GPU với các tensor kích thước cố định `(T, N)`, bộ cài đặt sử dụng hàm `stack_obs` tạo ra một mặt nạ nhị phân (*alive mask*) $m_{i,t} \in \{0, 1\}$:
- Khi tác tử $i$ đã bị tiêu diệt ($m_{i,t} = 0$), dữ liệu tại vị trí $(t, i)$ được điền $0$.
- Trong vòng lặp GAE, biến tích lũy `last` được nhân với `buf_mask[t]` để các bước đã chết không truyền sai số lợi thế.
- Trước khi cập nhật PPO, toàn bộ dữ liệu hợp lệ được lọc qua mặt nạ `valid = buf_mask.flatten() > 0`, đảm bảo **Advantage Normalization** (chuẩn hóa lợi thế) và gradient chỉ tính trên các chuyển trạng thái thực sự của tác tử còn sống:

$$\tilde{A}_k = \frac{\hat{A}_k - \mu_{\hat{A}}}{\sigma_{\hat{A}} + 10^{-8}}$$

### 4.5. Ổn định tối ưu hóa với Gradient Clipping

Để tránh hiện tượng bùng nổ gradient (*exploding gradients*) trong quá trình huấn luyện mạng nơ-ron sâu trên dữ liệu RL vốn có nhiễu cao, `starter_kit.ipynb` sử dụng **Adam Optimizer** (`lr = 3e-4`, `eps = 1e-5`) kết hợp **Global Gradient Norm Clipping** (`max_grad_norm = 0.5`), cắt chuẩn $L_2$ của vector gradient toàn mạng trước mỗi bước `opt.step()`.

---

## 5. Quy trình thuật toán và Mã giả

### 5.1. Sơ đồ luồng thực thi IPPO

```mermaid
flowchart TD
    A["Khởi tạo ActorCritic(θ, φ) & Env battle_zones"] --> B["Pha 1: Rollout (T = 128 bước, Decentralized Execution)"]
    B --> C["Lấy mẫu hành động a_i ~ π_θ(·|o_i) và ước lượng V_φ(o_i)"]
    C --> D["Thực thi env.step(actions) đồng thời cho cả hai đội"]
    D --> E["Tính PBRS reward shaping & Bootstrap γ·V(o_T) nếu Truncated"]
    E --> F["Lưu (o, a, log π, V, r, done, mask) vào Rollout Buffer"]
    F --> G{"Đủ T bước?"}
    G -- "Chưa" --> C
    G -- "Đủ" --> H["Pha 2: Tính GAE & Return mục tiêu theo từng tác tử"]
    H --> I["Lọc mẫu hợp lệ (mask > 0) & Chuẩn hóa Advantage"]
    I --> J["Pha 3: Cập nhật PPO (K = 4 epochs, Minibatch = 4096)"]
    J --> K["Tính L = L_CLIP + c_vf·L_VF - c_ent·H, Clip Grad Norm & Adam Step"]
    K --> L{"Hết ngân sách thời gian?"}
    L -- "Chưa (Xóa buffer)" --> B
    L -- "Hết" --> M["Xuất Actor (trunk + pi) sang TorchScript để đánh giá"]
```

### 5.2. Mã giả thuật toán (Pseudocode)

Thuật toán dưới đây mô tả chính xác quy trình của hàm `train_ippo` trong `starter_kit.ipynb`:

---

**Algorithm 1: Independent Proximal Policy Optimization (IPPO) với Parameter Sharing**

1. **Khởi tạo**: Mạng dùng chung Actor-Critic với tham số $\theta, \phi$; bộ tối ưu Adam; bộ đệm rollout kích thước $T \times N$; khởi tạo môi trường $o^{(0)}, m^{(0)} \leftarrow \text{env.reset}()$.
2. **Lặp** cho đến khi hết ngân sách thời gian huấn luyện:
   1. **// Pha 1: Thu thập dữ liệu (Rollout — Decentralized Execution)**
   2. **Với** $t = 0, 1, \dots, T - 1$:
      - Với mọi tác tử $i \in \{1, \dots, N\}$ còn sống ($m_{i,t} = 1$):
        - Tính phân phối $\pi_{\theta_{\text{old}}}(\cdot \mid o_{i,t})$ và giá trị $V_{\phi_{\text{old}}}(o_{i,t})$ (không tính gradient).
        - Lấy mẫu hành động $a_{i,t} \sim \pi_{\theta_{\text{old}}}(\cdot \mid o_{i,t})$ và lưu $\log \pi_{\theta_{\text{old}}}(a_{i,t} \mid o_{i,t})$.
      - Lấy hành động của đội đối thủ (Blue) từ `opponent.act`.
      - Thực thi đồng thời bước môi trường: $o', r, \text{term}, \text{trunc} \leftarrow \text{env.step}(\mathbf{a})$.
      - Áp dụng **PBRS**: $r_{i,t} \leftarrow r_{i,t} + c \cdot (\gamma \Phi(o'_{i}) - \Phi(o_{i,t}))$.
      - Nếu tác tử $i$ bị cắt thời gian ($\text{trunc}_i = \text{True}$ và $\text{term}_i = \text{False}$):
        - Bootstrap giá trị biên: $r_{i,t} \leftarrow r_{i,t} + \gamma V_{\phi_{\text{old}}}(o'_i)$.
      - Lưu chuyển trạng thái vào buffer kèm mặt nạ $m_{i,t}$ và cờ $d_{i,t} = \mathbb{I}(\text{term}_i \lor \text{trunc}_i)$.
      - Nếu toàn bộ tập chơi kết thúc (`not env.agents`): ghi nhận thống kê và gọi `env.reset()`.
   3. **// Pha 2: Ước lượng lợi thế (GAE per agent)**
   4. Tính giá trị bootstrap tại biên rollout: $V_{\text{next}} \leftarrow V_{\phi_{\text{old}}}(o^{(T)}) \odot m^{(T)}$.
   5. Khởi tạo $\hat{A}_{\text{last}} \leftarrow \mathbf{0} \in \mathbb{R}^N$.
   6. **Với** $t = T - 1$ giảm dần về $0$:
      - $V' \leftarrow V_{\text{next}}$ nếu $t = T - 1$, ngược lại $V' \leftarrow V_{\phi_{\text{old}}}(o^{(t+1)})$.
      - $\delta_t \leftarrow r_t + \gamma V' \odot (1 - d_t) - V_{\phi_{\text{old}}}(o^{(t)})$.
      - $\hat{A}_{\text{last}} \leftarrow \big(\delta_t + \gamma \lambda (1 - d_t) \odot \hat{A}_{\text{last}}\big) \odot m_t$.
      - Gán $\hat{A}_t \leftarrow \hat{A}_{\text{last}}$ và $\hat{R}_t \leftarrow \hat{A}_t + V_{\phi_{\text{old}}}(o^{(t)})$.
   7. **// Pha 3: Tối ưu hóa chính sách (Centralized PPO Update)**
   8. Lọc tập dữ liệu hợp lệ $\mathcal{D} = \{(o_k, a_k, \log \pi_{\text{old}, k}, \hat{A}_k, \hat{R}_k) \mid m_k = 1\}$.
   9. Chuẩn hóa lợi thế trên toàn tập $\mathcal{D}$: $\tilde{A}_k \leftarrow \frac{\hat{A}_k - \text{mean}(\hat{A})}{\text{std}(\hat{A}) + 10^{-8}}$.
   10. **Với** $\text{epoch} = 1, \dots, K$:
       - Xáo trộn ngẫu nhiên chỉ số dữ liệu trong $\mathcal{D}$ và chia thành các **Minibatch** kích thước $M$.
       - **Với mỗi** minibatch $\mathcal{B} \subset \mathcal{D}$:
         - Tính $r_k(\theta) = \exp\big(\log \pi_\theta(a_k \mid o_k) - \log \pi_{\text{old}, k}\big)$.
         - Tính $\mathcal{L}^{\text{CLIP}}$, $\mathcal{L}^{\text{VF}}$, và $\mathcal{H}(\pi_\theta)$.
         - Tính mất mát tổng $\mathcal{L} = \mathcal{L}^{\text{CLIP}} + c_{\text{vf}}\mathcal{L}^{\text{VF}} - c_{\text{ent}}\mathcal{H}$.
         - Lan truyền ngược, cắt chuẩn gradient (`max_grad_norm`) và cập nhật $(\theta, \phi)$ bằng Adam.
   11. Hủy bộ đệm rollout hiện tại và chuyển sang vòng lặp tiếp theo.
3. **Đầu ra**: Mô hình `Actor` $(\text{trunk}, \text{pi})$ đã huấn luyện.

---

## 6. Bảng siêu tham số và Ý nghĩa thực nghiệm

Bảng dưới đây liệt kê toàn bộ siêu tham số (`CFG`) trong `starter_kit.ipynb` cùng vai trò của chúng đối với tính ổn định và tốc độ hội tụ:

| Tham số trong code | Ký hiệu | Giá trị | Vai trò & Tác động thực nghiệm |
| :--- | :---: | :---: | :--- |
| `rollout_len` | $T$ | `128` | Độ dài quỹ đạo thu thập mỗi iteration. Tổng số mẫu thô là $128 \times 81 = 10,368$. |
| `gamma` | $\gamma$ | `0.99` | Hệ số chiết khấu; giá trị gần 1 giúp tác tử coi trọng mục tiêu dài hạn (hạ địch, sống sót). |
| `gae_lambda` | $\lambda$ | `0.95` | Hệ số GAE cân bằng giữa TD ($\lambda=0$) và MC ($\lambda=1$). |
| `lr` | $\alpha$ | `3e-4` | Tốc độ học (*learning rate*) của bộ tối ưu Adam (`eps = 1e-5`). |
| `epochs` | $K$ | `4` | Số lần duyệt qua dữ liệu rollout mỗi iteration. Quá lớn dễ gây *overfitting* và phá vỡ giả thiết on-policy. |
| `minibatch` | $M$ | `4096` | Kích thước lô nhỏ cho mỗi bước cập nhật gradient (~2–3 minibatches mỗi epoch). |
| `clip` | $\epsilon$ | `0.2` | Ngưỡng cắt cụt tỷ số $r_t(\theta) \in [0.8, 1.2]$ nhằm đảm bảo vùng tin cậy. |
| `vf_coef` | $c_{\text{vf}}$ | `0.5` | Trọng số của hàm mất mát Critic trong tổng mất mát (cần thiết khi chia sẻ `trunk`). |
| `ent_coef` | $c_{\text{ent}}$ | `0.01` | Trọng số điều chuẩn entropy duy trì mức độ khám phá hành động. |
| `max_grad_norm` | — | `0.5` | Ngưỡng cắt chuẩn $L_2$ của gradient chống bùng nổ đạo hàm. |
| `approach_coef` | $c$ | `0.05` | Hệ số khuếch đại phần thưởng định hình PBRS dựa trên số kẻ địch quan sát được. |

---

## 7. Hạn chế của IPPO và Hướng mở rộng

Mặc dù IPPO là một đường cơ sở (*baseline*) mạnh, gọn nhẹ và dễ triển khai, thuật toán vẫn tồn tại những giới hạn lý thuyết quan trọng trong môi trường MARL quy mô lớn:

1. **Hạn chế về thông tin của Local Critic**: Critic $V_\phi(o_i)$ chỉ quan sát được vùng cục bộ $13 \times 13$, do đó không biết được bức tranh toàn cục của trận đấu (tương quan quân số hai đội, vị trí các vùng hồi máu trên toàn bản đồ). Điều này làm tăng phương sai khi ước lượng giá trị trạng thái.
   - *Hướng khắc phục*: Nâng cấp sang **Multi-Agent PPO (MAPPO)** (Yu et al., 2022) bằng cách thay thế Critic cục bộ bằng **Centralized Critic** $V_\phi(s)$ nhận trạng thái toàn cục `env.state()` kích thước $(45, 45, 7)$ trong quá trình huấn luyện, trong khi vẫn giữ Actor cục bộ $\pi_\theta(a_i \mid o_i)$ khi thực thi.
2. **Hiệu quả mẫu (Sample Efficiency) thấp**: Do mang bản chất On-policy, IPPO phải loại bỏ dữ liệu ngay sau khi cập nhật. Trong các kịch bản đối thủ thông minh hơn, việc kết hợp với **Self-Play** (tự đấu với các phiên bản chính sách trước đó của chính mình) thường cần thiết để tránh quá khớp (*overfitting*) với một đối thủ cố định.
3. **Thiếu cơ chế phân bổ công trạng tập thể (*Credit Assignment*)**: Khi phần thưởng mang tính hợp tác đội nhóm, học độc lập khó phân tách đóng góp của từng cá nhân. Các thuật toán phân rã giá trị (*Value Decomposition*) như **Value-Decomposition Networks (VDN)** hoặc **QMIX** giải quyết vấn đề này bằng cách học hàm giá trị chung $Q_{\text{tot}}(s, \mathbf{a})$ từ các hàm giá trị cá nhân $Q_i(o_i, a_i)$.

---

## 8. Tài liệu tham khảo

1. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. **Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015).** *Trust Region Policy Optimization (TRPO).* International Conference on Machine Learning (ICML).
3. **Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016).** *High-Dimensional Continuous Control Using Generalized Advantage Estimation (GAE).* International Conference on Learning Representations (ICLR).
4. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms (PPO).* arXiv preprint arXiv:1707.06347.
5. **de Witt, C. S., Gupta, T., Makoviichuk, D., Makoviychuk, V., Torr, P. H., Sun, M., & Whiteson, S. (2020).** *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* arXiv preprint arXiv:2011.09533.
6. **Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., & Wu, Y. (2022).** *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO).* Advances in Neural Information Processing Systems (NeurIPS).
7. **Ng, A. Y., Harada, D., & Russell, S. (1999).** *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping.* International Conference on Machine Learning (ICML).
8. **Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018).** *Time Limits in Reinforcement Learning.* International Conference on Machine Learning (ICML).
