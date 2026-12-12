# MAPPO BattleZones — Revised Architecture Specification

**Phiên bản:** 1.1
**Trạng thái:** Kiến trúc chính đã thống nhất; các hệ số loss và chi tiết triển khai cần được xác nhận bằng profiling/ablation.
**Phạm vi:** Đặc tả môi trường, input contract, Actor, dual Critic, Action Mask và Auxiliary objectives cho MAPPO.

---

## 1. Mục tiêu thiết kế

Kiến trúc cần đồng thời đáp ứng các mục tiêu sau:

- Huấn luyện MAPPO với bốn environment chạy song song trên Kaggle, phần cứng mục tiêu là 2 GPU NVIDIA T4.
- Hướng tới throughput lớn hơn 50 environment transitions/giây; khi benchmark phải ghi riêng cả aggregate environment steps/sec và vector steps/sec.
- Actor khai thác được thông tin không gian ở hai mức: thông tin gần phục vụ hành động tức thời và thông tin xa phục vụ định hướng chiến thuật.
- Actor phân biệt được action có hiệu lực và action không có hiệu lực, hạn chế việc phân phối xác suất vào các action bị môi trường từ chối hoặc không tạo ra hiệu quả dự kiến.
- Critic khai thác global state và local observation theo hai mục tiêu định giá riêng.
- Giữ Actor stateless, không sử dụng temporal memory hoặc agent identity/position không được môi trường cung cấp.
- Có thể export Actor và validity predictor mà không cần export Critic hoặc training-only components.

## 2. Tính chất môi trường và ràng buộc của agent

### 2.1. Observation của agent

Mỗi agent nhận local observation:

$$
O_t \in \mathbb{R}^{13\times13\times7}
$$

Observation được căn giữa tại agent. Bảy channel mô tả các thông tin không gian của battlefield, gồm obstacle, friendly presence/HP, enemy presence/HP và hai loại zone.

Field of view có dạng hình thoi theo Manhattan distance. Những ô ngoài vùng quan sát được điền zero. Do đó, zero có thể biểu diễn cả ô trống đã quan sát lẫn ô chưa quan sát. Actor phải được cung cấp visibility mask để phân biệt hai trường hợp.

### 2.2. Actor stateless

Môi trường không cho phép Actor duy trì memory qua các timestep. Vì vậy, policy có dạng:

$$
\pi(a_t\mid o_t)
$$

Actor không sử dụng GRU/LSTM hidden state truyền từ timestep trước, không lưu lịch sử vị trí enemy và không duy trì recurrent state xuyên thời gian.

Điều này **không** cấm spatial diffusion/recurrent update bên trong một lần forward. Các bước:

$$
H^{k+1}=D(H^k)
$$

là xử lý lặp trên chiều không gian trong cùng một inference, không phải temporal memory.

Hệ quả: khi enemy hoàn toàn khuất khỏi observation, Actor không thể nhớ vị trí enemy được phát hiện trước đó. Actor chỉ có thể suy luận từ observation hiện tại và các cấu trúc không gian còn nhìn thấy. Nếu hai trạng thái toàn cục khác nhau tạo ra cùng local observation, một policy stateless không thể phân biệt hai trạng thái đó nếu không có thêm tín hiệu đầu vào.

### 2.3. Không có agent identity hoặc agent-position binding

Môi trường áp dụng face-blinding: Actor/Critic không được cung cấp ID để phân biệt từng agent. Actor cũng không có absolute position hoặc local-to-global coordinate transform đáng tin cậy.

Vì vậy:

- Actor dùng chung parameter cho các agent và chỉ nhận observation cục bộ của agent đang hành động.
- Observation Critic dùng chung một mạng cho từng agent, không thêm agent ID.
- Không giả định Critic có thể ghép chính xác observation của một agent với một vị trí cụ thể trong global state.
- Không bổ sung agent-position embedding hoặc agent identity embedding khi các tín hiệu này không thuộc input contract.

### 2.4. Parallel action resolution

Môi trường xử lý hành động theo cơ chế parallel. Theo quy tắc đã nêu:

1. Attack được giải quyết trước movement.
2. Attack có thể đánh trúng hoặc đánh trượt.
3. Movement có thể thành công hoặc bị chặn bởi bất kỳ phe/đơn vị nào.

Vì vậy, mỗi candidate action phải giữ được identity riêng trong toàn bộ pipeline. Identity được biểu diễn bằng hai dạng action embedding được mô tả ở phần Actor: spatial action map $5\times5$ và vector embedding riêng. Nếu movement và attack cùng tham chiếu một tọa độ, hai candidate vẫn được phân biệt bởi vector embedding riêng, không cần bổ sung thủ công các trường action-type hoặc offset vào scorer.

Action-conditioned scoring phải lấy vị trí tác động tương ứng với action: target theo trạng thái trước movement đối với attack, và destination đối với movement.

### 2.5. Action space

Action space có 21 discrete actions:

- 13 movement actions, bao gồm stay.
- 8 attack actions.

Các tọa độ tương đối của action nằm trong lưới trung tâm $5\times5$. Action mapping phải được định nghĩa cố định và dùng nhất quán trong Actor, ActionMask, validity predictor và inference wrapper.

### 2.6. Global state

Trong centralized training, environment cung cấp raw global state:

$$
S_{raw}\in\mathbb{R}^{45\times45\times7}
$$

State mô tả phân bố không gian của hai đội, HP, obstacle và zone. Actor không được nhận global state; global state chỉ dùng trong Critic.

Preprocessor của Critic chuyển state về schema 9 channel. Bảy channel gốc được bổ sung hai channel max-pool HP. Ý nghĩa chính xác và thứ tự của cả chín channel phải được cố định trong một input contract duy nhất.

Downsampling phải nhận thức ngữ nghĩa channel: mean/density phù hợp với một số channel phân bố hoặc tài nguyên tĩnh; HP cần giữ thêm hai thống kê max-pool đã định nghĩa. Không dùng một phép mean pooling chung cho tất cả channel nếu nó làm mất ý nghĩa dữ liệu.

Hai resolution được sử dụng trong thiết kế dual-scale:

$$
S_{15}\in\mathbb{R}^{9\times15\times15},\qquad
S_9\in\mathbb{R}^{9\times9\times9}
$$

Trong đó $45\to15$ tương ứng vùng gộp $3\times3$, và $45\to9$ tương ứng vùng gộp $5\times5$. Nhánh $15\times15$ là resolution chính; nhánh $9\times9$ là thông tin coarse bổ sung. Nếu profiling cho thấy chi phí không tương xứng, có thể ablate nhánh 9×9 mà không thay đổi định nghĩa của state critic.

---

## 3. Kiến trúc Actor

### 3.1. Tổng quan

Actor gồm hai spatial observation streams, một tập **21 spatial action embeddings**, spatial fusion, một base policy head và một action-conditioned correction head. Mỗi candidate action có hai dạng embedding: một spatial map $5\times5$ được đưa vào spatial fusion cùng Nearby/Insight; và một vector embedding riêng được sử dụng trong action-conditioned scorer.

$$
(O_{nearby},O_{insight},M,C), A_{sp}^{1:21}
\longrightarrow F
\longrightarrow
\begin{cases}
\text{Base policy} \\
\text{Action-conditioned scorer}(F,E_{vec}^{1:21})
\end{cases}
\longrightarrow \ell^{final}
$$

Actor không nhận global state, agent identity, agent absolute position hoặc temporal hidden state.

### 3.2. Visibility mask

Định nghĩa:

$$
M\in\{0,1\}^{1\times13\times13}
$$

với $M(i,j)=1$ nếu ô thực sự được quan sát và 0 nếu ô nằm ngoài field of view.

Input cho Insight encoder:

$$
X_I=\operatorname{Concat}(O\odot M,M)
$$

Do đó, stem có 8 input channels nếu observation gốc có 7 channels.

Visibility mask biểu diễn **nguồn gốc thông tin**. Nó không tự thân biểu diễn độ tin cậy của suy luận latent.

### 3.3. Confidence map và spatial diffusion của Insight

Confidence map biểu diễn mức độ trực tiếp/gián tiếp của bằng chứng trong latent spatial reasoning.

Khởi tạo:

$$
C^0=M
$$

Nếu các ô trong diamond đều được quan sát với độ tin cậy cảm biến như nhau, toàn bộ các ô nhìn thấy có confidence bằng 1; không tự động hạ confidence ở rìa chỉ vì chúng xa tâm. Các ô khuất có confidence bằng 0.

Confidence được lan truyền vào vùng chưa quan sát, đồng thời giữ confidence của vùng quan sát:

$$
C^{k+1}=M+(1-M)\odot
\min\left(1,\rho\operatorname{Agg}(C^k)\right)
$$

với $0<\rho<1$, và $\operatorname{Agg}$ là phép tổng hợp từ lân cận. Có thể dùng confidence để điều tiết message passing:

$$
Q^k(i,j)=\sum_{\delta\in N_8}
\alpha^k(i,j,\delta)
C^k(i+\delta)
W_\delta H^k(i+\delta)
$$

Sau đó dùng gated update để kết hợp message với latent feature hiện tại.

Spatial diffusion có thể dùng tám hướng lân cận với directional weights/gates không đồng nhất. Nó cho phép lan truyền bằng chứng và hình thành latent inference về hướng có nguy cơ hoặc enemy concentration. Tuy nhiên, diffusion **không khôi phục sự thật chưa quan sát được**; vùng khuất vẫn là suy luận, không phải dữ liệu quan sát mới.

Khởi điểm triển khai nên dùng $K=1$ hoặc $K=2$ diffusion steps. $K=4$ chỉ nên đưa vào sau ablation và profiling vì recurrent spatial updates làm tăng chi phí forward/backward và activation memory. Đây là recurrence trong một lần forward, không phải memory xuyên timestep.

Sau spatial reasoning, Insight feature map được downsample từ $13\times13$ về $5\times5$:

$$
H_I\in\mathbb{R}^{32\times5\times5}
$$

### 3.4. Nearby branch

Nearby là crop chính xác vùng trung tâm $5\times5$ của observation gốc:

$$
O_N=O[:,4:9,4:9]
$$

Có thể đưa local visibility mask tương ứng vào Nearby encoder nếu cần phân biệt empty và unobserved trong crop. Nearby encoder giữ thông tin cận chiến và tọa độ thực tế của vùng ảnh hưởng action.

Đầu ra:

$$
H_N=E_N(O_N)\in\mathbb{R}^{32\times5\times5}
$$

### 3.5. Hai dạng action embedding và spatial fusion

Mỗi candidate action $a\in\{1,\ldots,21\}$ được biểu diễn bằng **hai dạng embedding bổ sung cho nhau**. Không cần tạo thêm các trường action-type hoặc offset thủ công cho action-conditioned scorer.

**Spatial action embedding.** Mỗi action có một map cố định trên lưới $5\times5$:

$$
A_{sp}\in\{0,1\}^{21\times5\times5}
$$

Map của action $a$ đánh dấu vị trí tương đối mà action đó tác động tới. Thông thường mỗi map có một vị trí được kích hoạt tại tọa độ destination/target tương ứng. Các action khác nhau có thể có spatial maps giống nhau nếu chúng cùng tác động vào một tọa độ; sự khác biệt về identity được giữ bởi vector embedding bên dưới. Spatial maps là action-geometry priors cố định, không phải validity labels và không thay thế ActionMask. Vì chúng không đổi theo observation, có thể lưu $A_{sp}$ như một model buffer cố định rồi broadcast theo batch, không cần học 21 maps này như parameter.

**Vector action embedding.** Mỗi action có một vector embedding riêng được học trong quá trình training:

$$
E_{vec}\in\mathbb{R}^{21\times d_a},\qquad e_a=E_{vec}[a]
$$

Mỗi hàng tương ứng một candidate action. Vector embedding mang identity riêng của action vào scorer; không cần nối thêm một vector action-type hoặc offset do người thiết kế định nghĩa.

Nearby và Insight được concatenate cùng toàn bộ 21 spatial action maps trước spatial fusion:

$$
X_{fusion}=\operatorname{Concat}(H_N,H_I,A_{sp})
$$

Với hai observation streams có 32 channels mỗi stream:

$$
X_{fusion}\in\mathbb{R}^{85\times5\times5}
$$

Fusion CNN xử lý đồng thời environmental features và hình học của toàn bộ candidate action set:

$$
F=\operatorname{FusionConv}(X_{fusion})\in\mathbb{R}^{64\times5\times5}
$$

Vì vậy, spatial fusion không chỉ kết hợp Nearby và Insight; nó còn được cung cấp đồng thời cả 21 action maps để học cách căn chỉnh đặc trưng battlefield với các vị trí mà candidate actions sẽ tác động. Đây là biểu diễn chung cho toàn bộ action set, chưa phải kết luận action nào hợp lệ hoặc tốt nhất. Nearby và Insight dùng chung quy ước tâm và hướng tương đối, nhưng không nhất thiết cùng tỷ lệ vật lý trên từng pixel. Nearby mô tả spatial detail cự ly gần; Insight là directional/multi-scale context được nén từ field of view rộng hơn.

### 3.6. Base policy head

Flatten fused spatial tensor:

$$
z=\operatorname{MLP}(\operatorname{Flatten}(F))
$$

Base policy tạo 21 logits:

$$
\ell^{base}=W_pz+b_p\in\mathbb{R}^{21}
$$

Base policy đã nhìn thấy toàn bộ Nearby, Insight và 21 spatial action maps thông qua fused tensor. Nó học preference tổng thể cho từng candidate từ representation chung này.

### 3.7. Action-conditioned scorer

Action-conditioned scorer là nhánh bổ sung, không thay thế base policy head. Nó đánh giá riêng từng candidate action dựa trên feature hiện tại, feature tại vị trí tác động và vector embedding riêng của action đó.

Với mỗi action $a$, lấy vị trí trung tâm và vị trí tác động trong lưới $5\times5$:

$$
p_0=(2,2),\qquad p_a=(x_a,y_a)
$$

Từ fused tensor $F$, lấy feature tại vị trí hiện tại và vị trí tác động:

$$
f_0=F[:,:,2,2],\qquad f_a=F[:,:,y_a,x_a]
$$

Có thể bổ sung neighborhood feature $n_a$ bằng pooling/crop quanh vị trí tác động để giữ thông tin obstacle, unit blocking và cấu trúc lân cận. Vector embedding tương ứng với action đang được đánh giá là:

$$
e_a=E_{vec}[a]
$$

Action-conditioned representation:

$$
c_a=\operatorname{MLP}([f_0,f_a,n_a,e_a])
$$

Trong đó $n_a$ có thể được bỏ ở cấu hình nhẹ ban đầu nếu feature $f_a$ sau các lớp convolution đã chứa đủ ngữ cảnh lân cận. Không bổ sung action-type embedding hoặc offset embedding riêng; action identity được cung cấp bởi vector embedding $e_a$, còn tọa độ tác động được cung cấp bởi spatial action map và phép gather tại $p_a$.

Một dạng compatibility score giữa global policy context và action-conditioned representation là

$$
q_a=
\frac{(W_qz)^T(W_kc_a)}
{\sqrt{d_q}}
$$

Có thể hiểu đây là phép tương tác nhân giữa hai projection, sau đó tổng hợp thành một scalar correction cho candidate action. Logit cuối cùng:

$$
\boxed{\ell_a^{final}=\ell_a^{base}+\lambda q_a}
$$

Base policy đánh giá candidate trong toàn bộ spatial context; action-conditioned scorer kiểm tra mức tương thích riêng của candidate đó với feature tại vị trí hiện tại và vị trí tác động. Hai nhánh bổ sung cho nhau: base path không bị giới hạn ở một vài pixel được gather, còn scorer vẫn kiểm tra tác động cục bộ của từng action.

### 3.8. Actor output và inference contract

Actor tạo raw policy logits:

$$
\ell^{raw}\in\mathbb{R}^{21}
$$

Sau đó ActionMask được áp dụng trước sampling. Actor stateless: mỗi lần inference chỉ nhận observation hiện tại và trả policy outputs; không có hidden state đầu vào/đầu ra.

---

## 4. Dual Critic

### 4.1. Nguyên tắc

Sử dụng hai Critic độc lập, encoder và value head riêng, không ép hai nguồn thông tin vào cùng một scalar head:

- State Critic: chỉ nhận global state và dự đoán team-level value.
- Observation Critic: chỉ nhận local observation và dự đoán observation-conditioned/individual value.

Không bổ sung agent ID hoặc absolute position. Không giả định có thể ánh xạ chính xác một local observation vào tọa độ của global state.

### 4.2. State Critic

Input là hai state resolutions theo schema 9 channel:

$$
S_{15}\in\mathbb{R}^{9\times15\times15},\qquad
S_9\in\mathbb{R}^{9\times9\times9}
$$

Hai resolution được encode riêng:

$$
F_{15}=E_{15}(S_{15}),\qquad F_9=E_9(S_9)
$$

Sau đó late fusion ở vector level:

$$
V_s(s)=f_s([\operatorname{Pool}(F_{15}),
\operatorname{Pool}(F_9)])
$$

Có thể dùng flatten thay pooling nếu profiling và số chiều cho phép. Không resize hai state grids rồi mặc định pixel index tương ứng là cùng vùng địa lý.

State Critic định giá global battlefield, gồm bố cục lực lượng, phân bố tài nguyên, mức tập trung/phân tán, vùng chiến thuật và tình trạng hai đội. Nó có thể học rằng hai đội bị kéo xa nhau là trạng thái có giá trị thấp nếu team reward/return phản ánh đúng mục tiêu hunting and killing.

State Critic không phát lệnh hướng di chuyển. Ảnh hưởng của nó tới Actor đi qua advantage/policy gradient và reward design.

### 4.3. Observation Critic

Observation Critic dùng cả Nearby và Insight, tách hai streams rồi fusion:

$$
H_N^o=E_N^o(O_{nearby})
$$

$$
H_I^o=E_I^o(O_{insight},M,C)
$$

$$
V_o(o_i)=f_o([H_N^o,H_I^o])
$$

Nó dùng cùng nguyên tắc biểu diễn spatial multi-scale với Actor nhưng không cần policy head/action scorer. Có thể dùng encoder weights riêng để tránh phụ thuộc gradient giữa actor và critic. Một Observation Critic dùng chung được áp dụng cho mọi agent; không có agent ID.

Không chỉ dùng Nearby vì sẽ bỏ mất hướng và enemy concentration ở xa. Không chỉ dùng Insight vì sẽ mất chi tiết cần thiết cho immediate action và combat.

### 4.4. Target và critic losses

Mặc định phân vai target:

$$
V_s(s_t)\rightarrow G_t^{team}
$$

$$
V_o(o_t^i)\rightarrow G_{t,i}^{ind}
$$

Trong đó:

- $G^{team}$ là return tương ứng với team reward.
- $G^{ind}$ là return tương ứng với per-agent reward/objective được chọn trong trainer. Nếu trainer sử dụng reward đã trộn team-individual, target phải khớp chính xác với reward đó; không được tự ý dùng raw individual reward nếu actor objective không tối ưu nó.

Hai critic có loss riêng, ví dụ MSE hoặc Huber:

$$
L_s=\mathbb{E}[(V_s(s_t)-G_t^{team})^2]
$$

$$
L_o=\mathbb{E}[(V_o(o_t^i)-G_{t,i}^{ind})^2]
$$

Có thể tính hai backward độc lập trước một optimizer step, hoặc cộng loss rồi backward một lần nếu parameter hoàn toàn tách biệt. Không step optimizer giữa hai backward nếu mục tiêu là gradient update đồng thời trên cùng minibatch.

Không điều chỉnh tỷ lệ critic chỉ dựa vào việc một training loss thấp hơn loss kia. Observation value có thể có irreducible error cao hơn do partial observability. Loss scale, explained variance và validation error cần được xem xét riêng.

### 4.5. Kết hợp advantage

Tính GAE/advantage riêng theo từng reward stream và critic tương ứng:

$$
A_t^{team}\quad\text{từ }V_s
$$

$$
A_{t,i}^{ind}\quad\text{từ }V_o
$$

Nếu policy objective kết hợp team và individual return:

$$
A_{t,i}^{total}=\alpha A_t^{team}+(1-\alpha)A_{t,i}^{ind}
$$

$\alpha$ là hệ số objective cố định ở phiên bản đầu và được chọn theo mục tiêu chiến thuật. Không lấy trung bình trực tiếp hai value predictions vì hai critic có input/target khác nhau. Adaptive weighting theo critic loss chưa được bật trong baseline kiến trúc.

Nếu chỉ tối ưu team return, State Critic có thể là baseline chính; Observation Critic khi đó là auxiliary value estimator và không được tự động trộn vào PPO advantage.

---

## 5. Action Effectiveness Mask

### 5.1. Định nghĩa

Trong thiết kế này, mask được hiểu theo nghĩa **Action Effectiveness Mask**: action được xem là có hiệu lực nếu nó được môi trường chấp nhận và tạo được hiệu quả tương ứng với loại action; action bị từ chối hoặc không có hiệu lực được gán 0.

$$
M_t\in\{0,1\}^{21}
$$

$$
m_{t,a}=\begin{cases}
1 & \text{action }a\text{ có hiệu lực theo contract của môi trường} \\
0 & \text{action }a\text{ bị từ chối/không có hiệu lực}
\end{cases}
$$

Đối với movement, hiệu lực được xác định theo việc movement có thực sự được thực hiện hay không, chẳng hạn destination không bị chặn và agent thay đổi vị trí. Đối với attack, hiệu lực được xác định theo tiêu chí combat đã chọn, chẳng hạn attack tạo hit/damage/event tương ứng; không dùng việc agent thay đổi vị trí để đánh giá attack.

Mask phải có nhãn cho toàn bộ 21 candidate actions ở observation hiện tại, không chỉ action đã được policy lựa chọn. Đây là nguồn multi-label supervision chính.

### 5.2. Điều kiện thời điểm tạo mask

Hard ActionMask dùng trong PPO phải được xác định **trước khi chọn action**, từ observation và luật môi trường có thể suy ra ở thời điểm đó. Cùng một mask phải được lưu trong rollout và dùng lại khi tính log-probability trong PPO update.

Nếu attack hit/miss là hoàn toàn ngẫu nhiên hoặc chỉ biết sau khi thực thi, outcome thực tế không thể được dùng làm hard pre-action mask mà không gây leakage/bias. Khi đó, nhãn hit/miss chỉ là post-action outcome supervision; hard mask chỉ chứa điều kiện có thể xác định trước action. Thiết kế Action Effectiveness Mask đầy đủ giả định rằng các nhãn được dùng cho hard mask có thể xác định từ trạng thái/observation hiện tại và luật môi trường như người dùng đã nêu.

Nếu mask không có valid action nào, trainer/inference wrapper phải xử lý bằng fallback xác định theo luật môi trường. Không tính PPO distribution trên một tập action rỗng.

### 5.3. Hard masking trong PPO

Từ raw policy logits $\ell^{raw}$, tạo:

$$
\ell_a^{masked}=\begin{cases}
\ell_a^{raw} & m_a=1 \\
-\infty & m_a=0
\end{cases}
$$

Sampling và PPO log-probability dùng masked distribution. Entropy cũng tính trên valid action set. Raw logits phải được giữ riêng để tính invalid-mass loss.

---

## 6. Auxiliary objectives

### 6.1. Mục tiêu

Auxiliary được thiết kế để Actor học validity/effectiveness của tất cả candidate actions, không chỉ action được chọn. Hai objective được chốt:

1. **Multi-label Validity Prediction:** huấn luyện một validity predictor dự đoán nhãn cho toàn bộ 21 actions.
2. **Invalid Probability Mass Penalty:** trực tiếp huấn luyện policy logits để giảm tổng xác suất dành cho các action invalid.

Không dùng hit prediction và movement-success prediction như các auxiliary heads riêng trong phiên bản đầu, vì Action Effectiveness Mask đã cung cấp nhãn tương ứng theo contract đã định nghĩa. Nếu một số outcome không thể xác định trước action do stochasticity, xử lý chúng như outcome supervision riêng, không đưa vào hard mask.

### 6.2. Validity predictor

Validity predictor là một head nhỏ, không cần Insight hoặc global state. Phạm vi action nằm trong diamond $5\times5$, do đó head chỉ cần Nearby feature map.

Nearby feature được chia sẻ với Actor:

$$
H_N\in\mathbb{R}^{32\times5\times5}
$$

Một thiết kế spatial gọn là tạo hai validity maps:

$$
V_{move},V_{attack}\in\mathbb{R}^{5\times5}
$$

Sau đó gather theo action-coordinate mapping:

- Gather 13 movement scores từ movement map.
- Gather 8 attack scores từ attack map.

Tách hai maps giữ riêng hai nhóm nhãn movement-effectiveness và attack-effectiveness. Việc này thuộc validity predictor; nó không bổ sung action-type hoặc offset embedding vào action-conditioned scorer của Actor. Một head trực tiếp output 21 logits cũng hợp lệ, nhưng hai maps tận dụng cấu trúc spatial tự nhiên hơn.

Validity output:

$$
z^{valid}\in\mathbb{R}^{21}
$$

Đầu ra là logits, chưa qua sigmoid khi tính loss.

### 6.3. Multi-label balanced BCE

Mỗi observation cung cấp 21 target labels từ Action Effectiveness Mask, kể cả những action policy không chọn.

$$
L_{valid}=\operatorname{BalancedBCEWithLogits}
(z^{valid},M_t)
$$

Có thể cân bằng positive/negative class theo từng sample:

$$
L_{valid}^{(t)}=\frac{1}{2}\left[
\frac{1}{|A_t^+|}\sum_{a\in A_t^+}\operatorname{BCE}(z_a,1)
+
\frac{1}{|A_t^-|}\sum_{a\in A_t^-}\operatorname{BCE}(z_a,0)
\right]
$$

Bỏ qua thành phần của lớp không xuất hiện trong sample; loại dead agents/padded agents bằng alive mask. Đây là multi-label objective: một observation gắn nhãn cho toàn bộ action set, không phải chỉ một nhãn cho selected action.

Validity head chia sẻ Nearby feature extractor với Actor, vì vậy $L_{valid}$ truyền gradient về Nearby encoder. Head dự đoán validity vẫn độc lập với policy logits; nó không buộc policy logits biểu diễn trực tiếp nhãn valid/invalid.

Hệ số validity loss có thể bắt đầu từ giá trị tham khảo:

$$
c_{valid}=0.05
$$

Đây là điểm khởi đầu cần profiling/ablation, không phải giá trị tối ưu đã được xác nhận.

### 6.4. Invalid probability mass penalty

Đây là loss trực tiếp tác động lên raw policy logits.

Từ raw logits trước hard mask:

$$
p_a=\operatorname{Softmax}(\ell^{raw})_a
$$

Tổng xác suất mà policy dành cho valid actions:

$$
P_{valid}=\sum_{a=1}^{21}m_a p_a
$$

Định nghĩa:

$$
\boxed{L_{invalid}=-\log(P_{valid}+\epsilon)}
$$

Dạng tính toán ổn định bằng log-sum-exp:

$$
L_{\text{invalid}} = \log \sum_{a=1}^{21} e^{\ell_a^{\text{raw}}} - \log \sum_{a:\,m_a=1} e^{\ell_a^{\text{raw}}}
$$

Loss này làm giảm tổng probability mass của tập invalid actions và chuyển mass về tập valid actions. Nó **không** quy định valid action nào phải được ưu tiên hơn valid action khác; policy vẫn học strategic preference thông qua PPO.

Phải tính loss từ raw logits, không dùng logits đã hard-mask. Nếu dùng masked logits, invalid branches đã bị loại khỏi distribution và không còn gradient cần thiết cho loss này.

Chỉ tính loss khi valid set không rỗng và sample thuộc agent đang sống. Hệ số $c_{invalid}$ là hyperparameter cần tune theo gradient magnitude và invalid probability mass; chưa cố định một giá trị mặc định.

### 6.5. Vì sao không dùng BCE trực tiếp trên policy logits?

Không nên dùng:

$$
\operatorname{BCEWithLogits}(\ell^{raw},M_t)
$$

làm validity loss cho policy logits. Cách đó buộc policy logits đồng thời biểu diễn legality và strategic preference: mọi valid actions bị yêu cầu có positive logits, kể cả action hợp lệ nhưng chiến thuật kém.

Hai-loss design tách nhiệm vụ:

- $L_{valid}$ dạy validity head phân loại các actions.
- $L_{invalid}$ yêu cầu policy chỉ giảm tổng probability mass của invalid set, không áp đặt thứ tự giữa valid actions.

### 6.6. Tổng objective

Actor/PPO và hai Auxiliary objectives:

$$
L_{actor+aux}=L_{PPO}^{masked}
+c_{valid}L_{valid}
+c_{invalid}L_{invalid}
$$

Critic losses được tối ưu theo hai targets riêng:

$$
L_{critic}=c_sL_s+c_oL_o
$$

Về triển khai có thể dùng optimizer/parameter groups riêng. Actor policy, Nearby encoder và validity head có shared Nearby features; vì vậy $L_{valid}$ cập nhật shared Nearby encoder, còn $L_{invalid}$ cập nhật trực tiếp policy path. Không cần để validity predictor thay thế policy head.

### 6.7. Vai trò khi inference/export

Có hai chế độ:

**Chế độ ưu tiên độ chính xác:** nếu có thể triển khai deterministic ActionMask từ luật môi trường và observation, sử dụng lớp đó làm hard mask. Validity head vẫn có thể export để chẩn đoán hoặc kiểm tra consistency.

**Chế độ chỉ có weights:** export Actor cùng validity head. Validity head dự đoán:

$$
\hat m_a=\sigma(z_a^{valid})
$$

rồi dùng threshold để tạo predicted mask. Đây là dự đoán xác suất, không bảo đảm tuyệt đối như luật tất định. Threshold cần được hiệu chỉnh theo precision/recall; ưu tiên giảm false-valid (để lọt action invalid) có thể làm tăng false-invalid (loại nhầm action hợp lệ). Cần fallback xác định nếu predicted mask rỗng.

Critic, rollout buffer và các training-only components không cần export.

---

## 7. Reward, advantage và vai trò của Critic

Critic không phát ra chỉ thị di chuyển hoặc lệnh scouting. State Critic có thể nhận biết trạng thái global bất lợi, ví dụ hai phe bị phân tán xa nhau, nhưng ảnh hưởng tới Actor diễn ra thông qua reward, return, advantage và PPO gradient.

Nếu muốn ưu tiên hunting and killing, team reward/potential phải phản ánh giá trị của engagement, tiếp cận mục tiêu và chiến thắng. State Critic chỉ học dự đoán giá trị của objective được cung cấp.

Actor xác định hướng cụ thể từ local Insight khi bằng chứng enemy còn nằm trong field of view. Nếu enemy hoàn toàn khuất và không có memory hoặc communication, hướng chính xác không thể được khôi phục chỉ từ local observation.

Potential-based shaping có thể dùng dạng:

$$
F(s_t,s_{t+1})=\gamma\Phi(s_{t+1})-\Phi(s_t)
$$

Potential có thể phản ánh quan hệ không gian giữa phân bố hai đội, nhưng phải cân bằng với survival, HP, zone và combat objectives để tránh khuyến khích lao vào giao tranh bất kể tình trạng agent. Reward shaping không thay thế ActionMask hoặc Auxiliary validity losses.

---

## 8. Huấn luyện và hiệu năng

### 8.1. Vectorized rollout

Sử dụng bốn environment workers độc lập. Mỗi vector step gửi action tới cả bốn workers, nhận transition của từng environment và batch observations của các agents để Actor inference.

Cần giữ rõ hai throughput metrics:

$$
SPS_{aggregate}=\frac{\text{tổng environment transitions}}{\text{wall-clock seconds}}
$$

$$
SPS_{vector}=\frac{\text{số lần vector step}}{\text{wall-clock seconds}}
$$

Với bốn environment, một vector step tương ứng bốn environment transitions. Vì vậy 50 aggregate transitions/sec tương đương 12.5 vector steps/sec; 50 vector steps/sec tương đương 200 aggregate transitions/sec.

### 8.2. Batching và amortization

- Batch Actor inference cho toàn bộ agent từ cả bốn environments.
- State encoder nên được chạy một lần cho mỗi global state/environment và tái sử dụng feature cho team value computation; không lặp global-state convolution theo từng agent nếu có thể tránh.
- Observation Critic được batch theo agents.
- Giữ worker processes tồn tại qua nhiều steps; chỉ cân nhắc shared memory/ring buffer sau khi profiling cho thấy IPC là bottleneck.
- Xác nhận thực tế đang chạy multiprocessing, không rơi về serial fallback.

### 8.3. GPU usage

Hai T4 không tự động trở thành một GPU có bộ nhớ thống nhất. Bắt đầu bằng một GPU cho Actor, Critic và PPO update; chỉ phân tách workload sang GPU thứ hai khi profiling cho thấy lợi ích lớn hơn chi phí truyền dữ liệu và đồng bộ.

### 8.4. Diffusion compute

Diffusion nhiều bước làm tăng MACs, sequential operations và activation memory. Ước tính kiến trúc trước đó cho thấy cấu hình $K=4$ có thể đắt hơn baseline đáng kể; con số MAC không trực tiếp bằng tỷ lệ wall-clock. Vì mục tiêu là throughput, cấu hình mặc định nên bắt đầu từ $K=1$ hoặc $K=2$, rồi đo thực nghiệm.

### 8.5. Benchmark end-to-end

Không chỉ đo rollout SPS. Cần đo toàn bộ chu kỳ on-policy:

$$
T_{cycle}=T_{collect}+T_{\text{PPO update}}
$$

Trong đó cần tách environment stepping, IPC, Actor inference, Critic inference, buffer processing và PPO epochs/minibatches. Mục tiêu 50 steps/sec chỉ được xem là đạt khi định nghĩa SPS rõ ràng và bao gồm đúng phần công việc mà benchmark dự định đo.

---

## 9. Metrics và ablation

### 9.1. Metrics


| Nhóm        | Metric                                           | Mục đích                                                                  |
| -------------- | -------------------------------------------------- | ------------------------------------------------------------------------------ |
| Throughput   | Aggregate environment transitions/sec            | Đo số transition thực tế                                                 |
| Throughput   | Vector steps/sec                                 | Đo tốc độ đồng bộ các workers                                        |
| Throughput   | End-to-end cycle time                            | Bao gồm collect và PPO update                                              |
| Action       | Invalid probability mass (raw policy)            | Đo xác suất policy dành cho invalid actions trước mask                 |
| Action       | Invalid action rate after deployment mask        | Đo lỗi thực tế khi inference                                             |
| Auxiliary    | Validity precision/recall, balanced accuracy     | Đánh giá validity predictor                                               |
| Combat       | Attack hit/effectiveness rate                    | Đánh giá target selection và aiming                                      |
| Movement     | Movement success rate                            | Đánh giá chọn destination                                                |
| Coordination | Team spatial overlap/focus-fire efficiency       | Phân biệt tập trung lực lượng hữu ích và clustering kém hiệu quả |
| Strategic    | Map coverage/enemy reacquisition when observable | Đánh giá khai thác tầm nhìn hiện tại; không giả định memory      |
| Outcome      | Win rate vs PFSP                                 | Đánh giá chiến thuật tổng thể                                         |
| Value        | Critic explained variance/value error            | Đánh giá từng critic riêng                                              |

### 9.2. Ablation order

Để tách tác động từng thay đổi, triển khai theo thứ tự:

1. MAPPO Actor spatial hai nhánh + dual Critic, chưa bật Auxiliary mới.
2. Thêm Action-conditioned correction vào base policy.
3. Thêm validity predictor và $L_{valid}$.
4. Thêm $L_{invalid}$ trên raw policy logits.
5. So sánh diffusion $K=1$, $K=2$, và baseline không diffusion; chỉ thử $K=4$ nếu throughput cho phép.
6. So sánh dual-resolution state critic với state critic chỉ dùng 15×15.

Không thay đổi đồng thời nhiều thành phần khi chưa có ablation tương ứng.

---

## 10. Các contract phải cố định trước khi implementation

1. **Action mapping:** bảng ánh xạ index 0–20 sang action type và offset $(dx,dy)$, dùng chung trong Actor, ActionMask, validity predictor và inference.
2. **Mask semantics:** định nghĩa chính xác action nào là effective/ineffective; tách điều kiện có thể biết trước action khỏi stochastic outcome chỉ biết sau action.
3. **Mask timing:** mask dùng trong PPO phải được tạo trước sampling và được lưu cùng rollout transition.
4. **Observation channels:** thứ tự và normalization của bảy channels phải cố định; visibility mask là input riêng.
5. **State channels:** schema 9 channels, trong đó có hai max-pool HP channels, phải có thứ tự và pooling semantics cố định.
6. **Reward targets:** xác định rõ team reward target cho State Critic và per-agent reward target cho Observation Critic.
7. **Advantage mixing:** nếu dùng cả hai advantages, cố định ý nghĩa và giá trị $\alpha$ trước khi đánh giá; không tự động suy ra $\alpha$ từ critic losses.
8. **Dead-agent handling:** loại dead/padded agents khỏi PPO, validity BCE và invalid-mass loss; xử lý terminal/truncation nhất quán.
9. **Inference fallback:** định nghĩa fallback khi predicted ActionMask không có action valid.
10. **Export contract:** Actor stateless nhận observation và trả logits; validity predictor có thể được export cùng Actor; Critic không cần export.

---

## 11. Tóm tắt kiến trúc đã chốt


| Thành phần             | Thiết kế                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------- |
| Actor execution          | Stateless; chỉ nhận observation hiện tại                                                        |
| Observation              | 13×13×7 + visibility mask                                                                         |
| Confidence               | Khởi tạo từ visibility; lan truyền confidence vào vùng khuất                                 |
| Nearby branch            | Crop chính xác 5×5; 32 channels                                                                  |
| Insight branch           | Mask-aware 13×13 encoder + directional spatial diffusion; downsample 5×5; 32 channels             |
| Spatial fusion           | Concat Nearby (32), Insight (32), all 21 spatial action maps → 85×5×5; Fusion CNN → 64×5×5    |
| Base policy              | Flatten spatial tensor → MLP → 21 logits                                                          |
| Spatial action embedding | 21 fixed 5×5 action maps concatenated with Nearby and Insight before fusion                        |
| Vector action embedding  | 21 learned per-action vectors used by action-conditioned scorer                                     |
| Action-conditioned       | Fused center/target/neighborhood features + per-action vector embedding → compatibility correction |
| Final policy logits      | Base logits + scaled action-conditioned correction                                                  |
| State Critic             | Global state 9 channels; 15×15 + 9×9; team value                                                  |
| Observation Critic       | Nearby + Insight; observation-conditioned/individual value                                          |
| Critic optimization      | Hai critic độc lập, hai targets/losses riêng                                                    |
| ActionMask               | Hard pre-action mask dùng cho PPO sampling/log-probability                                         |
| Validity auxiliary       | Nearby-shared lightweight predictor; balanced multi-label BCE trên 21 actions                      |
| Policy auxiliary         | Negative log valid probability mass từ raw policy logits                                           |
| Total actor objective    | Masked PPO + weighted validity BCE + weighted invalid-mass penalty                                  |
| Export                   | Actor + validity predictor; không export Critic/training buffer                                    |

**Nguyên tắc cốt lõi:** base policy giữ khả năng khai thác toàn bộ spatial context; action-conditioned scorer đánh giá từng candidate action tại vị trí chịu tác động; hard ActionMask chặn action không hiệu lực trong rollout; validity BCE dạy một predictor nhận biết toàn bộ action set; invalid-mass loss trực tiếp huấn luyện policy không phân phối xác suất vào invalid actions.
