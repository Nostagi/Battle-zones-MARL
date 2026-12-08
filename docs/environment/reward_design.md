# Mô hình phần thưởng cho `battle_zones`: công thức, tham số hóa và cân bằng

Tài liệu mô tả bộ phần thưởng bổ sung (ngoài các reward mặc định của môi trường) theo hướng *outcome-driven*: ít giả định chiến thuật, mỗi thành phần có công thức tường minh, tham số rõ ràng và ràng buộc cân bằng giải được bằng bất đẳng thức. Tài liệu **không** trình bày cách cài đặt.

> **Trạng thái kiểm chứng.** Các bất đẳng thức và số học dưới đây được tính tay và đối chiếu với CSV/biểu đồ đã có. Mọi giá trị số là **điểm khởi đầu** cho ablation, không phải giá trị đã được tối ưu.

---

## 1. Phạm vi và ký hiệu

### 1.1. Ký hiệu chung

| Ký hiệu | Ý nghĩa |
|---|---|
| $i$, $t$, $T$ | chỉ số agent, bước thời gian, bước cuối ($T=500$) |
| $\mathcal N_{\text{own}},\ \mathcal N_{\text{en}}$ | tập agent của đội mình và của đội địch |
| $\alpha_{i,t}\in\{0,1\}$ | agent $i$ còn sống ở **đầu** bước $t$ (trước transition) |
| $x_{i,t}\in[0,1]$ | HP chuẩn hóa của $i$ (10 HP $\equiv 1.0$). Một đòn đánh làm giảm $0.2$; hồi máu $\rho_z$ mỗi bước |
| $\rho_z$ | tốc độ hồi HP theo loại ô: $\rho_{\text{red}}=0,\ \rho_{\text{normal}}=0.01,\ \rho_{\text{green}}=0.02$ |
| $p_i\in\mathbb Z^2$ | vị trí của $i$ trên lưới; $\|\cdot\|_\infty$ là khoảng cách Chebyshev |
| $N^{\text{own}}_t,\ N^{\text{en}}_t$ | số quân còn sống của hai đội |
| $H^{\text{own}}_t,\ H^{\text{en}}_t$ | tổng HP còn lại của hai đội |
| $\gamma,\ \lambda,\ n$ | discount, GAE lambda, độ dài rollout ($n=64$) |

### 1.2. Hằng số ngoại sinh từ môi trường

Các reward mặc định của môi trường **không được trình bày lại**. Chúng chỉ xuất hiện dưới dạng hằng số để viết ràng buộc cân bằng.

| Ký hiệu | Vai trò | Giá trị thiết lập |
|---|---|---|
| $K$ | thưởng tiêu diệt (cố định trong engine) | $5.0$ |
| $r_{\text{hit}}$ | thưởng trả lại khi một đòn tấn công **trúng** | $0.5$ |
| $c_{\text{atk}}$ | chi phí trừ **mỗi lần thực thi hành động tấn công** | $0.005$ |
| $c_{\text{dead}}$ | độ lớn hình phạt khi chết | $2.0$ |
| $s$ | thưởng mỗi bước sống | $0$ |

Quy ước về tấn công (theo thiết kế của môi trường): chi phí $c_{\text{atk}}$ luôn bị trừ khi tấn công; nếu **trúng**, thưởng $r_{\text{hit}}$ được trả ngược lại. Do đó

$$
\underbrace{r_{\text{hit}}-c_{\text{atk}}}_{\text{đòn trúng}},\qquad \underbrace{-c_{\text{atk}}}_{\text{đòn trượt}} .
$$

Nếu $p$ là xác suất trúng của một đòn tấn công thì kỳ vọng mỗi đòn là $p\,r_{\text{hit}}-c_{\text{atk}}$.

Phần thưởng tổng hợp có dạng

$$
R_{i,t}=R^{\text{env}}_{i,t}
\;+\;\alpha_{i,t}\big(\,\mathbb 1_L\,L_{i,t}+\mathbb 1_C\,C_{i,t}+\mathbb 1_W\,W_{i,t}\big)
\;+\;\mathbb 1[t=T]\;\alpha_{i,T}\,O_T ,
$$

trong đó $R^{\text{env}}_{i,t}$ là reward mặc định của môi trường (ngoại sinh), $\mathbb 1_L,\mathbb 1_C,\mathbb 1_W\in\{0,1\}$ bật/tắt các thành phần tùy chọn, và $O_T$ là thưởng kết quả trận chia cho mọi agent sống đầu bước cuối. Không có trọng số trộn giữa các lớp individual / local / global.

---

## 2. Thành phần bắt buộc: $O$, phần thưởng kết quả trận

### 2.1. Định nghĩa

Tại bước kết thúc $T$ (do một đội bị diệt hoặc hết giờ), đặt

$$
\mathcal A_T=\frac{H^{\text{own}}_T-H^{\text{en}}_T}{H^{\text{own}}_T+H^{\text{en}}_T}\in[-1,1].
$$

$$
O_T=B\cdot
\begin{cases}
+1 & N^{\text{en}}_T=0,\ N^{\text{own}}_T>0 \quad(\text{thắng})\\[2pt]
-1 & N^{\text{own}}_T=0,\ N^{\text{en}}_T>0 \quad(\text{thua})\\[2pt]
0 & N^{\text{own}}_T=N^{\text{en}}_T=0 \quad(\text{cùng bị diệt})\\[2pt]
\rho\,\mathcal A_T & N^{\text{own}}_T>0,\ N^{\text{en}}_T>0 \quad(\text{hết giờ}).
\end{cases}
$$

### 2.2. Tham số

| Tham số | Ý nghĩa | Giá trị khởi đầu | Dải gợi ý |
|---|---|---|---|
| $B$ | độ lớn thưởng thắng/thua | $10$ | $[K,\,2K]$ |
| $\rho$ | hệ số xử lý hết giờ | $0.5$ | $(0,1)$ |

### 2.3. Tính chất

1. **Thứ tự ưu tiên:** vì $|\rho\mathcal A_T|\le\rho<1$, thắng thật luôn có giá trị cao hơn dẫn trước khi hết giờ: $B>\rho B\,\mathcal A_T$. Agent có động cơ kết thúc trận thay vì kéo dài.
2. **Hết giờ không phải hòa mặc định:** trong dữ liệu hiện có, cả hai đội thường còn sống ở $t=T$; $\mathcal A_T$ biến chênh lệch lực lượng thành tín hiệu có hướng.
3. **Người nhận:** mọi agent có $\alpha_{i,T}=1$, kể cả agent chết đúng ở bước cuối, vì $\alpha$ lấy trạng thái trước transition.
4. **Độ hiển thị với γ hữu hạn:** thưởng nhận ở bước $T$ có giá trị chiết khấu $\gamma^{T}B$ tại $t=0$ ($0.99^{500}\approx 0.0066$). Thưởng chỉ nằm trong một rollout trong mỗi $\lceil T/n\rceil\approx 8$ rollout của một episode.

---

## 3. Thành phần tùy chọn

Mặc định chỉ bật $O$. Các thành phần dưới đây chỉ bật khi ablation cho thấy cần.

### 3.1. $C$, thế năng tiếp xúc (hunting)

Gọi $\mathcal E_{i,t}$ là tập địch trong tầm nhìn của $i$ ở bước $t$ và $d_{\max}=7$ (một ô ngoài tầm nhìn bán kính 6):

$$
d_{i,t}=
\begin{cases}
\min_{e\in\mathcal E_{i,t}}\|p_e-p_i\|_\infty & \mathcal E_{i,t}\ne\varnothing\\[2pt]
d_{\max} & \text{ngược lại}
\end{cases}
\qquad
\Phi_{i,t}=-\frac{d_{i,t}}{d_{\max}}\in\Big[-1,\,-\tfrac1{d_{\max}}\Big].
$$

$$
C_{i,t}=c_C\big(\gamma\,\Phi_{i,t+1}-\Phi_{i,t}\big).
$$

| Tham số | Ý nghĩa | Giá trị khởi đầu |
|---|---|---|
| $c_C$ | hệ số thế năng | $0.03$ |
| $d_{\max}$ | khoảng cách quy ước khi không thấy địch | $7$ |
| $\gamma$ | bằng discount của thuật toán | $0.99$ |

**Tính chất.**
- *Potential-based:* tổng chiết khấu dọc quỹ đạo telescoping, $\sum_{t}\gamma^{t}C_{i,t}=c_C\big(\gamma^{T}\Phi_{i,T}-\Phi_{i,0}\big)$, nên không thay đổi chính sách tối ưu (Ng và cs., 1999; mở rộng cho trò chơi nhiều tác tử bởi Devlin & Kudenko, 2011) và không có chu trình để farm thưởng.
- *Mất dấu là một lần, không liên tục:* khi mất tiếp xúc ở khoảng cách $d$, $\Phi$ giảm từ $-d/d_{\max}$ xuống $-1$, nên chi phí xấp xỉ $c_C(1-d/d_{\max})$, và không có phạt thêm sau đó.
- *Cận trên mỗi bước:* khi duy trì tiếp xúc, $|\Delta d|\le 2$ (bán kính di chuyển) nên $|C_{i,t}|\lesssim 2c_C/d_{\max}$. Khi tiếp xúc bật/tắt, $|C_{i,t}|\lesssim c_C\cdot\frac{d_{\max}-1}{d_{\max}}$.
- *Tổng thưởng tiếp cận:* từ $d=d_{\max}$ xuống $d=1$ cho tổng $\approx c_C\,\frac{d_{\max}-1}{d_{\max}}$.
- *Đối xứng tầm nhìn:* vì bán kính nhìn đối xứng, $C$ không phân biệt "mình thấy địch" với "địch thấy mình"; nó không dạy né bị phát hiện.

### 3.2. $L$, hồi máu theo HP thực tăng

$$
L_{i,t}=c_L\,\big[x_{i,t+1}-x_{i,t}\big]_+\;\mathbb 1\!\big[x_{i,t}<\theta\big],
\qquad [u]_+=\max(u,0).
$$

| Tham số | Ý nghĩa | Giá trị khởi đầu | Dải gợi ý |
|---|---|---|---|
| $c_L$ | hệ số thưởng hồi máu | $0.5$ | $(0,\,r_{\text{hit}}/\theta]$ |
| $\theta$ | ngưỡng HP để thưởng | $0.6$ | $[0.3,\,0.6]$ |

**Tính chất.**
- Thưởng tỉ lệ với **lượng HP thực sự hồi**, nên bằng $c_L\rho_z$ mỗi bước ở ô có tốc độ hồi $\rho_z$. Ô xanh cho gấp đôi ô thường; ô đỏ cho $0$ và **không có phạt âm**.
- Cận: $L_{i,t}\le c_L\rho_{\text{green}}=0.02\,c_L$. Tổng thưởng cho một chu kỳ hồi từ $x_0$ lên $\theta$ là $c_L(\theta-x_0)\le c_L\theta$.
- Cổng $\mathbb 1[x<\theta]$ đưa tín hiệu về $0$ khi đủ máu, nên không có thưởng cho việc ở lại vùng xanh khi $x\ge\theta$.

**Mở rộng tùy chọn, chia sẻ hồi máu đồng minh.** Với $\mathcal A_{i,t}$ là tập đồng minh trong tầm nhìn của $i$:

$$
S_{i,t}=c_S\,\frac{1}{\max(1,|\mathcal A_{i,t}|)}\sum_{j\in\mathcal A_{i,t}}\big[x_{j,t+1}-x_{j,t}\big]_+\;\mathbb 1\!\big[x_{j,t}<\theta\big],\qquad c_S\le 0.1\,c_L .
$$

Dạng này nhân với sự hiện diện của đồng minh (tổng chạy trên $\mathcal A_{i,t}$) và dùng **trung bình** thay vì tổng hoặc cực đại: không thưởng đám đông, tối đa bằng $c_S\cdot 0.02$ mỗi bước. Mặc định tắt vì agent không có hành động nào khiến đồng minh hồi nhanh hơn, nên $S$ chỉ tạo thiên lệch vị trí.

### 3.3. $W$, phạt dồn cụm

Gọi $n^{\text{adj}}_{i,t}$ là số đồng minh ở 4 ô cardinal của $i$:

$$
n^{\text{adj}}_{i,t}=\sum_{j\in\mathcal N_{\text{own}}\setminus\{i\}}\mathbb 1\big[p_j-p_i\in\{(\pm1,0),(0,\pm1)\}\big],
\qquad
W_{i,t}=-c_W\,\frac{\max(0,\,n^{\text{adj}}_{i,t}-1)}{3}.
$$

| Tham số | Ý nghĩa | Giá trị khởi đầu |
|---|---|---|
| $c_W$ | độ lớn phạt khi bị bao quanh | $0.005$ |

**Tính chất.** $W_{i,t}\in[-c_W,0]$; không phụ thuộc HP của đồng minh; chỉ phạt khi có từ hai đồng minh kề trở lên.

---

## 4. Các thành phần bị loại bỏ

| Thành phần | Lý do loại |
|---|---|
| Chia sẻ hồi máu dạng cũ (đếm ô xanh/đỏ trong cửa sổ nhìn) | Đo số ô vùng, không đo đồng minh, nên là thiên lệch vị trí độc lập với HP |
| Thưởng "thấy địch" theo từng bước | Có thể farm bằng cách đứng ở rìa tầm nhìn; thay bằng $C$ dạng thế năng |
| Thưởng góc phần tư đối xứng | Thực chất thưởng bị bao quanh bởi đồng minh |
| Thưởng bao phủ bản đồ | Giả định chiến thuật không có căn cứ |
| Phạt cản đường theo HP đồng minh | Phạt đồng minh khỏe nặng hơn đồng minh yếu; thay bằng $W$ |
| Thưởng cuối trận $-5\,N^{\text{own}}/N^{\text{en}}$ | Ngược chiều và không bị chặn; thay bằng $O$ |
| Trộn trọng số individual / local / global | Không còn các lớp để trộn |

---

## 5. Cân bằng chỉ số

### 5.1. Giá trị của sự sống và ngưỡng giao tranh

Dòng thưởng sống sót có giá trị chiết khấu

$$
V_{\text{life}}(t)=s\,\frac{1-\gamma^{\,T-t}}{1-\gamma}\;\xrightarrow{T-t\to\infty}\;\frac{s}{1-\gamma}.
$$

Với $s=0.1$ và $\gamma=0.99$: $V_{\text{life}}\approx 10$, gấp đôi $K$ (tổng không chiết khấu $500\times0.1=50$). Đó là lý do hạ $s\to0$. Một agent chấp nhận giao tranh khi

$$
p_k\,(K+m\,r_{\text{hit}})>p_d\,(c_{\text{dead}}+V_{\text{life}}),
$$

với $p_k,p_d$ là xác suất tiêu diệt / bị tiêu diệt và $m$ số đòn trúng đi kèm. Bỏ qua $r_{\text{hit}}$, tỉ số kill:death tối thiểu để chịu giao tranh là

$$
\rho^{*}=\frac{c_{\text{dead}}+V_{\text{life}}}{K}.
$$

Với giá trị khởi đầu ($s=0$, $c_{\text{dead}}=2$): $\rho^{*}=0.4$.

### 5.2. Hệ ràng buộc

Gọi $n_{\text{hit}}=\lceil 1/0.2\rceil=5$ là số đòn trúng cần để hạ một đơn vị ở HP đầy. Các ràng buộc:

| Mã | Ràng buộc | Ý nghĩa | Kiểm tra với giá trị khởi đầu |
|---|---|---|---|
| **C1** | $\dfrac{s}{1-\gamma}\le 0.1\,K$ | dòng sống sót không áp đảo kill | $0\le 0.5$ ✓ |
| **C2** | $K\approx\kappa\,n_{\text{hit}}\,r_{\text{hit}},\ \kappa\in[1,2]$ | tránh tranh giành đòn kết liễu ($\kappa\gg1$) hoặc không ai kết liễu ($\kappa<1$) | $\kappa=5/2.5=2$ ✓ |
| **C3** | $p\,r_{\text{hit}}>c_{\text{atk}}$ | tấn công có kỳ vọng dương | $p>0.01$ ✓ |
| **C4** | $K\le B\le 2K,\ \ c_{\text{dead}}<B,\ \ \rho<1$ | outcome cùng bậc kill; chết trong ván thắng vẫn có lợi | $10=2K,\ 2<10,\ 0.5<1$ ✓ |
| **C5** | $c_C\,\dfrac{d_{\max}-1}{d_{\max}}\le 0.1\,r_{\text{hit}}$ | tổng thưởng tiếp cận nhỏ hơn một đòn trúng | $0.0257\le0.05$ ✓ |
| **C6** | $c_L\,\theta<r_{\text{hit}}$ | một chu kỳ hồi máu rẻ hơn một đòn trúng | $0.3<0.5$ ✓ |
| **C7** | $c_S\le0.1\,c_L$ | chia sẻ hồi máu chỉ là thành phần phụ | (tắt) |
| **C8** | với mỗi phạt âm có thể kéo dài $c$: $\dfrac{c}{1-\gamma}<c_{\text{dead}}$ | không tạo động cơ chết sớm | $c_{\text{atk}}$: $0.5<2$ ✓; $c_W$: $0.5<2$ ✓ |
| **C9** | $c_C\,\dfrac{2}{d_{\max}}\le c_L\,\rho_{\text{green}}$ | khi $x<\theta$, thưởng hồi máu không bị thưởng tiếp cận lấn át | $0.0086\le0.01$ ✓ |
| **C10** | $c_W\le c_L\,\rho_{\text{green}}$ | agent bị thương vẫn hồi máu được khi vùng xanh đông; agent khỏe (đã tắt heal) vẫn bị phạt dồn cụm | $0.005\le0.01$ ✓ |

Ghi chú về C8: một phạt $c>0$ lặp lại đến hết episode có giá trị chiết khấu $c/(1-\gamma)$. Nếu giá trị này vượt $c_{\text{dead}}$, cái chết trở thành lối thoát. Đây là lý do một phạt cản đường $-0.05$ kết hợp $s=0.01$ là nguy hiểm: khi đồng minh kề ở 76% số bước (như quan sát ở blue\_0), reward trung bình mỗi bước xấp xỉ $0.01-0.038<0$.

Ghi chú về C9: với $c_C=0.05$, $c_C\cdot 2/7=0.0143>0.01$, tức tiếp cận lấn át hồi máu ngay cả khi thương nặng. Vì vậy $c_C$ được hạ xuống $0.03$.

### 5.3. Ma trận cặp ($9$ thành phần, $\binom{9}{2}=36$ cặp)

Ký hiệu cho các thành phần: $K$ kill, $H$ hit ($r_{\text{hit}}$), $D$ death ($c_{\text{dead}}$), $A$ attack cost ($c_{\text{atk}}$), $S$ survival ($s$), $O$ outcome, $L$ heal, $C$ contact, $W$ crowd.

● = cần cân bằng chặt, ○ = ảnh hưởng vừa, · = gần như độc lập.

|   | H | D | A | S | O | L | C | W |
|---|---|---|---|---|---|---|---|---|
| **K** | ● | ● | ○ | ● | ● | · | ○ | · |
| **H** |   | ○ | ● | ○ | ○ | ○ | ● | ○ |
| **D** |   |   | · | ● | ○ | ○ | ○ | · |
| **A** |   |   |   | · | · | · | ○ | · |
| **S** |   |   |   |   | ● | ○ | ○ | · |
| **O** |   |   |   |   |   | · | ○ | · |
| **L** |   |   |   |   |   |   | ● | ● |
| **C** |   |   |   |   |   |   |   | ○ |

Tổng: $10$ cặp ●, $15$ cặp ○, $11$ cặp ·.

### 5.4. Cặp ● và ràng buộc tương ứng

| Cặp | Vấn đề | Ràng buộc |
|---|---|---|
| $K$–$D$ | đổi quân 1:1 vẫn có lợi ($K-c_{\text{dead}}>0$) trong khi $O$ trung tính | $\rho^{*}=(c_{\text{dead}}+V_{\text{life}})/K$; chọn $c_{\text{dead}}$ theo mức hung hãn mong muốn ($c_{\text{dead}}\in[1,3]$ cho $\rho^{*}\in[0.2,0.6]$) |
| $K$–$S$, $D$–$S$, $S$–$O$ | dòng sống sót nuôi lối chơi an toàn | C1, $\;s\le 0.005$; và $s/(1-\gamma)\ll B$ |
| $K$–$H$ | tranh giành đòn kết liễu | C2 |
| $K$–$O$ | thưởng cá nhân so với thưởng chung | C4 |
| $H$–$A$ | tấn công trượt bị trừ nhiều hơn lợi | C3 |
| $H$–$C$ | tiếp cận quá lời thì đứng gần mà không đánh | C5 |
| $L$–$C$ | khi thương nặng, hồi máu kéo về vùng xanh còn $C$ kéo về địch | C9 (cổng $\mathbb 1[x<\theta]$ làm $L$ tắt khi $x\ge\theta$, chỉ còn $C$) |
| $L$–$W$ | vùng xanh nhỏ làm đồng minh dồn cụm | C10 |

### 5.5. Cặp ○ cần theo dõi

- $H$–$D$: đổi đòn trúng lấy mạng.
- $H$–$S$, $H$–$O$.
- $H$–$L$: heal theo HP không được vượt đòn trúng, $c_L\,\theta<r_{\text{hit}}$ (C6).
- $H$–$W$: $c_W\ll r_{\text{hit}}$.
- $D$–$O$: $c_{\text{dead}}<B$.
- $D$–$L$, $D$–$C$: tiếp cận làm tăng nguy cơ chết.
- $K$–$A$, $K$–$C$, $A$–$C$.
- $S$–$L$, $S$–$C$, $O$–$C$.
- $C$–$W$: phạt dồn cụm đẩy tản ra có thể làm giảm tiếp xúc.

### 5.6. Cặp · (gần độc lập)

$K$–$L$, $K$–$W$, $D$–$A$, $D$–$W$, $A$–$S$, $A$–$O$, $A$–$L$, $A$–$W$, $S$–$W$, $O$–$L$, $O$–$W$ (11 cặp).

### 5.7. Bảng tham số tổng hợp

| Tham số | Giá trị khởi đầu | Ràng buộc chi phối |
|---|---|---|
| $K$ | $5$ (cố định) | mọi giá trị khác co theo $K$ |
| $r_{\text{hit}}$ | $0.5$ | C2, C3, C5, C6 |
| $c_{\text{atk}}$ | $0.005$ | C3, C8 |
| $c_{\text{dead}}$ | $2.0$ | $\rho^*$, C4, C8 |
| $s$ | $0$ | C1 |
| $B$ | $10$ | C4 |
| $\rho$ | $0.5$ | C4 |
| $c_C$ | $0.03$ | C5, C9 |
| $c_L,\ \theta$ | $0.5,\ 0.6$ | C6, C9, C10 |
| $c_S$ | $0$ (tắt) | C7 |
| $c_W$ | $0.005$ | C8, C10 |

---

## 6. Tham số thuật toán liên quan trực tiếp tới reward

| Đại lượng | Công thức | Hệ quả |
|---|---|---|
| Horizon hiệu dụng | $H_{\text{eff}}\approx\dfrac{1}{1-\gamma\lambda}$ | tín hiệu xa hơn $H_{\text{eff}}$ chỉ lan được qua critic |
| Độ hiển thị của thưởng sau $n$ bước | $\gamma^{\,n}$ | $0.99^{64}\approx0.53$, $\;0.95^{64}\approx0.04$ |
| Độ hiển thị của $O$ tại $t=0$ | $\gamma^{T}$ | $0.99^{500}\approx 0.0066$ |
| Tỉ lệ rollout chứa bước kết thúc | $n/T$ | $64/500\approx 12.8\%$ |

Từ đó:

1. **Không hạ $\gamma$ xuống 0.95.** Hạ $\gamma$ làm các thưởng thắng/thua gần như vô hình ($0.95^{64}\approx0.04$); khuyến nghị $\gamma\ge0.99$ và $\lambda\in[0.95,0.97]$.
2. **Hết giờ là cắt cụt, không phải trạng thái hấp thụ:** giá trị ở bước $T$ phải được bootstrap, chỉ đặt bằng $0$ khi kết thúc thật (một đội bị diệt).
3. **Critic cần biết thời gian còn lại $(T-t)/T$:** $O$ gắn với bước cuối mà quan sát cục bộ của actor không suy ra được.
4. **Chọn $\gamma$ của $C$ bằng đúng $\gamma$ của thuật toán,** để thế năng giữ được tính bất biến chính sách.

---

## 7. Giao thức đánh giá

| Bước | Thành phần bật | Mục đích |
|---|---|---|
| **A** | chỉ reward môi trường, $s=0$ | quan sát hành vi hunting có tự xuất hiện không |
| **B** | A + $O$ | thêm mục tiêu thắng và xử lý hết giờ |
| **C** | B + $C$ | chỉ khi B chưa có hành vi truy vết |
| **D** | C + $L$, $W$ (và $S$ nếu cần) | chỉ khi vẫn dồn cụm hoặc ở lì vùng xanh |

Mỗi bước dùng cùng seed và cùng ngân sách huấn luyện, nhiều seed hơn một episode, trên cả Easy và Hard.

**Chỉ số theo dõi:** win rate, kill/death, sát thương gây ra, thời điểm giao tranh đầu tiên, khoảng cách trung bình tới địch, tỉ lệ bước thấy địch, thời gian mất liên lạc, kích thước cụm, tỉ lệ thời gian ở vùng xanh khi $x>0.9$, $N^{\text{own}}_t,N^{\text{en}}_t$ theo bước, và entropy hành động.

---

## 8. Giả định và giới hạn

1. Quy ước tấn công ($c_{\text{atk}}$ luôn bị trừ, $r_{\text{hit}}$ trả lại khi trúng) được lấy theo mô tả của người dùng; trong dữ liệu quan sát, các mức reward môi trường $0.08$ và $0.078$ khớp với đòn trượt ($0.1-0.02$, và có thêm $-0.002$ của phạt cũ).
2. $\theta$, $c_L$, $c_C$ là các giá trị khởi đầu; C1–C10 chỉ bảo đảm quan hệ thứ bậc giữa các thành phần, không bảo đảm hành vi mong muốn.
3. Nếu agent không có bộ nhớ về vị trí địch sau khi mất tầm nhìn, việc tăng reward không thay thế được biểu diễn lịch sử; khi đó cần bộ nhớ hồi quy ở actor.
4. Sparse không đồng nghĩa với đúng: khi $O$ chỉ xuất hiện ở bước $T$ thì credit assignment khó hơn, nên hiệu quả của critic và exploration trở nên quan trọng hơn.
