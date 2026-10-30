# Tổng hợp công thức trong paper-eng.tex

Tài liệu tổng hợp **đủ 33 khối công thức được đánh số trong bản paper hiện tại**.
Các công thức được sắp theo nhóm; số trong ngoặc giữ đúng thứ tự công thức của paper.
Phần cuối bổ sung các định nghĩa được viết trong văn bản và công thức tổng hợp bảng.
Đây là bản tham chiếu riêng; không thay đổi nội dung paper.

## Ký hiệu chính

| Ký hiệu | Ý nghĩa |
|---|---|
| $x_0$ | ECG tham chiếu trước khi cộng artifact tổng hợp |
| $y$ | ECG quan sát đã bị nhiễu BW/EM/MA |
| $x_t$, $x_s$ | Trạng thái ECG đã thêm Gaussian noise trong diffusion |
| $\epsilon$, $\hat\epsilon$ | Nhiễu Gaussian thực và nhiễu do mạng dự đoán |
| $\epsilon_\theta$ | Mạng dự đoán nhiễu, tham số $\theta$ |
| $n_{\mathrm{mix}}$, $\kappa$ | Dạng sóng artifact hỗn hợp và hệ số nhân artifact |
| $q$ | Hệ số cường độ artifact theo tỉ lệ peak-to-peak; không phải SNR dB |
| $t$, $T$ | Chỉ số bước diffusion và tổng số bước; $T=50$ |
| $s$ | Hệ số tín hiệu liên tục dùng để điều kiện hóa mạng |
| $\beta_t$, $\alpha_t$, $\bar\alpha_t$ | Phương sai diffusion, hệ số giữ tín hiệu và tích lũy của hệ số này |
| $L$, $B$ | Chiều dài đoạn ECG và kích thước batch |
| $\mathcal H,\mathcal F,\mathcal A$ | HNF, FiLM và self-attention |
| $\mathcal D,\mathcal U,\mathcal R$ | Downsampling, upsampling và ánh xạ residual |
| $P$ | Số phần tử phổ STFT trong một mẫu |
| $\eta$ | Tham số ngẫu nhiên của DDIM; thí nghiệm chính dùng $\eta=0$ |
| $x,\hat x,e$ | Tham chiếu, dự đoán cuối cùng và sai số khi tính metric |

**Phân biệt:** Gaussian noise trong diffusion khác artifact BW/EM/MA. Ký hiệu
$q(x_t\mid x_{t-1})$ là một phân phối xác suất; $q$ trong công thức trộn nhiễu
là hệ số cường độ. Hệ số chuẩn hóa $a_i$ khác các hệ số pha trộn $a_1,a_2$.

Benchmark chính dùng $L=3600$, $f_s=360\,\mathrm{Hz}$, tương ứng 10 giây.
Ba đối chứng được chấm riêng trên $L=3584$. Các phương trình diffusion và loss
áp dụng trong miền đã chuẩn hóa; metric cuối cùng áp dụng sau khi hoàn nguyên biên độ.


## 1. Dữ liệu, nhiễu và chuẩn hóa

### (1) Mô hình quan sát ECG


$$
y=x_0+\kappa n_{\mathrm{mix}},
$$


Nhãn trong paper: `eq:observation`.

### (27) Trộn BW/EM/MA và điều chỉnh cường độ


$$
\begin{aligned}
 n_{\mathrm{mix}}={}&\frac{a_1n_{\mathrm{BW}}+(100-a_1)
       [a_2n_{\mathrm{EM}}+(100-a_2)n_{\mathrm{MA}}]}{100},\\
 \kappa={}&q\,\frac{\operatorname{ptp}(x_0)}{\operatorname{ptp}(n_{\mathrm{mix}})},\\
 q\in{}&\{0.20,0.21,\ldots,1.99\},
 \end{aligned}
$$


Nhãn trong paper: `eq:mix`.

### (28) Chuẩn hóa bằng biên độ noisy input


$$
a_i=\max(\|y_i\|_{\infty},10^{-8}),\quad
 x'_{0,i}=x_{0,i}/a_i,\quad y'_i=y_i/a_i.
$$


Nhãn trong paper: `eq:normalization`.

## 2. Conditional DDPM: quá trình thuận và ngược

### (2) Phân phối khuếch tán thuận một bước


$$
q(x_t\mid x_{t-1})=
 \mathcal{N}\!\left(\sqrt{\alpha_t}x_{t-1},\beta_t I\right).
$$


### (3) Lấy mẫu trực tiếp ở bước t


$$
x_t=\sqrt{\bar\alpha_t}x_0+
 \sqrt{1-\bar\alpha_t}\epsilon,\quad \epsilon\sim\mathcal{N}(0,I).
$$


Nhãn trong paper: `eq:forward`.

### (4) Lịch phương sai bậc hai


$$
\beta_t=\left[\sqrt{\beta_{\min}}+\frac{t-1}{T-1}
 \left(\sqrt{\beta_{\max}}-\sqrt{\beta_{\min}}\right)\right]^2.
$$


Nhãn trong paper: `eq:beta`.

### (5) Lấy mẫu mức khuếch tán liên tục và tạo trạng thái nhiễu


$$
\begin{aligned}
 s&\sim\mathcal{U}\!\left(\sqrt{\bar\alpha_t},\sqrt{\bar\alpha_{t-1}}\right),\\
 x_s&=s x_0+\sqrt{1-s^2}\epsilon.
 \end{aligned}
$$


Nhãn trong paper: `eq:continuous`.

### (6) Dự đoán nhiễu Gaussian


$$
\hat\epsilon=\epsilon_\theta(x_s,y,s).
$$


Nhãn trong paper: `eq:prediction`.

### (7) Ước lượng ECG tham chiếu


$$
\hat x_0=\frac{x_s-\sqrt{1-s^2}\hat\epsilon}{s}.
$$


Nhãn trong paper: `eq:x0`.

### (8) Phân phối khuếch tán ngược DDPM


$$
p_\theta(x_{t-1}\mid x_t,y)=
 \mathcal{N}\!\left(\mu_\theta(x_t,y,t),\tilde\beta_t I\right),
$$


### (9) Trung bình của bước ngược DDPM


$$
\mu_\theta=\frac{1}{\sqrt{\alpha_t}}
 \left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
 \epsilon_\theta(x_t,y,\sqrt{\bar\alpha_t})\right),
$$


## 3. Mạng HNF–FiLM 1D U-Net

### (10) Ghép đầu vào theo chiều kênh


$$
h_0=\operatorname{Concat}(x_s,y)\in\mathbb{R}^{B\times2\times L},
$$


### (11) Luồng tính toán encoder–decoder


$$
\begin{aligned}
 e_1&=\mathcal{F}_1(\mathcal{H}_1(h_0),s),\\
 e_l&=\mathcal{F}_l\bigl(\mathcal{H}_l(\mathcal{D}_{l-1}(e_{l-1})),s\bigr),
       \quad l=2,3,4,\\
 d_4&=\mathcal{A}(e_4),\\
 d_l&=\mathcal{H}^{\mathrm{dec}}_l
       \bigl(\operatorname{Concat}(\mathcal{U}_l(d_{l+1}),e_l)\bigr),
       \quad l=3,2,1,\\
 \hat\epsilon&=\Conv_1(d_1),
 \end{aligned}
$$


Nhãn trong paper: `eq:unet`.

### (12) Tổng hợp đặc trưng đa tỉ lệ trong HNF


$$
z=\Conv_1\!\left(\Concat_{k\in\mathcal{K}}\Conv_k(h)\right).
$$


Nhãn trong paper: `eq:multiscale`.

### (13) Instance normalization trên một nửa số kênh


$$
\operatorname{IN}(z_a)_{c,\ell}=\frac{z_{a,c,\ell}-\mu_c}{\sqrt{v_c+\delta}},
$$


Nhãn trong paper: `eq:in`.

### (14) Đầu ra khối HNF và nhánh residual


$$
\mathcal{H}(h)=\operatorname{ReLU}\!\left(\operatorname{Concat}(\operatorname{IN}(z_a),z_b)\right)+\mathcal{R}(h),
$$


Nhãn trong paper: `eq:hnf`.

### (15) Embedding hình sin của mức khuếch tán


$$
\begin{aligned}
 \omega_j&=10000^{-j/(m-1)},\\
 e(s)&=[\sin(s\omega_0),\ldots,\sin(s\omega_{m-1}),\\
     &\hspace{8mm}\cos(s\omega_0),\ldots,\cos(s\omega_{m-1})].
 \end{aligned}
$$


### (16) Sinh hệ số điều chế FiLM


$$
[\gamma_l(s),\xi_l(s)]=\operatorname{SiLU}(W_l e(s)+b_l).
$$


### (17) Điều chế đặc trưng bằng FiLM


$$
\mathcal{F}_l(h,s)=h\odot[1+\gamma_l(s)]+\xi_l(s),
$$


Nhãn trong paper: `eq:film`.

### (18) Self-attention trong từng head


$$
A_h=\operatorname{softmax}\!\left(\frac{Q_h K_h^{\mathsf{T}}}{\sqrt{d_h}}\right),
 \qquad O_h=A_hV_h.
$$


### (19) Ghép các head và chiếu đầu ra


$$
\mathcal{A}(e_4)=\Conv_1\!\left(\Concat_{h=1}^{H}O_h\right),
$$


Nhãn trong paper: `eq:attention`.

## 4. Hàm mất mát thời gian–tần số

### (20) Loss L1 dự đoán nhiễu trong miền thời gian


$$
\mathcal{L}_{\epsilon}=\mathbb{E}_{x_0,y,s,\epsilon}
 \left[\frac{1}{L}\sum_{\ell=1}^{L}|\epsilon_\ell-\hat\epsilon_\ell|\right].
$$


Nhãn trong paper: `eq:timeloss`.

### (21) Sai số phổ STFT tương đối


$$
r_f=\frac{\frac{1}{P}\|M(\hat x_0)-M(x_0)\|_F^2}
 {\max\!\left(\frac{1}{P}\|M(x_0)\|_F^2,\delta_f\right)},
$$


Nhãn trong paper: `eq:relative`.

### (22) Sự khuếch đại sai số dự đoán nhiễu khi tái tạo ECG


$$
\hat x_0-x_0=-\frac{\sqrt{1-s^2}}{s}\,\Delta\epsilon.
$$


### (23) Trọng số theo diffusion SNR và loss phổ


$$
w(s)=\min\!\left(\frac{s^2}{\max(1-s^2,10^{-6})},1\right),
 \quad\mathcal{L}_f=\mathbb{E}[w(s)r_f].
$$


Nhãn trong paper: `eq:weight`.

### (24) Loss tổng thời gian–tần số


$$
\mathcal{L}=\lambda_{\epsilon}\mathcal{L}_{\epsilon}+\lambda_f\mathcal{L}_f,
 \quad\lambda_{\epsilon}=1,\quad\lambda_f=0.1.
$$


Nhãn trong paper: `eq:total`.

## 5. Lấy mẫu DDIM

### (25) Ước lượng nhiễu, ECG và độ lệch chuẩn trong DDIM


$$
\begin{aligned}
 \hat\epsilon_t&=\epsilon_\theta(x_t,y,\sqrt{\bar\alpha_t}),\\
 \hat x_0^{(t)}&=\frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon_t}
                         {\sqrt{\bar\alpha_t}},\\
 \sigma_{t,t'}&=\eta\sqrt{\frac{1-\bar\alpha_{t'}}{1-\bar\alpha_t}}
                  \sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t'}}}.
 \end{aligned}
$$


### (26) Cập nhật trạng thái DDIM


$$
\begin{aligned}
 x_{t'}={}&\sqrt{\bar\alpha_{t'}}\hat x_0^{(t)}
       +\sqrt{1-\bar\alpha_{t'}-\sigma_{t,t'}^2}\hat\epsilon_t\\
       &+\sigma_{t,t'}z,\qquad z\sim\mathcal{N}(0,I).
 \end{aligned}
$$


Nhãn trong paper: `eq:ddim`.

## 6. Cập nhật trọng số EMA

### (29) Cập nhật EMA


$$
\theta^{\mathrm{EMA}}_k=\rho\theta^{\mathrm{EMA}}_{k-1}+(1-\rho)\theta_k,
 \qquad\rho=0.9.
$$


## 7. Đánh giá chất lượng phục hồi

### (30) SSD, RMSE và MAD


$$
\begin{aligned}
 \mathrm{SSD}&=\sum_{\ell=1}^{L}e_\ell^2,\\
 \mathrm{RMSE}&=\sqrt{\frac{1}{L}\sum_{\ell=1}^{L}e_\ell^2},\\
 \mathrm{MAD}&=\max_{\ell}|e_\ell|.
 \end{aligned}
$$


### (31) PRD với năng lượng tham chiếu đã trừ trung bình


$$
\mathrm{PRD}=100\sqrt{\frac{\sum_\ell e_\ell^2}{\sum_\ell(x_\ell-\bar x)^2}},\qquad
 \bar x=\frac{1}{L}\sum_{\ell=1}^{L}x_\ell.
$$


Nhãn trong paper: `eq:prd`.

### (32) Cosine similarity


$$
\mathrm{CosSim}=\frac{\sum_\ell x_\ell\hat x_\ell}
 {\sqrt{\sum_\ell x_\ell^2}\sqrt{\sum_\ell\hat x_\ell^2}}.
$$


### (33) SNR đầu vào, SNR đầu ra và mức cải thiện SNR


$$
\begin{aligned}
 \mathrm{SNR}_{\mathrm{out}}&=10\log_{10}
    \frac{\sum_\ell x_\ell^2}{\sum_\ell (x_\ell-\hat x_\ell)^2},\\
 \mathrm{SNR}_{\mathrm{in}}&=10\log_{10}
    \frac{\sum_\ell x_\ell^2}{\sum_\ell (x_\ell-y_\ell)^2},\\
 \Delta\mathrm{SNR}&=\mathrm{SNR}_{\mathrm{out}}-\mathrm{SNR}_{\mathrm{in}}.
 \end{aligned}
$$



## 8. Định nghĩa và cấu hình đi kèm

### Tích lũy hệ số diffusion và phương sai bước ngược

$$
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{j=1}^{t}\alpha_j,\qquad \bar\alpha_0=1.
$$

$$
\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
$$

Lịch phương sai dùng $\beta_{\min}=10^{-4}$, $\beta_{\max}=0.5$, $T=50$.
Mẫu số $s$ khi khôi phục ECG được chặn dưới tại $10^{-6}$ để ổn định số học.

### Các định nghĩa trong HNF và attention

$$
\mathcal K=\{3,5,9,15\},\qquad
\mu_c=\frac{1}{L_h}\sum_{\ell=1}^{L_h}z_{a,c,\ell},\qquad
v_c=\frac{1}{L_h}\sum_{\ell=1}^{L_h}(z_{a,c,\ell}-\mu_c)^2.
$$

$L_h$ là chiều dài đặc trưng tại khối đang xét. Hai biểu thức trung bình/phương sai
ở đây khai triển ý nghĩa của $\mu_c,v_c$ trong phương trình (13).

$$
\mathcal R(h)=
\begin{cases}
h,&\text{nếu số kênh không đổi},\\
\operatorname{Conv1D}_{1}(h),&\text{nếu cần đổi số kênh}.
\end{cases}
$$

$$
C=80,\quad (C,2C,4C,8C)=(80,160,320,640),\quad
L_b=L/8=450,\quad H=4,\quad d_h=640/H=160.
$$

Embedding FiLM có 128 chiều, tức $m=64$ tần số sin/cos.

### Phổ STFT và sai số nhiễu

$$
M(x)=|\operatorname{STFT}(x)|,\qquad
\Delta\epsilon=\hat\epsilon-\epsilon,\qquad \delta_f=10^{-6}.
$$

STFT dùng cửa sổ Hann, FFT 128, hop 64. Loss thời gian là L1 trên **nhiễu Gaussian**,
không phải L1 trực tiếp giữa ECG tham chiếu và ECG phục hồi. Loss phổ dùng
magnitude STFT, không trực tiếp ràng buộc pha. Trọng số $w(s)$ trong (23) dựa trên
**diffusion SNR**, khác SNR của ECG đã cộng artifact.

### Lịch bước DDIM và điều kiện kết thúc

$$
\tau_j=\left\lfloor T(j/S)^2\right\rfloor,\qquad j=0,\ldots,S.
$$

$$
t'=0:\quad \bar\alpha_0=1,\quad \sigma_{t,0}=0.
$$

Thí nghiệm chính dùng $S=50$, $\eta=0$ và một lần lấy mẫu. Với cùng Gaussian
khởi tạo, $\eta=0$ cho cập nhật xác định. Đổi Gaussian khởi tạo vẫn có thể đổi kết quả.
Phép lấy phần nguyên có thể tạo các mốc thời gian lặp.

### Peak-to-peak và hoàn nguyên biên độ

$$
\operatorname{ptp}(u)=\max(u)-\min(u),\qquad
\hat x_{0,i}=a_i\hat x'_{0,i}.
$$

Các hệ số $a_1,a_2$ trong (27) lấy trong $\{0,\ldots,100\}$.
Giữ nguyên dấu ngoặc và vị trí chia 100 của công thức trộn; không tự đổi nó thành
công thức trộn lồi khác. Hệ số $q$ có các mức 0.20–1.99, bước 0.01.

## 9. Tổng hợp metric theo mức nhiễu

Các công thức sau **khai triển cách tổng hợp kết quả** đã mô tả bằng lời trong paper,
không phải các phương trình được đánh số riêng trong bài.

Với một metric $m_i$ của đoạn thứ $i$, nhóm mức nhiễu $\mathcal B_k$ có $N_k$ đoạn:

$$
\bar m_k=\frac{1}{N_k}\sum_{i\in\mathcal B_k}m_i,\qquad
s_{m,k}=\sqrt{\frac{1}{N_k-1}\sum_{i\in\mathcal B_k}(m_i-\bar m_k)^2}.
$$

Mỗi ô bảng báo cáo $\bar m_k\pm s_{m,k}$; đây là mean ± sample SD, không phải
khoảng tin cậy. Metric được tính trên **từng đoạn trước**, rồi mới lấy trung bình.

| Nhóm | Khoảng q | Số cặp test |
|---|---|---:|
| 1 | $[0.2,0.6)$ | 1077 |
| 2 | $[0.6,1.0)$ | 1172 |
| 3 | $[1.0,1.5)$ | 1381 |
| 4 | $[1.5,2.0]$ | 1382 |

Trung bình toàn bộ test là trung bình **có trọng số theo số đoạn**:

$$
\bar m=\frac{\sum_{k=1}^{4}N_k\bar m_k}{\sum_{k=1}^{4}N_k},\qquad
\sum_{k=1}^{4}N_k=5012.
$$

### Lưu ý khi đọc các chỉ số

- SSD, RMSE, MAD và PRD: thấp hơn tốt hơn. CosSim, SNR_out và ΔSNR: cao hơn tốt hơn.
- MAD trong bài là **maximum absolute difference**, không phải mean absolute difference.
- PRD dùng năng lượng ECG tham chiếu **đã trừ trung bình**, không dùng năng lượng prediction.
- Trên một đoạn có cùng L: $\mathrm{RMSE}_i=\sqrt{\mathrm{SSD}_i/L}$.
  Nhưng trung bình các RMSE không bằng căn của trung bình SSD chia L nói chung:

$$
\frac1N\sum_i\sqrt{\frac{\mathrm{SSD}_i}{L}}
\ne \sqrt{\frac{\frac1N\sum_i\mathrm{SSD}_i}{L}}.
$$

- Không gộp thứ hạng các mô hình chấm 3584 điểm với nhóm chấm 3600 điểm.
- Các bảng theo q phân tầng các đoạn test có sẵn, không phải tăng q nhiều lần trên cùng một đoạn.

