"""Extract all numbered paper equations and add a Vietnamese symbol reference."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'paper-eng.tex').read_text(encoding='utf-8')
blocks=re.findall(r'\\begin\{equation\}(.*?)\\end\{equation\}',source,re.S)
assert len(blocks)==33, 'Paper equation count changed; review the index before regenerating.'
titles=[
 'Mô hình quan sát ECG', 'Phân phối khuếch tán thuận một bước',
 'Lấy mẫu trực tiếp ở bước t', 'Lịch phương sai bậc hai',
 'Lấy mẫu mức khuếch tán liên tục và tạo trạng thái nhiễu',
 'Dự đoán nhiễu Gaussian', 'Ước lượng ECG tham chiếu',
 'Phân phối khuếch tán ngược DDPM', 'Trung bình của bước ngược DDPM',
 'Ghép đầu vào theo chiều kênh', 'Luồng tính toán encoder–decoder',
 'Tổng hợp đặc trưng đa tỉ lệ trong HNF', 'Instance normalization trên một nửa số kênh',
 'Đầu ra khối HNF và nhánh residual', 'Embedding hình sin của mức khuếch tán',
 'Sinh hệ số điều chế FiLM', 'Điều chế đặc trưng bằng FiLM',
 'Self-attention trong từng head', 'Ghép các head và chiếu đầu ra',
 'Loss L1 dự đoán nhiễu trong miền thời gian', 'Sai số phổ STFT tương đối',
 'Sự khuếch đại sai số dự đoán nhiễu khi tái tạo ECG',
 'Trọng số theo diffusion SNR và loss phổ', 'Loss tổng thời gian–tần số',
 'Ước lượng nhiễu, ECG và độ lệch chuẩn trong DDIM', 'Cập nhật trạng thái DDIM',
 'Trộn BW/EM/MA và điều chỉnh cường độ', 'Chuẩn hóa bằng biên độ noisy input',
 'Cập nhật EMA', 'SSD, RMSE và MAD', 'PRD với năng lượng tham chiếu đã trừ trung bình',
 'Cosine similarity', 'SNR đầu vào, SNR đầu ra và mức cải thiện SNR',
]
groups=[('1. Dữ liệu, nhiễu và chuẩn hóa',[1,27,28]),
        ('2. Conditional DDPM: quá trình thuận và ngược',[2,3,4,5,6,7,8,9]),
        ('3. Mạng HNF–FiLM 1D U-Net',[10,11,12,13,14,15,16,17,18,19]),
        ('4. Hàm mất mát thời gian–tần số',[20,21,22,23,24]),
        ('5. Lấy mẫu DDIM',[25,26]),('6. Cập nhật trọng số EMA',[29]),
        ('7. Đánh giá chất lượng phục hồi',[30,31,32,33])]
out=[r'''# Tổng hợp công thức trong paper-eng.tex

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
''']
macros={'Concat':'Concat','Conv':'Conv1D','IN':'IN','ReLU':'ReLU','SiLU':'SiLU','softmax':'softmax','STFT':'STFT'}
seen=[]
for heading,indices in groups:
    out.append('## '+heading)
    for index in indices:
        block=blocks[index-1]
        label=re.findall(r'\\label\{([^}]+)\}',block)
        block=re.sub(r'\\label\{[^}]+\}','',block).strip()
        for cmd,name in macros.items(): block=re.sub(r'\\'+cmd+r'\b',lambda m:r'\operatorname{'+name+'}',block)
        out.extend(['### ('+str(index)+') '+titles[index-1], '\n$$\n'+block+'\n$$\n'])
        if label: out.append('Nhãn trong paper: `'+label[0]+'`.')
        seen.append(index)
assert sorted(seen)==list(range(1,34))
out.append(r'''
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
''')
target=ROOT/'output/paper-eng-formulas.md'
target.write_text('\n\n'.join(out)+'\n',encoding='utf-8')
print('Created',target)
print('Coverage: 33/33 numbered equations, plus inline definitions and aggregation formulas.')
