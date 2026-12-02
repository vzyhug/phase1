# Bài tập tính tay: khử nhiễu ECG bằng diffusion thu nhỏ

## Mục tiêu

Luyện các công thức chuẩn hóa, quá trình thêm nhiễu diffusion, dự đoán nhiễu, khôi phục tín hiệu sạch, tính chỉ số đánh giá và cập nhật trọng số.

Bài tập chỉ dùng **4 điểm tín hiệu, 2 mức diffusion và 2 lần cập nhật trọng số**. Đây là mô hình minh họa; U-Net thật được thay bằng một phép nhân đơn giản. Hai mức diffusion được tính riêng, không phải hai bước lấy mẫu ngược liên tiếp.

## Dữ liệu

Cho tín hiệu ECG sạch và tín hiệu quan sát:

$$
x=[2,-1,1,-2],\qquad y=[2,-2,2,-2].
$$

Trong đó, tín hiệu quan sát $y$ đóng vai trò điều kiện đầu vào của mô hình.

## Câu 1. Chuẩn hóa

Dùng cùng một hệ số lấy từ tín hiệu nhiễu:

$$
s=\max_i|y_i|,\qquad x_0=\frac{x}{s},\qquad c=\frac{y}{s}.
$$

**Yêu cầu:** Tính $s$, $x_0$ và $c$.

## Câu 2. Tạo tín hiệu ở hai mức diffusion

Cho:

$$
\bar\alpha_1=0.64,\qquad \bar\alpha_2=0.36,
\qquad \epsilon=[1,-1,1,1].
$$

Vector $\epsilon$ là một giá trị giả định của nhiễu Gaussian để thuận tiện tính tay; trong huấn luyện thực tế, nhiễu này được lấy mẫu ngẫu nhiên.

Tính riêng cho $t=1$ và $t=2$:

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon.
$$

**Yêu cầu:**

1. Tính $x_1$ và $x_2$.
2. Nhiễu $\epsilon$ có phải là nhiễu quan sát $y-x$ không? Giải thích.

## Câu 3. Mô phỏng dự đoán nhiễu

Thay U-Net bằng mô hình đơn giản:

$$
\hat\epsilon=w\,c,\qquad w_0=0.5.
$$

Mô hình minh họa này cố ý bỏ qua $x_t$ và timestep để dễ tính tay. Mạng diffusion thật nhận thêm những đầu vào này.

Loss miền thời gian:

$$
L_{\mathrm{time}}
=\frac14\sum_{i=1}^{4}|\hat\epsilon_i-\epsilon_i|.
$$

**Yêu cầu:** Tính $\hat\epsilon$ và $L_{\mathrm{time}}$ tại $w_0$.

## Câu 4. Khôi phục tín hiệu sạch

Với cùng dự đoán ở câu 3, tính:

$$
\hat x_0^{(t)}
=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}
{\sqrt{\bar\alpha_t}},
\qquad t\in\{1,2\}.
$$

Đưa về biên độ ban đầu:

$$
\hat x^{(t)}=s\,\hat x_0^{(t)}.
$$

**Yêu cầu:**

1. Tính $\hat x_0^{(1)}$, $\hat x_0^{(2)}$, $\hat x^{(1)}$ và $\hat x^{(2)}$.
2. Mức diffusion nào khuếch đại sai số dự đoán nhiễu mạnh hơn?
3. Dùng phép biến đổi đại số để kiểm tra hệ thức:

$$
\hat x_0^{(t)}-x_0
=\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}
\left(\epsilon-\hat\epsilon\right).
$$

## Câu 5. Tính các chỉ số đánh giá

Với mỗi $\hat x^{(t)}$, so sánh với tín hiệu sạch ban đầu $x$. Đặt:

$$
e_i=\hat x_i-x_i,\qquad
\bar x=\frac14\sum_{i=1}^{4}x_i.
$$

### SSD — tổng bình phương sai số

$$
SSD=\sum_{i=1}^{4}e_i^2.
$$

### RMSE — căn trung bình bình phương sai số

$$
RMSE=\sqrt{\frac{SSD}{4}}.
$$

### MAD — sai khác tuyệt đối lớn nhất

$$
MAD=\max_i|e_i|.
$$

Trong bài này, MAD là **maximum absolute difference**, không phải trung bình sai số tuyệt đối.

### PRD — dùng tín hiệu tham chiếu đã trừ trung bình

$$
PRD=100\sqrt{
\frac{\sum_{i=1}^{4}e_i^2}
{\sum_{i=1}^{4}(x_i-\bar x)^2}
}.
$$

### Cosine similarity

$$
Cosine=\frac{\sum_{i=1}^{4}x_i\hat x_i}
{\sqrt{\sum_{i=1}^{4}x_i^2}\sqrt{\sum_{i=1}^{4}\hat x_i^2}}.
$$

**Yêu cầu:** Điền bảng sau. Giữ ít nhất 4 chữ số thập phân trong các phép tính trung gian.

| Mức diffusion | SSD ↓ | RMSE ↓ | MAD ↓ | PRD (%) ↓ | Cosine ↑ |
|---|---|---|---|---|---|
| $t=1$ | | | | | |
| $t=2$ | | | | | |

Các chỉ số ở đây được tính cho một tín hiệu; chưa phải mean ± SD của cả tập dữ liệu.

## Câu 6. Thực hiện hai lần cập nhật trọng số

Để phần đạo hàm dễ làm, câu này **chỉ tối ưu $L_{\mathrm{time}}$**, chưa thêm loss STFT.

Cho learning rate $\eta=0.1$:

$$
\frac{\partial L_{\mathrm{time}}}{\partial w}
=\frac14\sum_{i=1}^{4}
\operatorname{sign}(wc_i-\epsilon_i)c_i,
$$

$$
w_{k+1}=w_k-\eta
\frac{\partial L_{\mathrm{time}}}{\partial w}.
$$

Quy ước $\operatorname{sign}(0)=0$. Giữ nguyên $c$ và $\epsilon$ trong cả hai lần cập nhật.

**Yêu cầu:**

1. Tính lần lượt $w_0\rightarrow w_1\rightarrow w_2$.
2. Tính lại $L_{\mathrm{time}}$ sau mỗi lần cập nhật.
3. Dùng $w_2$ làm lại câu 4 tại $t=2$.
4. Tính SSD mới và mức giảm SSD so với kết quả dùng $w_0$.

| Lần cập nhật $k$ | $w_k$ | $L_{\mathrm{time}}(w_k)$ | Gradient tại $w_k$ |
|---|---|---|---|
| 0 | 0.5 | | |
| 1 | | | |
| 2 | | | Không cần tính |

Hai lần cập nhật này chỉ minh họa tối ưu trọng số; không tương đương hai epoch huấn luyện U-Net thật.

## Câu 7. Hiểu trọng số loss tần số

Tính:

$$
\mathrm{SNR}_{\mathrm{diffusion}}(t)
=\frac{\bar\alpha_t}{1-\bar\alpha_t},
\qquad
\omega_t=\min\left(\mathrm{SNR}_{\mathrm{diffusion}}(t),1\right).
$$

Nếu loss tần số tương đối của một mẫu là $R_t$, đóng góp của nó vào tổng loss với $\lambda_{\mathrm{freq}}=0.1$ là:

$$
0.1\,\omega_t R_t.
$$

Với một mẫu và $\lambda_{\mathrm{time}}=1$, tổng loss minh họa là:

$$
L=L_{\mathrm{time}}+0.1\,\omega_t R_t.
$$

**Yêu cầu:**

1. Tính $\mathrm{SNR}_{\mathrm{diffusion}}(t)$ và $\omega_t$ ở hai timestep.
2. Tính hệ số đứng trước $R_t$ ở mỗi timestep.
3. Giải thích vì sao timestep có nhiễu diffusion mạnh hơn được giảm trọng số.

Lưu ý: SNR diffusion ở câu này mô tả quá trình thêm nhiễu vào $x_0$; đây không phải chỉ số output SNR dùng để đánh giá tín hiệu ECG sau khử nhiễu. Bài tập chưa yêu cầu tính STFT hoặc đạo hàm loss tần số bằng tay.
