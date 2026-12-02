# Báo cáo phân tích Fig. 4: Hàm mất mát đa miền

## 1. Mục đích của hình

Fig. 4 minh họa cách hàm mất mát của mô hình HNF-FiLM 1D U-Net kết hợp hai mục tiêu huấn luyện:

1. **Dự đoán nhiễu trong miền thời gian**: mạng học cách ước lượng nhiễu Gaussian đã được thêm vào tín hiệu trong quá trình khuếch tán.
2. **Khôi phục đặc trưng phổ trong miền thời gian–tần số**: phổ biên độ STFT của tín hiệu ECG tái tạo được so sánh với phổ biên độ của ECG sạch.

Hai mục tiêu này bổ sung cho nhau. Thành phần dự đoán nhiễu là mục tiêu cốt lõi của diffusion model; thành phần phổ bổ sung áp lực để tín hiệu tái tạo có đặc trưng tần số gần với ECG tham chiếu. Trọng số phụ thuộc mức khuếch tán điều chỉnh đóng góp của thành phần phổ, đặc biệt ở những mức mà sai số dự đoán nhiễu có thể bị khuếch đại mạnh khi chuyển về miền ECG.

![Fig. 4. Minh họa cơ chế của hàm mất mát đa miền](loss.png)

Hình này là một **minh họa cơ chế toán học**. Sai số dự đoán nhiễu được mô phỏng và giữ cố định giữa các mức khuếch tán. Vì vậy, các đường cong không phải lịch sử loss trong quá trình train, không phải đầu ra của một checkpoint và không phải kết quả thống kê trên tập kiểm tra.

## 2. Ký hiệu và quá trình khuếch tán

Ký hiệu được dùng trong phần này:

| Ký hiệu | Ý nghĩa |
|---|---|
| $x_0$ | ECG sạch làm tín hiệu tham chiếu |
| $x_s$ | Trạng thái tín hiệu tại mức khuếch tán $s$ |
| $s$ | Hệ số mức khuếch tán trong khoảng từ 0 đến 1 |
| $\epsilon$ | Nhiễu Gaussian thật được lấy mẫu trong quá trình huấn luyện |
| $\hat{\epsilon}$ | Nhiễu do mạng $\epsilon_\theta$ dự đoán |
| $\Delta\epsilon=\hat{\epsilon}-\epsilon$ | Sai số dự đoán nhiễu |
| $\hat{x}_0$ | ECG sạch được ước lượng từ trạng thái khuếch tán và nhiễu dự đoán |
| $M(x)=|\operatorname{STFT}(x)|$ | Biên độ STFT của tín hiệu $x$ |
| $r_f$ | Sai số phổ tương đối của một mẫu |
| $w(s)$ | Trọng số phổ phụ thuộc mức khuếch tán |

Trong cách tham số hóa được sử dụng, trạng thái khuếch tán thuận có dạng:

$$
x_s=sx_0+\sqrt{1-s^2}\,\epsilon.
$$

Khi $s$ nhỏ, thành phần tín hiệu sạch $sx_0$ nhỏ và thành phần Gaussian $\sqrt{1-s^2}\epsilon$ lớn hơn tương đối. Khi $s$ tiến gần 1, trạng thái chứa nhiều tín hiệu sạch hơn và ít nhiễu Gaussian hơn. Ở đây $s$ mô tả **mức khuếch tán nội bộ của mô hình**; nó không phải cường độ nhiễu BW, EM, MA được thêm vào ECG trong thí nghiệm và cũng không phải $\mathrm{SNR}_{in}$ của tín hiệu kiểm tra.

## 3. Hai thành phần của hàm mất mát

### 3.1. Loss dự đoán nhiễu trong miền thời gian

Mạng nhận trạng thái khuếch tán $x_s$, ECG quan sát dùng làm điều kiện và mức $s$, rồi dự đoán nhiễu $\hat{\epsilon}$. Thành phần loss thời gian được tính bằng sai số tuyệt đối trung bình:

$$
\ell_{\epsilon}
=\frac{1}{L}\sum_{\ell=1}^{L}
|\epsilon_{\ell}-\hat{\epsilon}_{\ell}|,
\qquad
\mathcal{L}_{\epsilon}=\mathbb{E}[\ell_{\epsilon}].
$$

Trong đó $L$ là số điểm thời gian của mẫu. Thành phần này đánh giá việc mạng dự đoán nhiễu Gaussian đúng đến đâu. Nó **không trực tiếp so sánh** $\hat{x}_0$ với ECG sạch trong miền thời gian. Sai số dự đoán nhiễu được ký hiệu $\Delta\epsilon=\hat{\epsilon}-\epsilon$; dấu của nó không ảnh hưởng đến loss tuyệt đối, nhưng có ảnh hưởng đến dấu của sai số tái tạo.

### 3.2. Sai số phổ tương đối

Để đánh giá đặc trưng phổ, paper lấy biên độ STFT của ECG sạch và ECG tái tạo:

$$
M(x)=|\operatorname{STFT}(x)|.
$$

STFT dùng cửa sổ Hann, kích thước FFT 128, bước dịch 64 mẫu và mở rộng phản xạ ở biên trong chế độ STFT căn giữa. Với $P$ là số phần tử phổ, sai số phổ tương đối của một mẫu là:

$$
r_f=
\frac{\frac{1}{P}\left\|M(\hat{x}_0)-M(x_0)\right\|_F^2}
{\max\!\left(\frac{1}{P}\left\|M(x_0)\right\|_F^2,\delta_f\right)},
\qquad \delta_f=10^{-6}.
$$

Tử số đo bình phương sai khác giữa hai phổ biên độ. Mẫu số chuẩn hóa sai khác theo năng lượng phổ của tín hiệu tham chiếu, giúp diễn giải sai số theo quy mô tín hiệu và tránh chia cho một năng lượng gần 0 nhờ hằng số ổn định $\delta_f$. Thành phần phổ tổng hợp trên batch và các mức khuếch tán sau khi đã áp dụng trọng số.

Đây là loss trên **biên độ STFT**, không phải loss trực tiếp trên pha STFT. Vì vậy, nó khuyến khích sự phù hợp về năng lượng phổ theo thời gian và tần số, nhưng không tự nó áp đặt pha chính xác hoặc định vị riêng các mốc sinh lý như đỉnh R, sóng P, sóng T hay ranh giới QRS.

### 3.3. Vì sao cần trọng số theo $s$?

Từ phép ước lượng lại tín hiệu sạch, sai số tái tạo liên hệ với sai số dự đoán nhiễu như sau:

$$
\hat{x}_0-x_0
=-\frac{\sqrt{1-s^2}}{s}\,\Delta\epsilon.
$$

Độ lớn hệ số khuếch đại là:

$$
a(s)=\frac{\sqrt{1-s^2}}{s}.
$$

Khi $s$ giảm về gần 0, $a(s)$ tăng mạnh. Do đó, cùng một sai số $\Delta\epsilon$ có thể tạo ra sai số tái tạo ECG lớn ở mức khuếch tán thấp. Paper dùng diffusion SNR:

$$
\operatorname{SNR}_{diff}(s)=\frac{s^2}{1-s^2},
$$

và định nghĩa trọng số phổ đã chặn trên:

$$
w(s)=\min\!\left(\frac{s^2}{\max(1-s^2,10^{-6})},1\right),
\qquad
\mathcal{L}_f=\mathbb{E}[w(s)r_f].
$$

Trước khi áp dụng phép chặn trên, $w(s)$ là nghịch đảo bình phương của hệ số khuếch đại sai số tái tạo:

$$
\frac{1}{a(s)^2}=\frac{s^2}{1-s^2}.
$$

Vì vậy, trọng số làm giảm đóng góp phổ tại các mức có khuếch đại sai số lớn. Khi $s\geq 1/\sqrt{2}\approx0.707$, tỷ số $s^2/(1-s^2)$ đạt ít nhất 1 nên $w(s)$ bị chặn ở 1. Khi $s$ nhỏ hơn ngưỡng đó, trọng số tăng theo $s$.

Ở mức $s=0.35$ được dùng cho panel (c):

$$
w(0.35)=\frac{0.35^2}{1-0.35^2}
\approx 0.1396.
$$

Do hệ số phổ trong loss tổng còn là $\lambda_f=0.1$, đóng góp phổ tại mức này được nhân tổng cộng khoảng $0.1\times0.1396=0.014$. Tức đường phổ đã cân chỉ bằng khoảng 14% đường phổ chưa cân tại $s=0.35$. Điều đó **không có nghĩa loss phổ bị tắt**; loss phổ vẫn được tính, chỉ có ảnh hưởng nhỏ hơn tại mức này.

### 3.4. Loss tổng

Hai thành phần được kết hợp như sau:

$$
\mathcal{L}
=\lambda_{\epsilon}\mathcal{L}_{\epsilon}
+\lambda_f\mathcal{L}_f,
\qquad
\lambda_{\epsilon}=1,\quad \lambda_f=0.1.
$$

Do đó, loss phổ đóng góp dưới dạng $0.1w(s)r_f$, còn loss nhiễu có hệ số 1. Trọng số $0.1$ đặt quy mô tương đối của mục tiêu phổ so với mục tiêu dự đoán nhiễu; $w(s)$ tiếp tục điều chỉnh mục tiêu phổ theo mức khuếch tán.

## 4. Phân tích Fig. 4 theo từng panel

### Panel (a): Noise error

Trục ngang là thời gian (giây), trục dọc là $\Delta\epsilon$. Đường biểu diễn dao động quanh 0, có cấu trúc dao động lặp lại và một số biên độ lớn hơn khoảng 4–5 giây. Panel này mô tả sai khác giữa nhiễu Gaussian mạng dự đoán và nhiễu Gaussian mục tiêu.

Điểm then chốt là sai số được **mô phỏng và giữ cố định theo $s$** trong minh họa. Vì vậy, dạng sóng không cho biết một checkpoint thực tế dự đoán sai bao nhiêu trên từng mức $s$. Trung bình độ lớn của đường này tương ứng với $\ell_{\epsilon}$ và được thể hiện bằng đường chấm đỏ ở panel (d).

Đường này cũng không phải tín hiệu nhiễu ECG như BW, EM hay MA. Các nhiễu đó là nhiễu quan sát được thêm vào dữ liệu; còn $\epsilon$ ở đây là nhiễu Gaussian ẩn dùng trong quá trình khuếch tán.

### Panel (b): Reconstruction error

Panel (b) biểu diễn $|\hat{x}_0-x_0|$ như một bản đồ theo thời gian và mức khuếch tán. Trục ngang vẫn là thời gian, trục dọc là $s$, còn thang màu bên phải biểu thị độ lớn sai số ECG tái tạo.

Các vệt màu đậm xuất hiện ở vùng $s$ thấp. Đây là hệ quả của hệ số $\sqrt{1-s^2}/s$ trong công thức sai số tái tạo: tại mức thấp, sai số dự đoán nhiễu cố định bị khuếch đại. Khi $s$ tăng, hệ số này giảm và sai số tái tạo yếu đi. Các vệt dọc đậm hơn tại một số thời điểm xuất phát từ những điểm có $|\Delta\epsilon|$ lớn trong panel (a).

Đường gạch ngang tại $s=0.35$ đánh dấu mức dùng để lập bản đồ STFT trong panel (c). Nó chỉ là mức lấy ví dụ trong hình, không phải ngưỡng phân loại, điểm bắt đầu hoạt động của loss hay cường độ nhiễu thực nghiệm.

### Panel (c): STFT error

Panel (c) là bản đồ sai số phổ tại đúng mức $s=0.35$. Trục ngang là thời gian, trục đứng là tần số (Hz), và màu sáng hơn biểu thị vùng sai khác phổ chuẩn hóa lớn hơn. Bản đồ cho thấy sai số có cấu trúc theo cả hai chiều thời gian và tần số, thay vì phân bố đồng đều.

Trong hình, vùng sai khác nổi bật nằm ở dải tần thấp, khoảng dưới 5 Hz, kéo dài qua nhiều thời điểm. Một vùng cục bộ khác xuất hiện khoảng 40–50 Hz gần thời điểm 4–5 giây. Các vùng này cho biết tại đâu phổ biên độ tái tạo khác phổ tham chiếu nhiều hơn trong ví dụ minh họa. Trung bình sai số của bản đồ tạo thành $r_f$.

Không nên diễn giải bản đồ này như một phép chẩn đoán về dải bệnh lý hoặc bằng chứng rằng mô hình loại bỏ một loại nhiễu cụ thể. Đây là sai số giữa phổ biên độ của ECG tái tạo và ECG sạch trong một minh họa, không phải phổ nhiễu đầu vào. Nó cũng không mô tả trực tiếp sai lệch pha.

### Panel (d): Loss components

Trục ngang là mức khuếch tán $s$. Trục đứng là loss ở thang logarit, cần thiết để quan sát các đường có độ lớn khác nhau. Các đường gồm:

- **Đường chấm đỏ $\ell_{\epsilon}$:** loss dự đoán nhiễu trong miền thời gian. Với sai số minh họa được giữ cố định, đường này gần như không đổi theo $s$.
- **Đường cam đứt nét $0.1r_f$:** thành phần phổ có hệ số $\lambda_f=0.1$ nhưng chưa nhân trọng số $w(s)$. Đây là đường tham khảo để thấy tác động của phép cân.
- **Đường xanh $0.1w(s)r_f$:** thành phần phổ sau khi đã cân theo mức khuếch tán. Tại $s$ thấp, nó thấp hơn đường cam rõ rệt; khi $s$ đạt vùng $w(s)=1$, hai đường trùng nhau.
- **Đường đen $\ell$:** tổng hai thành phần thực sự được cộng vào loss minh họa, tức $\ell_{\epsilon}+0.1w(s)r_f$.
- **Đường dọc chấm:** đánh dấu xấp xỉ ngưỡng $s=1/\sqrt{2}$, nơi trọng số chạm giới hạn trên 1.

Ở $s=0.35$, thành phần phổ cân chỉ bằng khoảng 14% thành phần phổ chưa cân. Ở các mức thấp hơn, trọng số còn nhỏ hơn. Nhờ đó, thành phần phổ không tăng quá mạnh tại nơi sai số dự đoán nhiễu có thể bị khuếch đại khi quy đổi về ECG. Khi $s$ đủ lớn, trọng số đạt 1 và loss phổ nhận toàn bộ hệ số $0.1$ của nó. Trong hình, đường tổng gần đường $\ell_{\epsilon}$ vì đóng góp phổ đã cân nhỏ hơn ở vùng được minh họa.

## 5. Diễn giải tổng thể

Fig. 4 trình bày một chuỗi lập luận:

1. Mạng có sai số dự đoán nhiễu $\Delta\epsilon$ như panel (a).
2. Sai số đó được chuyển thành sai số ECG tái tạo với hệ số phụ thuộc $s$; mức $s$ thấp có thể khuếch đại sai số như panel (b).
3. Sai số ECG tái tạo cũng được đánh giá trong miền phổ bằng sai khác biên độ STFT như panel (c).
4. Thành phần phổ được điều chỉnh bằng $w(s)$ rồi cộng với loss dự đoán nhiễu để tạo loss tổng như panel (d).

Như vậy, mục tiêu đa miền không thay thế loss dự đoán nhiễu. Nó bổ sung một mục tiêu phổ có trọng số, trong khi loss dự đoán nhiễu vẫn là thành phần chính của hàm mục tiêu. Cách cân theo $s$ được thiết kế để phù hợp với quan hệ truyền sai số từ dự đoán nhiễu sang ECG tái tạo.

## 6. Những điều hình cho thấy và không cho thấy

### Hình cho thấy

- Hai thành phần loss có ý nghĩa khác nhau: dự đoán nhiễu ở miền thời gian và sai số phổ tương đối ở miền thời gian–tần số.
- Sai số dự đoán nhiễu có thể bị khuếch đại ở mức khuếch tán thấp khi quy đổi sang sai số ECG.
- Trọng số $w(s)$ làm giảm ảnh hưởng của thành phần phổ tại các mức thấp và được chặn trên ở mức 1.
- Loss tổng là tổng có trọng số của loss dự đoán nhiễu và loss phổ.
- Bản đồ STFT giúp quan sát sai số tập trung ở thời điểm và dải tần nào trong ví dụ.

### Hình không chứng minh

- Không chứng minh đường loss đã hội tụ hay mô hình huấn luyện ổn định; đây không phải biểu đồ lịch sử huấn luyện.
- Không chứng minh mô hình đạt một mức chất lượng khử nhiễu cụ thể trên tập kiểm tra; đánh giá đó cần dựa vào các bảng và thí nghiệm tương ứng.
- Không chứng minh loss phổ không hoạt động. Thành phần này vẫn có mặt trong loss tổng, nhưng được giảm trọng số ở một số mức $s$.
- Không chứng minh pha STFT được bảo toàn, vì công thức dùng biên độ $|\operatorname{STFT}(x)|$.
- Không chứng minh trực tiếp rằng đỉnh R, sóng P, sóng T hoặc các khoảng ECG được bảo toàn hoàn toàn. Những kết luận này cần thêm phép đo hình thái hoặc đánh giá tác vụ lâm sàng.
- Không biểu diễn cường độ nhiễu BW, EM, MA hoặc SNR đầu vào của ECG. $s$ là mức trong quá trình khuếch tán Gaussian.
- Không phải kết quả dự đoán của checkpoint, vì $\Delta\epsilon$ được mô phỏng và cố định giữa các mức khuếch tán.

## 7. Cách trình bày trong báo cáo

Có thể mô tả Fig. 4 bằng đoạn sau:

> Fig. 4 minh họa cơ chế của hàm mất mát đa miền được sử dụng trong mô hình. Panel (a) biểu diễn sai số giữa nhiễu Gaussian dự đoán và nhiễu Gaussian mục tiêu trong miền thời gian. Khi chuyển sai số này thành sai số ECG tái tạo, hệ số $\sqrt{1-s^2}/s$ khiến sai số có thể tăng mạnh ở mức khuếch tán $s$ thấp, như thể hiện trong panel (b). Panel (c) cho thấy bản đồ sai số biên độ STFT tại $s=0.35$, trong đó sai khác tập trung ở một số vùng thời gian và tần số. Để hạn chế đóng góp quá lớn của sai số phổ tại các mức thấp, thành phần phổ được nhân với trọng số $w(s)$ dựa trên diffusion SNR. Panel (d) so sánh loss nhiễu, thành phần phổ chưa cân, thành phần phổ đã cân và loss tổng. Hình sử dụng sai số dự đoán nhiễu mô phỏng, cố định giữa các mức khuếch tán, nên chỉ minh họa quan hệ giữa các thành phần loss chứ không thể hiện lịch sử huấn luyện hay kết quả của checkpoint.

## 8. Tóm tắt ngắn để trả lời khi thuyết trình

**Câu hỏi: Loss phổ có đang hoạt động không?**

Có. Sai số phổ $r_f$ được tính từ phổ biên độ STFT của ECG tái tạo và ECG sạch, sau đó được nhân với $0.1w(s)$ và cộng vào loss dự đoán nhiễu. Trọng số chỉ làm giảm đóng góp ở những mức khuếch tán thấp; khi $s\geq 1/\sqrt{2}$ thì $w(s)=1$.

**Câu hỏi: Vì sao phải nhân thêm $w(s)$?**

Vì sai số dự đoán nhiễu được khuếch đại bởi $\sqrt{1-s^2}/s$ khi tái tạo ECG. Mức $s$ thấp có hệ số khuếch đại lớn, nên trọng số phổ được giảm tương ứng để hạn chế thành phần phổ chi phối loss ở vùng này.

**Câu hỏi: Hình có chứng minh mô hình bảo toàn hình thái ECG không?**

Không trực tiếp. Hình giải thích thiết kế loss và minh họa sai số phổ. Để kết luận về bảo toàn hình thái cần phân tích thêm các mốc ECG, sai số khoảng thời gian hoặc hiệu quả của tác vụ phía sau.

**Câu hỏi: Hình có phải kết quả train không?**

Không. Sai số dự đoán nhiễu trong hình được mô phỏng và giữ cố định. Các panel được tạo để giải thích quan hệ toán học giữa mức khuếch tán, sai số tái tạo và các thành phần loss.

## 9. Kết luận

Fig. 4 cần được đọc như một sơ đồ giải thích hàm mục tiêu, không phải như một biểu đồ hiệu năng. Hình cho thấy loss dự đoán nhiễu và loss phổ đều được sử dụng; loss phổ không bị tắt, nhưng đóng góp của nó thay đổi theo mức khuếch tán. Điểm thiết kế quan trọng là sai số dự đoán nhiễu có thể truyền thành sai số ECG lớn khi $s$ nhỏ, nên thành phần phổ được cân bằng bằng diffusion SNR. Cách trình bày này làm rõ vai trò của từng hạng loss và lý do chúng được kết hợp, trong khi các tuyên bố về chất lượng khử nhiễu, độ ổn định hoặc bảo toàn đặc điểm lâm sàng vẫn cần dựa trên các thí nghiệm đánh giá tương ứng.
