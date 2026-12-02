# Chẩn đoán U4 dưới nhiễu mạnh

Phạm vi: 1382 cặp test ở mức `1.5 <= q <= 2.0`, 3600 điểm/cặp, thuộc 14 record. Dùng các dự đoán đã lưu của U4, TCDAE và CBAM–Transformer; không chạy lại inference hoặc huấn luyện. Paper chưa được thay đổi.

## 1. Xem dạng lỗi trên các đoạn cụ thể

Các hình có tín hiệu sạch, tín hiệu nhiễu, ba dự đoán và sai số. Cửa sổ phóng to được chọn tại vùng có phần lỗi bình phương dư lớn nhất của U4 so với CBAM, không phải vị trí R-peak đã gán nhãn.

- [Chênh lệch PRD xấu nhất](largest_PRD_loss.png): sample 3236, sel49, q=1.98. PRD U4 92.84%, CBAM 48.86%, TCDAE 45.85%. Trong ví dụ này, đầu ra U4 còn dao động chậm và lệch đường nền so với tham chiếu.
- [Chênh lệch SSD xấu nhất](largest_SSD_loss.png): sample 541, sel14046, q=1.99. Trong vùng phóng to có đỉnh lớn ở đầu ra U4 không khớp với tham chiếu.
- [Đoạn gần trung vị chênh lệch PRD](median_PRD_gap.png): sample 1838, sel233, q=1.87. PRD U4 49.990%, CBAM 49.998%. Chênh lệch toàn đoạn gần bằng không không đồng nghĩa các lỗi cục bộ giống nhau.
- [Chênh lệch PRD có lợi nhất cho U4](largest_PRD_win.png): sample 3408, sel49, q=1.84. PRD U4 45.93%, CBAM 77.03%.

Đây là các ví dụ được chọn có chủ đích để chẩn đoán, không đại diện ngẫu nhiên cho tập test và không phải kết luận lâm sàng. Không nên suy ra mọi mẫu đều có cùng dạng lỗi.

## 2. Lỗi rộng hay tập trung?

| Đối chứng | Tỷ lệ U4 thắng theo SSD/PRD | Tỷ lệ U4 thắng theo cosine |
|---|---:|---:|
| TCDAE | 51.52% | 47.76% |
| CBAM–Transformer | 50.07% (692/1382) | 45.51% |

SSD, RMSE và PRD xếp thứ hạng giống nhau khi so sánh hai dự đoán trên cùng một đoạn, vì chiều dài và mẫu số tham chiếu không đổi. Không coi các tỷ lệ này là ba bằng chứng độc lập.

- Khoảng 5% đoạn có chênh lệch SSD xấu nhất chiếm 71.96% tổng **phần chênh lệch SSD dương** của U4 so với CBAM. Mẫu số ở đây không phải tổng SSD của U4.
- Nếu chỉ để kiểm tra độ nhạy, bỏ cùng 70 đoạn đó khỏi cả hai mô hình, chênh lệch SSD trung bình U4–CBAM đổi từ +6.524 sang −1.985. Đây là phép kiểm tra hậu nghiệm; kết quả chính thức vẫn phải dùng đủ 1382 đoạn.
- Record sel233 có 119 đoạn và đóng góp 67.11% **chênh lệch SSD ròng** U4–CBAM trong toàn nhóm. Đây là phân rã số học, chưa chứng minh nguyên nhân liên quan record.
- U4 có PRD trung bình kém CBAM ở 10/14 record. Vì vậy, vẫn cần xem cả độ phổ biến của lỗi lẫn những lần thất bại nặng.

[Phân phối PRD và chênh lệch theo record](distribution_and_records.png).

### Phân rã sai số biên độ

Fit từng dự đoán theo dạng `p = mean(p) + a * (x - mean(x)) + residual`. Khi đó SSD phân rã chính xác thành sai lệch trung bình, sai hệ số gain và phần dư trực giao với tín hiệu sạch.

| Thành phần SSD trung bình | U4 | CBAM–Transformer |
|---|---:|---:|
| Sai lệch trung bình | 0.725 | 0.535 |
| Sai gain tuyến tính | 4.140 | 8.918 |
| Phần dư trực giao | 41.539 | 30.426 |

U4 có phần sai gain thấp hơn nhưng phần dư lớn hơn. Chỉ hiệu chỉnh biên độ hoặc hằng số đường nền chưa đủ giải thích và xử lý khoảng cách. Phần dư có thể bao gồm dao động đường nền biến thiên, lệch thời điểm, biến dạng sóng hoặc nhiễu còn lại; phép phân rã này không phân biệt các nguyên nhân đó.

### Mức nhiễu mạnh có thiếu trong train không?

Trong dữ liệu train, khoảng 1.5–2.0 có 6393/22804 đoạn (28.03%); validation 27.93%; test 27.57%. Chưa có bằng chứng cho nhận định mô hình ít được gặp mức nhiễu này. Có thể thử tăng trọng số, nhưng đó là một can thiệp mới, không phải sửa một mất cân bằng đã được chứng minh.

## 3. Thí nghiệm tiếp theo

Các phân tích trên dùng test để chẩn đoán. Mọi cấu hình mới phải được lựa chọn trên validation; giữ test cố định để đánh giá cuối. Không dùng ID test hoặc record test vừa tìm thấy để khai thác mẫu khó trong train.

### A. Kiểm tra độ nhạy với lần lấy mẫu trước khi train lại

1. Chọn một tập con validation cố định gồm cả bốn khoảng q, không chọn theo kết quả trên test. Dùng đúng tín hiệu validation đã tạo theo protocol U4; không thay bằng noisy_val khác.
2. Giữ nguyên checkpoint U4, chuẩn hóa, DDIM 50 bước và batch. Tạo bốn dự đoán với danh sách seed cố định.
3. Báo cáo metric của từng lần và của trung bình dự đoán với K=1,2,4. Không chọn lần có sai số nhỏ nhất theo clean reference.
4. Xem p95/p99 PRD/SSD, tỷ lệ lỗi lớn, và trung bình từng khoảng q. Kiểm tra có làm xấu nhiễu thấp không. Trung bình nhiều mẫu có thể tăng độ ổn định nhưng chưa được chứng minh sẽ tốt hơn ở đây.

### B. Nếu lỗi tồn tại qua nhiều lần lấy mẫu, thử một thay đổi loss có mục tiêu

Một giả thuyết đáng thử là thêm loss Huber có hệ số nhỏ trên x0 tái dựng trong miền thời gian để hạn chế dao động dư và đỉnh sai. Cần dùng đúng mức alpha liên tục đã tạo x_t và cân nhắc trọng số theo diffusion SNR hoặc giới hạn miền timestep để tránh khuếch đại gradient khi alpha quá nhỏ. Loss STFT magnitude hiện tại không trực tiếp ràng buộc pha; đây là động cơ thử nghiệm, chưa chứng minh là nguyên nhân của các lỗi quan sát được. Mức nhiễu quan sát q và timestep diffusion là hai đại lượng khác nhau.

Thiết kế: B0 tiếp tục train với loss cũ, B1 tiếp tục với loss bổ sung. Cả hai bắt đầu từ cùng checkpoint **last** U4, cùng dữ liệu, optimizer, số bước bổ sung, lịch learning rate và các seed. Không so một bản fine-tune thêm 20 epoch với baseline đứng yên ở 100 epoch rồi quy toàn bộ cải thiện cho loss mới. Nếu thử tăng trọng số q mạnh, dùng một nhánh riêng để tách tác động.

Chọn hệ số loss và checkpoint bằng validation; tiêu chí gồm PRD/SSD trung bình và p95 ở nhiễu mạnh, đồng thời theo dõi ba mức còn lại. Chỉ chấm cấu hình cuối trên test. Vì đã dùng test cho chẩn đoán, nếu tiếp tục nhiều vòng điều chỉnh thì cần thêm tập đánh giá độc lập cho kết luận cuối.

## Tệp tính toán

- `paired_high_noise.csv`: kết quả ghép từng đoạn và chênh lệch; chênh lệch dương luôn là U4 kém hơn.
- `paired_win_rates.csv`, `distribution_summary.csv`, `by_record.csv`, `tail_sensitivity.csv`.
- `signal_error_components.csv`, `component_summary.csv`, `noise_distribution.csv`.
- `selected_examples.csv`: quy tắc chọn mẫu, ID và cửa sổ hình.

Mã tái lập: `tools/diagnose_high_noise_3600.py`. Không có kiểm định ý nghĩa thống kê qua nhiều lần train; các đoạn trong một record có thể phụ thuộc và chồng lấn.
