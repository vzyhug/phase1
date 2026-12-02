from pathlib import Path
import nbformat
p=Path('notebooks/loss_visualize.ipynb');n=nbformat.read(p,as_version=4)
for cell in n.cells:
 if cell.cell_type=='code' and 'def make_loss_figure' in cell.source:
  s=cell.source.replace("'(a) Noise error'", "'(a) Time-domain error'").replace("'(c) STFT error'", "'(c) Time–frequency error'").replace("'(d) Loss components'", "'(d) Multi-domain loss'")
  s=s.replace("a.plot(time, delta_epsilon, color=BLUE", "a.plot(time, delta_epsilon, color=RED").replace("a.fill_between(time, 0, delta_epsilon, color=BLUE", "a.fill_between(time, 0, delta_epsilon, color=RED")
  s=s.replace("label=r'$0.1r_f$'", "label=r'Before weighting: $0.1r_f$'").replace("label=r'$0.1w(s)r_f$'", "label=r'Time–frequency: $0.1w(s)r_f$'")
  s=s.replace("label=r'$\\ell_\\epsilon$'", "label=r'Time domain: $\\ell_\\epsilon$'").replace("label=r'$\\ell$'", "label=r'Total loss: $\\ell$'")
  cell.source=s
 if cell.cell_type=='markdown' and '## 5.' in cell.source:
  cell.source=cell.source.replace('**(a)** Một sai số Gaussian dự đoán cố định trên cửa sổ 10 s.', '**(a) Time-domain error:** sai số Gaussian dự đoán trên cửa sổ 10 s; trung bình trị tuyệt đối tạo thành thành phần loss miền thời gian.')
  cell.source=cell.source.replace('**(c)** Bản đồ', '**(c) Time–frequency error:** bản đồ').replace('**(d)** Đóng góp loss', '**(d) Multi-domain loss:** kết hợp hai thành phần loss')
  cell.source+='\n\nĐường **Time domain** và **Time–frequency** là hai đóng góp được cộng thành **Total loss**. Đường **Before weighting** chỉ dùng đối chiếu tác dụng của trọng số; ô (b) giải thích sai số tái dựng, không thêm một thành phần loss thứ ba.'
nbformat.validate(n);nbformat.write(n,p)
