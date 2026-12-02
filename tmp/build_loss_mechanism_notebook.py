from pathlib import Path
import ast,base64,io,shutil
import nbformat as nbf
import numpy as np
root=Path.cwd(); target=root/'notebooks/loss_visualize.ipynb'
backup=root/'tmp/loss_visualize_before_mechanism.ipynb'
if not backup.exists():shutil.copy2(target,backup)
source=nbf.read(root/'notebooks/colab_draw_fig05_results.ipynb',as_version=4)
values={}
for cell in source.cells:
 if cell.cell_type!='code':continue
 for node in ast.parse(cell.source).body:
  if isinstance(node,ast.Assign):
   for name in node.targets:
    if isinstance(name,ast.Name) and name.id in ['EMBEDDED_SAMPLE_B64','EMBEDDED_RECEIPT']:
     values[name.id]=ast.literal_eval(node.value)
with np.load(io.BytesIO(base64.b64decode(values['EMBEDDED_SAMPLE_B64'])),allow_pickle=False) as data:clean=data['clean']
buf=io.BytesIO();np.savez_compressed(buf,reference=clean)
encoded=base64.b64encode(buf.getvalue()).decode()
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
cells=[md(r'''# Minh họa cơ chế của hàm loss đa miền

Hình bốn ô giải thích **sai số dự đoán Gaussian → sai số tái dựng ECG → sai số STFT → đóng góp có trọng số**. Đây là thí nghiệm minh họa có kiểm soát, **không phải kết quả dự đoán của mô hình hoặc bằng chứng cải thiện hiệu năng**.

Dùng một vector ECG tham chiếu thật dài **3600 mẫu, 360 Hz** được nhúng sẵn từ ví dụ đang dùng trong paper (sample 1672, record sel16795). Gaussian và sai số dự đoán được giả lập có seed cố định; cùng một chuỗi sai số được giữ nguyên khi quét mức diffusion. Không cần GPU, checkpoint hoặc tải dataset.

**Run All** để xem hình. Các nhãn trong hình dùng tiếng Anh để có thể đưa vào paper; mặc định không tự xuất hoặc tải tệp.'''),
md('## 1. Cấu hình\n`S_SELECTED` chọn mức diffusion cho heatmap STFT. Chỉnh `ERROR_SCALE` để thay biên độ sai số giả lập. Các phép tính dùng float64.'),
code('''from pathlib import Path
from io import BytesIO
import base64, zipfile
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from IPython.display import display, Image

FS, LENGTH = 360, 3600
N_FFT, HOP_LENGTH = 128, 64
DELTA_F, LAMBDA_EPS, LAMBDA_F = 1e-6, 1.0, 0.1
SEED, ERROR_SCALE = 2024, 0.025
S_SELECTED = 0.35
S_GRID = np.linspace(0.10, 0.99, 90)
PREVIEW_DPI, EXPORT_DPI = 160, 600
FIGSIZE = (10.8, 7.5)
OUTPUT_DIR = (Path('/content') if Path('/content').exists() else Path.cwd()) / 'loss_visualize'
INK, BLUE, GOLD, RED = '#243746', '#245A81', '#A56B16', '#AD4554'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})
assert 0 < S_SELECTED < 1 and np.all((S_GRID > 0) & (S_GRID < 1))
'''),
md(r'''## 2. Một ECG tham chiếu và một sai số dự đoán cố định

Mọi tín hiệu trong phép minh họa dùng thang biên độ benchmark; không gán đơn vị mV. Tạo $\epsilon\sim\mathcal N(0,I)$ và sai số $\Delta\epsilon$ có thành phần chậm, thành phần dao động cục bộ và thành phần ngẫu nhiên nhỏ. Đặt $\hat\epsilon=\epsilon+\Delta\epsilon$; **không chạy mạng**.

Với mỗi $s$, tính cả $x_s$ và $\hat x_0$ từ cùng công thức trong bài. Khi đổi $s$, sai số $\Delta\epsilon$ được giữ nguyên để khảo sát riêng cơ chế khuếch đại.'''),
code(f"REFERENCE_B64 = {encoded!r}\n"+'''with np.load(BytesIO(base64.b64decode(REFERENCE_B64)), allow_pickle=False) as data:
    x0 = np.asarray(data['reference'], dtype=np.float64).reshape(-1)
assert x0.shape == (LENGTH,) and np.isfinite(x0).all()
time = np.arange(LENGTH) / FS
rng = np.random.default_rng(SEED)
epsilon = rng.standard_normal(LENGTH)
burst = np.exp(-0.5 * ((time - 4.6) / 0.55)**2)
delta_epsilon = ERROR_SCALE * (
    np.sin(2*np.pi*3*time) + 0.65*burst*np.sin(2*np.pi*45*time)
    + 0.20*rng.standard_normal(LENGTH))
epsilon_hat = epsilon + delta_epsilon

def reconstruct(s_values):
    s = np.atleast_1d(s_values).astype(np.float64)[:, None]
    injected_scale = np.sqrt(1-s*s)
    x_s = s*x0[None, :] + injected_scale*epsilon[None, :]
    x0_hat = (x_s-injected_scale*epsilon_hat[None, :]) / s
    return x0_hat

x0_hat_grid = reconstruct(S_GRID)
reconstruction_error = x0_hat_grid - x0[None, :]
x0_hat_selected = reconstruct(S_SELECTED)[0]
loss_epsilon = np.mean(np.abs(epsilon_hat-epsilon))
amplification = np.sqrt(1-S_GRID**2) / S_GRID
'''),
md(r'''## 3. Tính STFT và từng thành phần loss

STFT dùng Hann 128, hop 64, `center=True`, reflection padding, phổ một phía **65 bin** từ 0 đến 180 Hz. Heatmap được tính từ STFT thật của các vector phía trên; không dựng đường phổ bằng hàm Gaussian.

Với một mẫu: $r_f=\operatorname{mean}[(M(\hat x_0)-M(x_0))^2]/\max(\operatorname{mean}[M(x_0)^2],10^{-6})$, $w(s)=\min(s^2/\max(1-s^2,10^{-6}),1)$, $\ell=\lambda_\epsilon\ell_\epsilon+\lambda_f w(s)r_f$.

Ký hiệu $\ell$ biểu diễn đóng góp của **một mẫu**; loss huấn luyện lấy trung bình theo mẫu/mức diffusion. Diffusion level $s$ không phải cường độ artifact $q$.'''),
code('''window = torch.hann_window(N_FFT, periodic=True, dtype=torch.float64)
def magnitude_stft(signals):
    tensor = torch.as_tensor(np.ascontiguousarray(signals), dtype=torch.float64)
    return torch.stft(tensor, n_fft=N_FFT, hop_length=HOP_LENGTH,
                      win_length=N_FFT, window=window, center=True,
                      pad_mode='reflect', normalized=False, onesided=True,
                      return_complex=True).abs().numpy()

m_reference = magnitude_stft(x0)
m_reconstructed = magnitude_stft(x0_hat_grid)
reference_energy = max(float(np.mean(m_reference**2)), DELTA_F)
normalized_spectral_error = (m_reconstructed-m_reference[None, :, :])**2 / reference_energy
relative_spectral_error = normalized_spectral_error.mean(axis=(1, 2))
weights = np.minimum(S_GRID**2 / np.maximum(1-S_GRID**2, 1e-6), 1.0)
unweighted_spectral = LAMBDA_F * relative_spectral_error
weighted_spectral = weights * unweighted_spectral
noise_contribution = LAMBDA_EPS * loss_epsilon
loss_total = noise_contribution + weighted_spectral

selected_map = (magnitude_stft(x0_hat_selected)-m_reference)**2 / reference_energy
selected_weight = min(S_SELECTED**2 / max(1-S_SELECTED**2, 1e-6), 1.0)
stft_times = np.arange(m_reference.shape[-1])*HOP_LENGTH/FS
frequencies = np.fft.rfftfreq(N_FFT, d=1/FS)
'''),
md('## 4. Kiểm tra công thức\nKiểm tra quan hệ sai số tái dựng, cách chuẩn hóa phổ và tổng loss trước khi vẽ.'),
code('''np.testing.assert_allclose(reconstruction_error,
    -amplification[:, None]*delta_epsilon[None, :], rtol=1e-10, atol=1e-12)
assert m_reference.shape == (N_FFT//2+1, LENGTH//HOP_LENGTH+1)
assert np.isfinite(relative_spectral_error).all() and np.all(relative_spectral_error >= 0)
assert np.all((weights >= 0) & (weights <= 1))
np.testing.assert_allclose(loss_total, noise_contribution+weighted_spectral)
np.testing.assert_allclose(weighted_spectral, LAMBDA_F*weights*relative_spectral_error)
check_s = np.array([0.2, 0.35, 0.6, 0.85, 0.97])
check_rf = ((magnitude_stft(reconstruct(check_s))-m_reference[None, :, :])**2).mean(axis=(1,2))/reference_energy
check_w = np.minimum(check_s**2/np.maximum(1-check_s**2, 1e-6), 1.0)
summary = pd.DataFrame({'s':check_s, 'amplification':np.sqrt(1-check_s**2)/check_s,
    'noise_L1':loss_epsilon, 'relative_STFT_error':check_rf, 'w(s)':check_w,
    'weighted_spectral_contribution':LAMBDA_F*check_w*check_rf,
    'total_loss':noise_contribution+LAMBDA_F*check_w*check_rf})
display(summary.round(6))
print('Passed: reconstruction identity, STFT shape, finite losses and weighted sum.')
'''),
md(r'''## 5. Hình minh họa bốn ô

- **(a)** Một sai số Gaussian dự đoán cố định trên cửa sổ 10 s.
- **(b)** Heatmap sai số ECG: cùng $\Delta\epsilon$ nhưng hệ số khuếch đại thay đổi theo $s$.
- **(c)** Bản đồ sai số biên độ STFT bình phương, chuẩn hóa bằng năng lượng phổ tham chiếu, tại `S_SELECTED`. Trung bình của heatmap chính là $r_f$ của mẫu đó. Không gán từng vùng phổ cho QRS nếu chưa có phân tích riêng.
- **(d)** Đóng góp loss trên trục log: phổ trước/sau trọng số, noise L1 và tổng loss. Đường nét đứt là tham chiếu khi chưa nhân $w(s)$, không phải kết quả của mô hình ablation.

Màu ô (c) dùng power normalization $\gamma=0.5$ để nhìn được cả vùng sai số nhỏ; colorbar vẫn ghi giá trị gốc. Hai heatmap có đại lượng và colorbar khác nhau, không so sánh màu giữa chúng.'''),
code(r'''def make_loss_figure():
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, layout='constrained')
    a, b, c, d = axes.ravel()
    a.plot(time, delta_epsilon, color=BLUE, lw=0.75)
    a.fill_between(time, 0, delta_epsilon, color=BLUE, alpha=0.15, linewidth=0)
    a.axhline(0, color=INK, lw=0.5)
    a.set(title=r'(a) Fixed noise-prediction error $\Delta\epsilon$',
          xlabel='Time (s)', ylabel='Noise-prediction error', xlim=(0, LENGTH/FS))
    a.text(0.03, 0.96, r'$\hat\epsilon=\epsilon+\Delta\epsilon$'+'\nSame error at every diffusion level',
           transform=a.transAxes, va='top', fontsize=8,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))

    im = b.pcolormesh(time, S_GRID, np.abs(reconstruction_error),
                      shading='auto', cmap='Blues', rasterized=True)
    b.axhline(S_SELECTED, color=GOLD, lw=1, ls='--')
    b.set(title=r'(b) Propagation into ECG reconstruction',
          xlabel='Time (s)', ylabel='Diffusion level $s$',
          xlim=(0, LENGTH/FS), ylim=(S_GRID[0], S_GRID[-1]))
    fig.colorbar(im, ax=b, pad=0.02, label=r'$|\hat x_0-x_0|$ (benchmark scale)')
    b.text(0.03, 0.95, r'$|\hat x_0-x_0|=\frac{\sqrt{1-s^2}}{s}|\Delta\epsilon|$',
           transform=b.transAxes, va='top', fontsize=9,
           bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))

    im2 = c.pcolormesh(stft_times, frequencies, selected_map,
          shading='auto', cmap='magma', rasterized=True,
          norm=PowerNorm(gamma=0.5, vmin=0, vmax=float(selected_map.max())))
    c.set(title=f'(c) Relative STFT error map at s = {S_SELECTED:.2f}',
          xlabel='Time (s)', ylabel='Frequency (Hz)',
          xlim=(0, LENGTH/FS), ylim=(0, FS/2))
    fig.colorbar(im2, ax=c, pad=0.02, label='Normalized squared magnitude error')
    c.text(0.03, 0.95, f'Mean map value = relative error = {selected_map.mean():.4f}',
           transform=c.transAxes, va='top', fontsize=8, color='white',
           bbox=dict(facecolor='black', edgecolor='none', alpha=0.45))

    d.semilogy(S_GRID, unweighted_spectral, color=GOLD, ls='--', lw=1.4,
               label=r'Before weighting: $0.1r_f$')
    d.semilogy(S_GRID, weighted_spectral, color=BLUE, lw=1.6,
               label=r'Weighted spectrum: $0.1w(s)r_f$')
    d.axhline(noise_contribution, color=RED, lw=1.2, ls=':', label=r'Noise L1: $\ell_\epsilon$')
    d.semilogy(S_GRID, loss_total, color=INK, lw=1.3, label=r'Total: $\ell_\epsilon+0.1w(s)r_f$')
    d.axvline(1/np.sqrt(2), color='#87949D', lw=0.8, ls=':')
    d.set(title='(d) Contributions to the multi-domain loss',
          xlabel='Diffusion level $s$', ylabel='Loss contribution (log scale)',
          xlim=(S_GRID[0], S_GRID[-1]))
    d.legend(frameon=False, fontsize=7.8, loc='best')
    d.grid(True, which='major', color='#DCE2E7', lw=0.5)
    fig.suptitle('How the multi-domain loss responds to diffusion level', fontsize=13, color=INK)
    return fig

fig = make_loss_figure()
with BytesIO() as buffer:
    fig.savefig(buffer, format='png', dpi=PREVIEW_DPI, facecolor='white')
    display(Image(data=buffer.getvalue()))
plt.close(fig)
'''),
md(r'''## 6. Cách đọc và giới hạn

Khi $s$ nhỏ, hệ số $\sqrt{1-s^2}/s$ lớn nên cùng một sai số dự đoán tạo sai số ECG lớn hơn. Trọng số $w(s)$ giảm đóng góp của nhánh phổ tại các mức này; $w(s)=1$ khi $s\ge1/\sqrt2$. Đây là lý do thiết kế, không phải bằng chứng rằng loss phổ hoặc lỗi thực tế luôn giảm đơn điệu.

Quan hệ sai số ECG là đẳng thức kiểm tra được. STFT lấy **biên độ**, nên không được suy ra rằng trọng số triệt tiêu chính xác sai số phổ hoặc bảo đảm bảo toàn pha. Noise L1 phẳng trong ô (d) do chủ động giữ nguyên sai số giả lập, không mô tả hành vi của checkpoint thật.

**Caption gợi ý:** Controlled illustration of the multi-domain objective on a 3600-sample reference ECG. A fixed simulated noise-prediction error is propagated through reconstruction at different diffusion levels. The STFT error map is computed from the reconstructed waveform, and the spectral contribution is shown before and after diffusion-SNR weighting. These illustrative quantities are not model predictions or benchmark results.'''),
md('## 7. Xuất hình — tùy chọn\nBật `EXPORT_FILES=True` rồi chạy cell cuối để xuất PDF vector, SVG và PNG 600 dpi. Tên tệp mới là `loss_mechanism_3600`, không tự thay hình đang dùng trong paper. Chỉ bật `DOWNLOAD_ZIP=True` khi muốn tải từ Colab.'),
code('''EXPORT_FILES = False
DOWNLOAD_ZIP = False
if EXPORT_FILES:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ('pdf', 'svg', 'png'):
        path = OUTPUT_DIR / f'loss_mechanism_3600.{extension}'
        fig.savefig(path, dpi=EXPORT_DPI, facecolor='white', bbox_inches='tight')
        paths.append(path)
    print('Saved:', OUTPUT_DIR)
    if DOWNLOAD_ZIP:
        archive = OUTPUT_DIR / 'loss_mechanism_3600.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zipped:
            for path in paths:
                zipped.write(path, arcname=path.name)
        from google.colab import files
        files.download(str(archive))
else:
    print('Preview only; set EXPORT_FILES=True to save the figure.')
''')]
n=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'},'colab':{'name':'loss_visualize.ipynb','provenance':[]},'illustration':{'length':3600,'sampling_rate':360,'reference_sample_id':'1672','reference_record':'sel16795','model_inference':False,'noise_prediction_error':'simulated, fixed across diffusion levels','source_reference':'notebooks/colab_draw_fig05_results.ipynb'}})
nbf.validate(n)
for i,c in enumerate(n.cells):
 if c.cell_type=='code':compile(c.source,f'loss_visualize:{i}','exec')
nbf.write(n,target)
print('Updated',target,'cells:',len(n.cells))
