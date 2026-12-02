from pathlib import Path
p=Path('scripts/fig01_vertical_panels.py');s=p.read_text(encoding='utf-8')
replacements={
 '(a) Chuẩn bị dữ liệu':'(a) Data preparation',
 r'QTDB\nECG một kênh':r'QTDB\nSingle-lead ECG',
 r'Tách đoạn theo nhịp\nResample 360 Hz\nĐệm 512 điểm':r'Resample to 360 Hz\n10-s windows\n3600 samples',
 r'Chọn 1/7 tổ hợp\nBW / EM / MA\nCộng patch nhiễu':r'BW / EM / MA patches\nRandom weighted mix\n3600 samples',
 'Tạo cặp tham chiếu–nhiễu':'Create reference / noisy pairs',
 r'$n_{\rm mix}=m_1n_{BW}+m_2n_{EM}+m_3n_{MA}$':r'$n_{\rm mix}=\mathrm{WeightedMix}(n_{BW},n_{EM},n_{MA})$',
 'Scale hỗn hợp một lần':r'Scale once: $\kappa=q\,\mathrm{ptp}(x_0)/\mathrm{ptp}(n_{mix})$',
 'Chuẩn hóa chung ':'Shared normalization of ',
 r'\nGiữ cùng hệ số scale':r'\nScale from the noisy ECG only',
 r'Cố định split, mask và mức nhiễu\nLưu mã mẫu để tái lập':r'Fixed train / validation / test pairs\nStore record ID, sample ID and noise level',
 'Cặp đầu ra ':'Output pairs ',r'\nMỗi tín hiệu: ':r'\nEach signal: ',r'1\times512':r'1\times3600',
 r'7 tổ hợp không rỗng từ BW, EM, MA.\n':r'Mixed BW / EM / MA; q = 0.20, ..., 1.99.\n',
 'Không trộn artifact với Gaussian diffusion.':'Artifact mixing is separate from diffusion.',
 '(b) Huấn luyện có điều kiện':'(b) Conditional diffusion training',
 'Cặp ':'Pairs ',r'\nLấy mẫu mức diffusion ':r'\nSample diffusion level ',
 'Diffusion thuận':'Forward diffusion',
 'Ghép $[x_s,y]$; FiLM($s$) tại encoder':'Concat $[x_s,y]$; encoder FiLM($s$)',
 r'\nHNF tại encoder/decoder\nAttention tại bottleneck':r'\nEncoder / decoder HNF\nBottleneck attention',
 'Dự đoán Gaussian':'Gaussian noise prediction',
 'Ước lượng ECG tham chiếu':'Estimate the reference ECG',
 'Loss kết hợp':'Joint objective',
 ' so với ':' versus ',
 '; trọng số diffusion SNR':'; diffusion-SNR weighting',
 r'Lan truyền ngược\nAdam; cập nhật ':r'Backpropagation\nAdam; update ',
 r'Chọn bằng validation loss\nLưu mạng và EMA tương ứng':r'Select by validation loss\nSave network and matching EMA',
 'Điều kiện $y,s$':'Condition $y,s$',
 r'$\hat\epsilon$ cho $\mathcal{L}_\epsilon$':r'$\hat\epsilon$ for $\mathcal{L}_\epsilon$',
 r'Lan truyền ngược; cập nhật $\theta$':r'Backpropagate; update $\theta$',
 '(c) Khôi phục ECG bằng DDIM':'(c) ECG reconstruction with DDIM',
 r'Nạp checkpoint đã chọn\nGiữ cố định trọng số mạng':r'Load selected EMA checkpoint\nKeep network weights fixed',
 'ECG quan sát ':'Observed ECG ',r'\nKhởi tạo ':r'\nNormalize; initialize ',
 'Dự đoán tại mốc ':'Predict at step ',
 'Cập nhật trạng thái bằng DDIM':'DDIM state update',
 r'Còn mốc DDIM tiếp theo?\nLặp với cùng mạng và cùng ':r'More scheduled DDIM steps?\nReuse the network and condition ',
 'ECG phục hồi':r'Restore amplitude scale\nDenoised ECG',
 'Không':'No', 'Có: sang mốc tiếp theo':'Yes: next scheduled step',
 'Gaussian diffusion ≠ artifact BW/EM/MA.':'50 network calls; same observed ECG at every step.',
}
for a,b in replacements.items():s=s.replace(a,b)
p.write_text(s,encoding='utf-8')
# Restore Fig. 1's full notebook, keeping its editable standalone cells.
p=Path('scripts/build_colab_fig01_system_notebook.py');s=p.read_text(encoding='utf-8')
s=s.replace('512','3600').replace('STRICT_TEXT_CHECK = False','STRICT_TEXT_CHECK = True')
for a,b in [('fig01a_data_preparation','system_data_3600'),('fig01b_training','system_training_3600'),('fig01c_inference','system_inference_3600')]:s=s.replace(a,b)
a=s.index('        md(r"""## 1. Nội dung');b=s.index('        md(r"""## 2.',a)
s=s[:a]+'''        md(r"""## 1. Chuẩn bị dữ liệu theo giao thức 3600 mẫu

QTDB cung cấp ECG một kênh; resample 360 Hz và chia cửa sổ 10 s (3600 mẫu). NSTDB cung cấp các patch BW, EM, MA cùng chiều dài. Giao thức hiện tại phối trộn có trọng số ngẫu nhiên, rồi scale hỗn hợp bằng tỷ lệ peak-to-peak q = 0.20, 0.21, ..., 1.99; không chia thành bảy lớp nhiễu rời rạc.

Cặp tham chiếu–nhiễu dùng chung scale lấy từ max-absolute của ECG nhiễu. Cố định các cặp train/validation/test, record ID và sample ID để tái lập. Sơ đồ là phương pháp, không đọc dataset và không tạo dữ liệu thực nghiệm.
"""),
'''+s[b:]
s=s.replace('của thiết kế 3600', 'của thiết kế 3600')
s=s.replace('từ QTDB và bảy tổ hợp BW/EM/MA của NSTDB','từ QTDB và hỗn hợp có trọng số BW/EM/MA của NSTDB')
s=s.replace('Mask, cường độ, mã đoạn và split','Trọng số phối trộn, cường độ, mã đoạn và split')
s=s.replace('không khẳng định checkpoint hỗn hợp 3600 đã được huấn luyện hay đã đạt kết quả nào','không thay thế thuật toán huấn luyện Algorithm 1 hoặc kết quả thực nghiệm')
s=s.replace('    nbf.validate(notebook)', '''    notebook.metadata['paper_figure'] = {'length': 3600, 'sampling_rate': 360,
        'source': 'scripts/build_colab_fig01_system_notebook.py',
        'protocol': 'weighted BW/EM/MA; noisy-derived shared normalization'}
    nbf.validate(notebook)''')
p.write_text(s,encoding='utf-8')
# Preserve the symmetric U drawing for Fig. 2, with English diagram labels.
p=Path('scripts/fig02_u_layout.py');s=p.read_text(encoding='utf-8')
for a,b in {
 'Đầu vào: ':'Input: ',r'\nNối kênh: ':r'\nConcat channels: ', 'Nối kênh: ':'Concat channels: ',
 'Điều kiện chung':'Shared diffusion condition', 'FiLM tại cả bốn encoder':'FiLM at all four encoder stages',
 'Self-attention (4 head)':'Self-attention (4 heads)',
 ': cùng embedding cho bốn FiLM; skip chỉ vào Concat. Kích thước: kênh × chiều dài.':': shared embedding; skip enters Concat. Shapes: channels × length.',
 r'$\hat\epsilon$ — Gaussian dự đoán':r'$\hat\epsilon$ — predicted Gaussian',
 r'$\hat\epsilon$ — Gaussian':r'$\hat\epsilon$ — Gaussian noise',
 "'notice': ''":"'notice': 'Schematic signals only; not model predictions.'",
 'for r in (0.35, 1.05):':'for r in np.arange(0.35, length / 360.0, 0.8):',
 }.items():s=s.replace(a,b)
p.write_text(s,encoding='utf-8')
p=Path('scripts/build_colab_fig02_architecture_notebook.py');s=p.read_text(encoding='utf-8')
s=s.replace('import hashlib','import hashlib\nimport json')
a=s.index('    model_notebook =');b=s.index('    helper_source =',a)
s=s[:a]+'''    run_dir = ROOT / 'results (4)/proposed_tfcdiff_mixed_3600_outputs'
    architecture = (run_dir / 'source_snapshot/src/models/unet_1d.py').read_text(encoding='utf-8')
    config_info = json.loads((run_dir / 'reports/run_info.json').read_text(encoding='utf-8'))['config']
    assert config_info['train']['feats'] == 80
    assert config_info['experiment']['input_length'] == 3600
    assert config_info['experiment']['in_channels'] == 2
    assert config_info['experiment']['out_channels'] == 1
    for token in ['self.bridge1(e1, noise_scale)', 'self.bridge4(e4, noise_scale)',
                  'self.attn(e4)', 'torch.cat([u4, e3]', 'torch.cat([u3, e2]', 'torch.cat([u2, e1]']:
        assert token in architecture, token
    source_hash = hashlib.sha256(architecture.encode('utf-8')).hexdigest()

'''+s[b:]
s=s.replace('notebooks/kaggle_ablation_u4_all_noise_512_100ep.ipynb','results (4)/proposed_tfcdiff_mixed_3600_outputs/source_snapshot/src/models/unet_1d.py')
s=s.replace('512','3600').replace(r'160\times256',r'160\times1800').replace(r'320\times128',r'320\times900').replace(r'640\times64',r'640\times450')
s=s.replace("OUTPUT_BASENAME = '2'", "OUTPUT_BASENAME = 'architecture_3600'")
s=s.replace('2.png','architecture_3600.png').replace('2.pdf','architecture_3600.pdf').replace('2.svg','architecture_3600.svg')
s=s.replace('không phải hình kết quả thực nghiệm hay benchmark 3600 điểm','không phải hình kết quả thực nghiệm')
s=s.replace('lớp `UNet1D` và `SelfAttention1D` được nhúng trong notebook đó','lớp `UNet1D` và cấu hình run 3600 mẫu; attention lấy từ snapshot tương ứng')
s=s.replace('đối chiếu mặc định 2 kênh vào','đối chiếu cấu hình run với 2 kênh vào')
s=s.replace('    nbf.validate(notebook)', '''    notebook.metadata['paper_figure'] = {'length': 3600, 'bottleneck_length': 450,
        'sampling_rate': 360, 'source': 'scripts/build_colab_fig02_architecture_notebook.py',
        'connections': 'symmetric U; three skips after FiLM; shared diffusion conditioning'}
    nbf.validate(notebook)''')
p.write_text(s,encoding='utf-8')
# Keep future bulk regeneration from replacing the detailed diagrams.
p=Path('tools/update_figure_notebooks_3600.py');s=p.read_text(encoding='utf-8')
a=s.index("write('colab_draw_fig01_system.ipynb'");b=s.index('# Keep Fig. 3',a)
s=s[:a]+'''# Detailed diagrams retain their branches, U flow, conditioning and loop paths.
import runpy
for builder in ('build_colab_fig01_system_notebook.py', 'build_colab_fig02_architecture_notebook.py'):
    runpy.run_path(str(ROOT/'scripts'/builder), run_name='__main__')
'''+s[b:]
s=s.replace('import runpy\nrunpy.run_path','runpy.run_path')
p.write_text(s,encoding='utf-8')
p=Path('scripts/validate_colab_fig02_notebook.py');s=p.read_text(encoding='utf-8').replace("'length': 512", "'length': 3600").replace("['2.pdf', '2.svg', '2.png']", "['architecture_3600.pdf', 'architecture_3600.svg', 'architecture_3600.png']")
p.write_text(s,encoding='utf-8')
