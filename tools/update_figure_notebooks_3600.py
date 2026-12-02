"""Synchronize portable Colab figure notebooks with the current English paper."""
from pathlib import Path
import ast,base64,hashlib,io,json,shutil
import nbformat as nbf
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NB=ROOT/'notebooks'
BACKUP=ROOT/'tmp/figure_notebooks_before_3600'
BACKUP.mkdir(parents=True,exist_ok=True)
source=(ROOT/'scripts/build_paper_3600_revision_figures.py').read_text(encoding='utf-8')
tree=ast.parse(source)
functions={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef)}
helpers='\n\n'.join(functions[n] for n in ('canvas','box','arrow','pipeline'))
common='''from pathlib import Path
from io import BytesIO
import json, zipfile, base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from IPython.display import display, Image

# Same dimensions and labels as paper-eng.tex. No GPU or training is needed.
LENGTH, FS, BASE_CHANNELS = 3600, 360, 80
assert LENGTH == 3600 and LENGTH // 8 == 450
PREVIEW_DPI, EXPORT_DPI = 160, 600
FONT_SIZE = 8
INK, BLUE, GOLD = '#243746', '#245A81', '#956818'
FILL, YELLOW = '#EAF1F7', '#FBF1DC'
OUTPUT_DIR = (Path('/content/paper_figures_3600') if Path('/content').exists()
              else Path.cwd()/'output/pdf/figures')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':FONT_SIZE,
                     'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
FIGURES = {}

def save(fig, name):
    """Preview only; keep the editable figure for optional export."""
    FIGURES[name] = fig
    with BytesIO() as stream:
        fig.savefig(stream,format='png',dpi=PREVIEW_DPI,facecolor='white',
                    bbox_inches='tight',pad_inches=.04)
        display(Image(data=stream.getvalue()))
    plt.close(fig)
'''
export='''# Run All previews figures; it does not save files or trigger downloads.
EXPORT_FILES = False
DOWNLOAD_ZIP = False
if EXPORT_FILES:
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name,fig in FIGURES.items():
        for ext in ('pdf','png','svg'):
            target=OUTPUT_DIR/(name+'.'+ext)
            fig.savefig(target,dpi=EXPORT_DPI,facecolor='white',bbox_inches='tight',pad_inches=.04)
            paths.append(target)
    if 'receipt' in globals():
        target=OUTPUT_DIR/'waveforms_3600_receipt.json'
        target.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        paths.append(target)
    archive=OUTPUT_DIR/'paper_figures_3600.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as stream:
        for path in paths: stream.write(path,path.name)
    print('Saved:',OUTPUT_DIR)
    if DOWNLOAD_ZIP:
        from google.colab import files
        files.download(str(archive))
else:
    print('Preview only. Set EXPORT_FILES=True after reviewing the figures.')
'''
def md(s):return nbf.v4.new_markdown_cell(s)
def code(s):return nbf.v4.new_code_cell(s)
def backup(p):
    if p.exists() and not (BACKUP/p.name).exists():shutil.copy2(p,BACKUP/p.name)
def write(name,title,intro,sections):
    p=NB/name;backup(p)
    cells=[md('# '+title+'\n\n'+intro),md('## 1. Cấu hình và xem trước\nChạy Run All trên Colab CPU. Mặc định chỉ hiển thị hình; không tự lưu hoặc tải tệp.'),code(common),md('## 2. Hàm vẽ có thể chỉnh sửa'),code(helpers)]
    for heading,text in sections:cells.extend([md('## '+heading),code(text)])
    cells.extend([md('## Xuất hình sau khi kiểm tra\nBật `EXPORT_FILES=True` để xuất PDF vector, PNG 600 dpi và SVG. Chỉ bật `DOWNLOAD_ZIP=True` khi muốn tải. Tên tệp khớp với `paper-eng.tex`.'),code(export)])
    n=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'},'language_info':{'name':'python'},'colab':{'name':name,'provenance':[]},'paper_figure':{'length':3600,'sampling_rate':360,'source':'scripts/build_paper_3600_revision_figures.py','source_sha256':hashlib.sha256(source.encode()).hexdigest()}})
    for i,c in enumerate(n.cells):
        if c.cell_type=='code':compile(c.source,f'{name}:{i}','exec')
    nbf.validate(n);nbf.write(n,p);print(p.name)

pipeline_calls=[ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='pipeline']
# Detailed diagrams retain their branches, U flow, conditioning and loop paths.
import runpy
for builder in ('build_colab_fig01_system_notebook.py', 'build_colab_fig02_architecture_notebook.py'):
    runpy.run_path(str(ROOT/'scripts'/builder), run_name='__main__')
# Keep Fig. 3's detailed branch/residual flow instead of reducing it to a pipeline.
runpy.run_path(str(ROOT/'scripts/build_colab_fig03_blocks_notebook.py'), run_name='__main__')
loss_start=source.index('f,a=canvas(7.16,2.4')
actual_start=source.index('# Actual test segment')
write('colab_draw_fig04_objective.ipynb','Hình 4 — Hàm mục tiêu time–frequency',
      'Sơ đồ loss của paper: dự đoán Gaussian noise bằng L1 và sai số STFT tương đối của ECG tái dựng, có trọng số diffusion SNR. FFT 128, hop 64, hệ số phổ 0.1. Đây không phải đồ thị lịch sử train.',
      [('3. Vẽ hai nhánh loss',source[loss_start:actual_start].strip())])

# Embed only the exact published test example, not the entire dataset or a fake waveform.
receipt=json.loads((ROOT/'output/pdf/figures/waveforms_3600_receipt.json').read_text())
sid=str(receipt['sample_id'])
with np.load(ROOT/'common_qtdb_mixed_bwem_ma_3600_ntype1.npz',allow_pickle=False) as z:
    index=int(np.flatnonzero(z['sample_id_test'].astype(str)==sid)[0]);clean=z['clean_test'][index,0];noisy=z['noisy_test'][index,0]
with np.load(ROOT/'results (4)/tfcdiff_mixed_evaluation/proposed_predictions.npz',allow_pickle=False) as z:
    index=int(np.flatnonzero(z['sample_id'].astype(str)==sid)[0]);pred=z['prediction'].reshape(5012,3600)[index]
stream=io.BytesIO();np.savez_compressed(stream,clean=clean,noisy=noisy,prediction=pred)
encoded=base64.b64encode(stream.getvalue()).decode()
load='''# Default is the real example used in the paper, embedded for portable reproduction.
# To select another segment, provide BOTH NPZ paths and a sample ID.
DATA_PATH = None
PREDICTION_PATH = None
SAMPLE_ID = '1672'
'''+f'EMBEDDED_SAMPLE_B64 = {encoded!r}\nEMBEDDED_RECEIPT = {receipt!r}\n'+'''
if DATA_PATH is None and PREDICTION_PATH is None:
    if str(SAMPLE_ID) != str(EMBEDDED_RECEIPT['sample_id']):
        raise ValueError('Another sample requires DATA_PATH and PREDICTION_PATH.')
    with np.load(BytesIO(base64.b64decode(EMBEDDED_SAMPLE_B64)),allow_pickle=False) as z:
        clean,noisy,pred=z['clean'],z['noisy'],z['prediction']
    record,q=EMBEDDED_RECEIPT['record_id'],EMBEDDED_RECEIPT['q']
else:
    if DATA_PATH is None or PREDICTION_PATH is None:raise ValueError('Provide both NPZ paths.')
    with np.load(DATA_PATH,allow_pickle=False) as z:
        data_ids=z['sample_id_test'].astype(str)
        idx=np.flatnonzero(data_ids==str(SAMPLE_ID))
        if len(idx)!=1:raise ValueError('Sample ID must match exactly one data row.')
        i=int(idx[0]);clean,noisy=z['clean_test'][i,0],z['noisy_test'][i,0]
        record,q=str(z['record_id_test'][i]),float(z['q_test'][i])
        assert int(z['sampling_rate'])==FS
    # U4 archives use numeric IDs; predictions are already in the original amplitude scale.
    with np.load(PREDICTION_PATH,allow_pickle=False) as z:
        idx=np.flatnonzero(z['sample_id'].astype(str)==str(SAMPLE_ID))
        if len(idx)!=1:raise ValueError('Sample ID must match exactly one prediction row.')
        pred=z['prediction'].reshape(len(z['sample_id']),-1)[int(idx[0])]
clean,noisy,pred=[np.asarray(v,dtype=np.float64).reshape(-1) for v in (clean,noisy,pred)]
assert clean.shape==noisy.shape==pred.shape==(LENGTH,)
assert all(np.isfinite(v).all() for v in (clean,noisy,pred))
ssd=float(np.sum((pred-clean)**2)); energy=float(np.sum(clean**2))
centered=float(np.sum((clean-clean.mean())**2)); noise_energy=float(np.sum((noisy-clean)**2))
assert min(energy,centered,noise_energy,ssd,float(np.sum(pred**2)))>0
row=pd.Series({'sample_id':str(SAMPLE_ID),'record_id':record,'q':float(q),
 'SSD':ssd,'MAD':float(np.max(abs(pred-clean))),'PRD':100*np.sqrt(ssd/centered),
 'CosSim':float(np.dot(clean,pred)/np.sqrt(energy*np.sum(pred**2))),
 'SNR_out':10*np.log10(energy/ssd),'DeltaSNR':10*np.log10(noise_energy/ssd)})
display(row.to_frame('Selected 3600-sample test segment'))
'''
plot=source[source.index('t=np.arange(3600)/360'):source.index("(OUT/'waveforms_3600_receipt.json')")]
plot=plot.replace("receipt.update({'samples':3600,'sampling_rate':360,'selection':'closest to median U4 PRD across 5012 test pairs',","receipt.update({'samples':3600,'sampling_rate':360,'selection':'published embedded example or explicitly selected sample ID',")
write('colab_draw_fig05_results.ipynb','Hình 5 — Kết quả ECG thực tế, 3600 mẫu',
      'Vẽ lại Hình 5 hiện tại từ dự đoán U4 đã lưu; không train, không inference lại và không tạo tín hiệu giả. Mẫu mặc định **1672, sel16795, q=1.26**, được chọn gần trung vị PRD của U4 trên 5012 cặp test. Ba hình: toàn đoạn 10 giây, phóng to quanh cực trị tham chiếu, và sai số. PRD dùng mẫu số tham chiếu đã trừ trung bình.',
      [('3. Nạp mẫu thật và tính lại chỉ số',load),('4. Vẽ ba phần và xem metadata',plot+'\nprint(json.dumps(receipt,indent=2))')])

# Preserve supplemental notebook intent, but remove stale 512 defaults and figure numbers.
p=NB/'colab_draw_fig06_loss.ipynb';backup(p);n=nbf.read(p,4)
n.cells[0].source='# Phụ — Lịch sử loss cho run 3600 mẫu\n\nTên tệp fig06 được giữ để tương thích. Notebook này không phải Hình 6 trong paper hiện tại. Mặc định dùng log U3–3600 đã có; muốn vẽ U4, hãy đặt LOG_CSV đúng run U4–3600. Không trộn loss của các protocol hoặc độ dài khác nhau.'
old=n.cells[1].source
begin=old.index('try:');end=old.index('LAMBDA_TIME')
n.cells[1].source=old[:begin]+'''# Upload the CSV to Colab or provide its Drive path; no automatic Drive mount.
LOG_FILENAME = 'training_u3_qtdb_mixed_3600_100ep.csv'
LOCAL_CANDIDATES = [Path.cwd()/'U3-3600/reports'/LOG_FILENAME,
                    Path.cwd().parent/'U3-3600/reports'/LOG_FILENAME,
                    Path.cwd()/LOG_FILENAME, Path('/content')/LOG_FILENAME]
LOG_CSV = next((p for p in LOCAL_CANDIDATES if p.is_file()),Path('/content')/LOG_FILENAME)
MODEL_LABEL = 'U3 (3600 samples)'
'''+old[end:]
for c in n.cells:
    if c.cell_type=='code':c.execution_count=None;c.outputs=[]
    c.source=c.source.replace('U4 MIX7','3600-sample run')
n.cells[1].source=n.cells[1].source.replace("Path('/content/drive/MyDrive/ECG_Denoising_Project/output/imgs')", "(Path('/content/paper_figures_3600') if Path('/content').exists() else Path.cwd()/'output/pdf/figures')")
n.cells[2].source=n.cells[2].source.replace("f'Chưa tìm thấy {LOG_FILENAME}. Hãy chép CSV từ Kaggle vào {DRIVE_LOG} '","f'Chưa tìm thấy {LOG_FILENAME}. Hãy tải CSV lên Colab '")
start=n.cells[2].source.index("if 'artifact' in history")
stop=n.cells[2].source.index('for column in required:',start)
n.cells[2].source=n.cells[2].source[:start]+'''run_info_path = LOG_CSV.parent/'run_info.json'
if run_info_path.is_file():
    import json
    info=json.loads(run_info_path.read_text(encoding='utf-8'))
    if info.get('config',{}).get('experiment',{}).get('input_length') != 3600:
        raise ValueError('Training log is not from a 3600-sample run.')
'''+n.cells[2].source[stop:]
n.cells[3].source='\n'.join("fig.suptitle(f'Diễn tiến hàm mất mát — {MODEL_LABEL}', fontsize=15, weight='bold')" if line.startswith('fig.suptitle(') else line for line in n.cells[3].source.splitlines())
n.cells[3].source=n.cells[3].source.replace('fig06_training_loss_u4_mix7','training_loss_3600')
nbf.write(n,p)
p=NB/'colab_draw_fig07_baseline_ecg.ipynb';backup(p);n=nbf.read(p,4)
n.cells[0].source='# Phụ — So sánh ECG 3600 mẫu với các baseline\n\nNotebook kiểm tra bổ sung, không được đánh số là Hình 7 trong paper hiện tại. Dùng cùng một cặp test và các dự đoán đã lưu. Bộ mô hình mặc định theo paper: U4, TFCDiff và DeScoD. Không inference lại.'
c=n.cells[1].source;begin=c.index('try:');end=c.index('DATA_FILENAME')
c=c[:begin]+c[end:]
c='\n'.join(line for line in c.splitlines() if "'CBAM–Transformer'" not in line and "'TCDAE'" not in line)
n.cells[1].source=c
n.cells[3].source=n.cells[3].source.replace('fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True, sharey=True)', 'ncols = 2 if len(panel_specs) <= 4 else 3\n    nrows = (len(panel_specs) + ncols - 1) // ncols\n    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False)')
for c in n.cells:
    if c.cell_type=='code':c.execution_count=None;c.outputs=[]
nbf.write(n,p)
print('Updated two supplemental notebooks; old versions backed up under',BACKUP)
