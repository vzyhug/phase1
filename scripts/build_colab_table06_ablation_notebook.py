"""Build the self-contained Colab evaluator for the U0-U4 ablation table."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
VARIANTS = ("U0", "U1", "U2", "U3", "U4")
ARCH = {
    "U0": {"id": "U0", "feature_block": "two_conv3_relu", "timestep": "sinusoidal_additive", "attention": "identity"},
    "U1": {"id": "U1", "feature_block": "hnf_multiscale_halfnorm_residual", "timestep": "sinusoidal_additive", "attention": "identity"},
    "U2": {"id": "U2", "feature_block": "two_conv3_relu", "timestep": "sinusoidal_film_scale_shift", "attention": "identity"},
    "U3": {"id": "U3", "feature_block": "hnf_multiscale_halfnorm_residual", "timestep": "sinusoidal_film_scale_shift", "attention": "identity"},
    "U4": {"id": "U4", "feature_block": "hnf_multiscale_halfnorm_residual", "timestep": "sinusoidal_film_scale_shift", "attention": "self_attention_4head"},
}


def main():
    train = {v: nbf.read(NOTEBOOKS / f"kaggle_ablation_{v.lower()}_all_noise_512_100ep.ipynb", as_version=4)
             for v in VARIANTS}
    sources = {v: "\n\n".join((train[v].cells[6].source.split("\nwith torch.no_grad():", 1)[0],
                                  train[v].cells[8].source)) for v in VARIANTS}
    preprocessing = train["U4"].cells[10].source
    retry = train["U4"].cells[4].source.split("def wfdb_read_with_retry", 1)[1].split("\nSEED =", 1)[0]
    retry = "def wfdb_read_with_retry" + retry
    helpers = (ROOT / "scripts/ablation512_evaluation.py").read_text(encoding="utf-8")
    stats = (ROOT / "scripts/table02_test_statistics.py").read_text(encoding="utf-8")

    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [
        md("""# Bảng VI — đánh giá ablation U0–U4 trên QTDB test 512

Notebook này đánh giá năm checkpoint U0–U4 trên cùng tập QTDB test giữ riêng, cùng các cặp nhiễu NSTDB MIX7, cùng seed và sampler. Không huấn luyện lại. Metric chính: RMSE, PRD_E, ΔSNR và latency. Chất lượng tính trên phần ECG hợp lệ trong đoạn 512 (offset 16 đến hết chiều dài chưa pad); latency là thời gian suy luận toàn đoạn 512, batch hóa, một shot, DDIM 50 bước.

Trước khi chạy: tải đủ 5 checkpoint best_u0_mix7_protocol1_mixed512_100ep_v1.pth đến best_u4_mix7_protocol1_mixed512_100ep_v1.pth vào MyDrive/table06/checkpoints/. Bật Colab GPU và Internet. Kết quả/chunk được lưu trên Drive để chạy lại sau khi Colab ngắt. Giữ cùng loại GPU khi resume; đổi RUN_TAG nếu đổi GPU hoặc cấu hình.

Chỉ xuất table06_rows.tex chính thức khi đủ cả năm mô hình trên toàn bộ test."""),
        md("## 1. Cài thư viện và cấu hình"),
        code("""import importlib.util, subprocess, sys
requirements = {'wfdb': 'wfdb>=4.1,<5', 'scipy': 'scipy>=1.10', 'pandas': 'pandas>=2.0', 'numpy': 'numpy>=1.21'}
missing = [package for module, package in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
import gc, hashlib, json, math, platform, random, time
from pathlib import Path
import numpy as np, pandas as pd, scipy, torch, wfdb
from scipy import signal
from tqdm.auto import tqdm
from IPython.display import display
SEED = 1234
WEIGHTS = 'ema'
METRIC_REGION = 'valid'
DDIM_STEPS, DDIM_ETA, SHOTS = 50, 0.0, 1
BATCH_SIZE, CHUNK_SIZE, WARMUP_BATCHES = 8, 128, 3
MAX_RUNTIME_HOURS = 4.5
RUN_TAG = 'fulltest_valid_ddim50_ema_v1'
CHECKPOINT_DIR_IN_DRIVE = Path('/content/drive/MyDrive/table06/checkpoints')
OUTPUT_DIR_IN_DRIVE = Path('/content/drive/MyDrive/table06/output') / RUN_TAG
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type != 'cuda': raise RuntimeError('Bảng VI cần Colab GPU để đo latency.')
if CHUNK_SIZE % BATCH_SIZE: raise ValueError('CHUNK_SIZE phải chia hết cho BATCH_SIZE.')
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print('GPU:', torch.cuda.get_device_name(0))"""),
        md("## 2. Kết nối Drive và kiểm tra checkpoint"),
        code("""from google.colab import drive
drive.mount('/content/drive')
CHECKPOINT_DIR = CHECKPOINT_DIR_IN_DRIVE
OUTPUT_DIR = OUTPUT_DIR_IN_DRIVE
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_CHECKPOINTS = {f'U{i}': f'best_u{i}_mix7_protocol1_mixed512_100ep_v1.pth' for i in range(5)}
missing = [name for name in EXPECTED_CHECKPOINTS.values() if not (CHECKPOINT_DIR / name).is_file()]
if missing: raise FileNotFoundError(f'Missing checkpoints: {missing}')
print('Đã tìm thấy đủ năm checkpoint.')"""),
        md("## 3. Mã nguồn mô hình và tiền xử lý (nhúng từ notebook train)"),
        code("EXPECTED_ARCHITECTURES = " + repr(ARCH) +
             "\nNETWORK_SOURCES = " + repr(sources) +
             "\nPREPROCESSING_SOURCE = " + repr(preprocessing) +
             "\nPREPROCESSING_SHA256 = hashlib.sha256(PREPROCESSING_SOURCE.encode('utf-8')).hexdigest()\n" +
             "TEST_RECORDS = ('sel123','sel233','sel302','sel307','sel820','sel853','sel16420','sel16795',\n" +
             "                'sele0106','sele0121','sel32','sel49','sel14046','sel15814')\n" +
             "TARGET_FS, LENGTH, MAX_UNPADDED, INSERT_OFFSET = 360, 512, 496, 16\n" +
             "PHYSIONET_QT = 'qtdb/1.0.0'\n" + retry + "\n" +
             "preprocess_globals = {'np': np, 'pd': pd, 'torch': torch, 'signal': signal, 'wfdb': wfdb,\n" +
             "                      'tqdm': tqdm, 'time': time, 'Path': Path,\n" +
             "                      'TEST_RECORDS': TEST_RECORDS, 'TARGET_FS': TARGET_FS, 'LENGTH': LENGTH,\n" +
             "                      'MAX_UNPADDED': MAX_UNPADDED, 'INSERT_OFFSET': INSERT_OFFSET,\n" +
             "                      'PHYSIONET_QT': PHYSIONET_QT, 'wfdb_read_with_retry': wfdb_read_with_retry}\n" +
             "exec(PREPROCESSING_SOURCE, preprocess_globals)\n" +
             "clean_segments_for_record = preprocess_globals['clean_segments_for_record']\n" +
             "print('SHA256 preprocessing:', PREPROCESSING_SHA256)"),
        md("## 4. Các hàm kiểm tra, dựng test chung và tính metric"),
        code(stats + "\n\n" + helpers),
        md("## 5. Kiểm tra đồng nhất cấu hình và tạo test MIX7"),
        code("""CHECKPOINTS, CHECKPOINT_RECEIPTS, REFERENCE = checkpoint_preflight(
    CHECKPOINT_DIR, NETWORK_SOURCES, EXPECTED_ARCHITECTURES)
display(pd.DataFrame([{'model': v, 'best_epoch': CHECKPOINT_RECEIPTS[v]['best_epoch'],
                      'parameters': CHECKPOINT_RECEIPTS[v]['parameters'],
                      'best_val_loss': CHECKPOINT_RECEIPTS[v]['best_validation_loss_raw'],
                      'sha256': CHECKPOINT_RECEIPTS[v]['checkpoint_sha256']}
                     for v in ('U0','U1','U2','U3','U4')]))
clean, noisy, manifest, DATA_RECEIPT = full_test_pairs(
    REFERENCE, OUTPUT_DIR/'data', PREPROCESSING_SHA256, clean_segments_for_record,
    lambda meta, audit, records: validate_test_statistics(meta, audit, records))
print('Test pairs:', len(clean), '| scope:', DATA_RECEIPT['scope'])
display(manifest.groupby('noise_group').size().rename('N').reset_index())"""),
        md("## 6. Chạy suy luận và tiếp tục từ các chunk đã lưu"),
        code("""EVAL_CONFIG = {'weights': WEIGHTS, 'metric_region': METRIC_REGION, 'steps': DDIM_STEPS,
               'eta': DDIM_ETA, 'shots': SHOTS, 'seed': SEED, 'batch_size': BATCH_SIZE,
               'chunk_size': CHUNK_SIZE, 'warmup_batches': WARMUP_BATCHES}
for variant in ('U0','U1','U2','U3','U4'):
    saved_dir = OUTPUT_DIR/'evaluation'/variant
    saved = sorted(saved_dir.glob('chunk_*.npz')) if saved_dir.exists() else []
    print(f'{variant}: tìm thấy {len(saved)} chunk đã lưu.')
deadline = time.perf_counter() + MAX_RUNTIME_HOURS * 3600
RESULTS, COMPLETE = {}, {}
for variant in ('U0','U1','U2','U3','U4'):
    print('===', variant, '===', flush=True)
    model = load_variant(variant, CHECKPOINTS[variant], CHECKPOINT_RECEIPTS[variant], NETWORK_SOURCES, WEIGHTS, DEVICE)
    frame, complete = evaluate_chunks(variant, model, clean, noisy, manifest, DATA_RECEIPT,
        CHECKPOINT_RECEIPTS[variant], EVAL_CONFIG, OUTPUT_DIR/'evaluation', DEVICE, deadline)
    RESULTS[variant], COMPLETE[variant] = frame, complete
    print(variant, 'complete:', complete, '|', len(frame), '/', len(clean))
    del model; gc.collect(); torch.cuda.empty_cache()
    if time.perf_counter() >= deadline:
        print('Runtime limit reached; rerun to continue from saved chunks.')
        break
SUMMARY, BY_NOISE, OFFICIAL = summarize_results(RESULTS, COMPLETE, DATA_RECEIPT, EVAL_CONFIG, OUTPUT_DIR)
display(SUMMARY)
if COMPLETE.get('U4') and DATA_RECEIPT['scope'] == 'FULL_TEST':
    display(BY_NOISE.loc[BY_NOISE.variant == 'U4',
        ['noise_group','N','rmse_mean','prd_e_pct_mean','delta_snr_db_mean']])
    print('Table VII LaTeX rows:', OUTPUT_DIR/'table07_rows.tex')
print('Official full Table VI ready:', OFFICIAL)
if OFFICIAL: print('LaTeX rows:', OUTPUT_DIR/'table06_rows.tex')
else: print('Partial only: rerun with the same GPU/config to resume.')"""),
        md("## 7. Output trên Google Drive"),
        code("""print('Folder:', OUTPUT_DIR)
print('Main summary:', OUTPUT_DIR/'summary_u0_u4.csv')
print('LaTeX rows:', OUTPUT_DIR/'table06_rows.tex')
print('Table VII LaTeX rows:', OUTPUT_DIR/'table07_rows.tex')
print('Table VII group CSV:', OUTPUT_DIR/'table07_u4_by_noise.csv')
print('Per-sample metrics: evaluation/U0..U4/metrics_per_sample.csv')
print('Common manifest:', OUTPUT_DIR/'data/pair_manifest.csv')
print('Data receipt:', OUTPUT_DIR/'data/data_receipt.json')"""),
    ]
    cells.insert(1, md("""## Resume after a Colab interruption

Reopen this same notebook, reconnect Google Drive, then choose **Runtime → Run all**. Keep the folder `/content/drive/MyDrive/table06/output/fulltest_valid_ddim50_ema_v1/` and keep the same GPU type and evaluation settings. The notebook reloads the cached QTDB segments and NSTDB noise; for each model it verifies and reuses existing `chunk_*.npz` files, then computes only missing chunks. A chunk interrupted before its atomic save is recomputed. The run cell prints how many saved chunks it found for U0–U4.

Do not delete the output folder or change `RUN_TAG`, batch size, DDIM settings, weights, or metric region when resuming. If you need to change the GPU or settings, set a new `RUN_TAG` and start a separate evaluation. When all five models are complete, the notebook writes `table06_rows.tex` and the summary CSV."""))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "colab": {"name": "colab_table06_ablation_u0_u4.ipynb", "provenance": []}}
    path = NOTEBOOKS / "colab_table06_ablation_u0_u4.ipynb"
    nbf.write(nb, path)
    print(path)


if __name__ == "__main__":
    main()

