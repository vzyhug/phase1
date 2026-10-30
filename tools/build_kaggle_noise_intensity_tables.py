"""Build a standalone Kaggle notebook using the audited Table IV inference source."""
import ast
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/evaluate-proposed-vs-tfcdiff-mixed-3600.ipynb'
TARGET = ROOT / 'notebooks/kaggle_table4_metrics_by_noise_intensity.ipynb'
base = nbf.read(SOURCE, as_version=4)
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def code(s): cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))

md('''
# Table IV models: metrics by noise intensity (QTDB, Kaggle)

Evaluate the **13 saved models in Table IV of `paper-eng.tex`**, without training.
Each metric has its own table: model rows and four noise-intensity columns.

**Run All on Kaggle:**
1. Add `common_qtdb_mixed_bwem_ma_3600_ntype1.npz`.
2. Add either the previous evaluation output (13 `*_predictions.npz` plus
   `evaluation_metadata.json`), or the saved checkpoints: Proposed `.pth` and
   `comparative_checkpoints_bundle.zip` (or the corresponding loose H5/PTH files).
3. With checkpoints only, enable GPU. The existing Table IV inference pipelines
   are embedded below, including architecture source; no training or git clone.

`MODE="auto"` uses validated predictions if all 13 are available; otherwise it
runs the saved-checkpoint evaluation. `MODE="cached"` needs no GPU/TensorFlow.
`MODE="inference"` executes the checkpoint pipeline; its existing verified caches
for Proposed/TFCDiff can still be reused.

Outputs: seven metric tables (**SSD, RMSE, MAD, PRD, cosine similarity, output SNR,
SNR improvement**) in CSV, HTML, and LaTeX; numeric mean/SD tables, sample-level
metrics, bin counts, an overall summary, and a reproducibility receipt.
''')
md('''
## Context & methods

Bins use the dataset's **`q_test` peak-to-peak noise scaling coefficient**, not
input SNR in dB: `[0.2,0.6)`, `[0.6,1.0)`, `[1.0,1.5)`, `[1.5,2.0]`.
Boundary values 0.6, 1.0, and 1.5 belong to the bin on their right; 2.0 belongs
to the last bin. This is a stratification of the existing test pairs, not a new
noise generation experiment; the same pairs and bin membership apply to every model.

Compute metrics **per segment first**, then report arithmetic mean ± sample SD
within each bin. PRD is Table IV's mean-centered-reference definition:
`100 * sqrt(SSD / sum((clean - mean(clean))**2))`.
MAD means **maximum** absolute difference. Cosine similarity is uncentered.
SSD/RMSE/MAD/PRD: lower is better; CosSim/SNR_out/DeltaSNR: higher is better.

### Key assumptions
Preserve Table IV evaluation lengths: 3600 points except DF--FCN-DAE,
CBAM--Attention-Skip, and CBAM--ECA-Skip at **3584** (marked `*`).
Those three rows are a separate comparison group; do not rank them jointly with
3600-point rows. No output renormalization is performed during metric calculation.
The model pipelines, seed (2024), and checkpoints match the original evaluation.
SD describes variation across segments, not uncertainty across independent runs.
No significance claim follows from the means alone. Latency is omitted because
the original pipelines use different timing scopes.
''')
md('### 1. Parameters and input discovery')
code('''
from pathlib import Path
import hashlib, json, os, platform, sys
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, HTML

MODE = "auto"  # auto | cached | inference
DATA_PATH = None
PREDICTION_DIR = None  # exact directory containing the 13 NPZs, if names are ambiguous
PROPOSED_PATH = None
TFCDIFF_PATH = None
COMPARATIVE_BUNDLE_PATH = None
OUTPUT_DIR = None
DATA_NAME = "common_qtdb_mixed_bwem_ma_3600_ntype1.npz"
EXPECTED_DATA_SHA256 = "517bfe0b825fadb05f272e73c205508de034f8d3d403e384b1e1a4afb6c26a4f"
EXPECTED_PROPOSED_SHA256 = "61a34b9802b9368f57588e4c2176844307809147c2f14f5c1695e1d7cd218072"
EXPECTED_TFCDIFF_SHA256 = "11ce74ff739e6984e2c42aa1919662c4fd66c43e910e11a59bc3117c1d24509f"
SEARCH_ROOTS = [Path('/kaggle/input'), Path('/kaggle/working'), Path.cwd()]
WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd() / 'output'
TABLE_OUT = Path(OUTPUT_DIR) if OUTPUT_DIR else WORK / 'table4_noise_intensity'
INFERENCE_OUT = TABLE_OUT / 'inference'
TABLE_OUT.mkdir(parents=True, exist_ok=True)
assert MODE in {'auto', 'cached', 'inference'}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def find_files(name, roots=None):
    return sorted({p.resolve() for root in (roots or SEARCH_ROOTS) if root.exists()
                   for p in root.rglob(name) if p.is_file()})

if DATA_PATH:
    data_path = Path(DATA_PATH).resolve()
else:
    candidates = find_files(DATA_NAME)
    if len(candidates) != 1:
        raise RuntimeError(f'Set DATA_PATH explicitly; found {len(candidates)} matches: {candidates}')
    data_path = candidates[0]
data_hash = sha256_file(data_path)
assert data_hash == EXPECTED_DATA_SHA256, 'This is not the audited Table IV test bundle.'
print('Data:', data_path)
print('Output:', TABLE_OUT)
''')

# Extract exact source checkpoint hashes without executing the source notebook.
tree = ast.parse(base.cells[2].source)
hashes = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'WEIGHT_HASHES' for t in n.targets))
code('WEIGHT_HASHES = ' + repr(hashes) + '\n' + textwrap.dedent('''
# Table IV order: 3600-point group first, then three explicitly marked 3584 rows.
MODEL_SPECS = [
    ('TFCDiff', 'TFCDiff', 'tfcdiff_predictions.npz', 3600, 'TFCDiff/model.pth'),
    ('DeScoD', 'DeScoD', 'descod_predictions.npz', 3600, 'DeScoD/model.pth'),
    ('DeepFilter_DRNN', 'DF--DRNN', 'DeepFilter_DRNN_predictions.npz', 3600, 'DeepFilter-master/DRNN_.best.weights.h5'),
    ('DeepFilter_Vanilla_L', 'DF--Vanilla-L', 'DeepFilter_Vanilla_L_predictions.npz', 3600, 'DeepFilter-master/Vanilla_L_.best.weights.h5'),
    ('DeepFilter_Vanilla_NL', 'DF--Vanilla-NL', 'DeepFilter_Vanilla_NL_predictions.npz', 3600, 'DeepFilter-master/Vanilla_NL_.best.weights.h5'),
    ('DeepFilter_Multibranch_LANL', 'DF--Multibranch LANL', 'DeepFilter_Multibranch_LANL_predictions.npz', 3600, 'DeepFilter-master/Multibranch_LANL_.best.weights.h5'),
    ('DeepFilter_Multibranch_LANLD', 'DF--Multibranch LANLD', 'DeepFilter_Multibranch_LANLD_predictions.npz', 3600, 'DeepFilter-master/Multibranch_LANLD_.best.weights.h5'),
    ('TCDAE', 'TCDAE', 'TCDAE_predictions.npz', 3600, 'TCDAE/Transformer_DAE_.best.weights.h5'),
    ('CBAM_Transformer_DAE', 'CBAM--Transformer', 'CBAM_Transformer_DAE_predictions.npz', 3600, 'CBAM-DAE/Transformer_DAE_.best.weights.h5'),
    ('Proposed', 'Proposed (HNF--FiLM 1D U-Net)', 'proposed_predictions.npz', 3600, None),
    ('DeepFilter_FCN_DAE', 'DF--FCN-DAE *', 'DeepFilter_FCN_DAE_predictions.npz', 3584, 'DeepFilter-master/FCN_DAE_.best.weights.h5'),
    ('CBAM_Attention_Skip_DAE', 'CBAM--Attention-Skip *', 'CBAM_Attention_Skip_DAE_predictions.npz', 3584, 'CBAM-DAE/Attention_Skip_DAE_.best.weights.h5'),
    ('CBAM_ECA_Skip_DAE', 'CBAM--ECA-Skip *', 'CBAM_ECA_Skip_DAE_predictions.npz', 3584, 'CBAM-DAE/ECA_Skip_DAE_.best.weights.h5'),
]
MODEL_ORDER = [s[0] for s in MODEL_SPECS]
MODEL_LABELS = {s[0]: s[1] for s in MODEL_SPECS}
BIN_EDGES = np.array([0.2, 0.6, 1.0, 1.5, 2.0], dtype=np.float64)
BIN_LABELS = ['0.2-0.6', '0.6-1.0', '1.0-1.5', '1.5-2.0']

def intensity_bins(q):
    q = np.asarray(q, dtype=np.float64)
    if not np.isfinite(q).all() or np.any((q < BIN_EDGES[0]) | (q > BIN_EDGES[-1])):
        raise ValueError('q must be finite and within [0.2, 2.0]; no sample is silently dropped.')
    return np.minimum(np.searchsorted(BIN_EDGES, q, side='right')-1, 3)
'''))
md('### 2. Read the common test set and audit noise bins')
code('''
with np.load(data_path, allow_pickle=False) as z:
    clean = np.ascontiguousarray(z['clean_test'], dtype=np.float32)
    noisy = np.ascontiguousarray(z['noisy_test'], dtype=np.float32)
    sample_id = z['sample_id_test'].astype(np.int64)
    record_id = z['record_id_test'].astype(str)
    q_test = z['q_test'].astype(np.float64)
    train_val = set()
    for key in ('record_id_train', 'record_id_val'):
        if key in z.files: train_val.update(z[key].astype(str))
assert clean.shape == noisy.shape == (5012, 1, 3600)
assert len(sample_id) == len(np.unique(sample_id)) == len(record_id) == len(q_test) == 5012
assert not set(record_id).intersection(train_val), 'Held-out records overlap train/validation.'
assert np.isfinite(clean).all() and np.isfinite(noisy).all()
bin_index = intensity_bins(q_test)
counts = pd.DataFrame({
    'Noise intensity q': BIN_LABELS,
    'Interval': ['[0.2,0.6)', '[0.6,1.0)', '[1.0,1.5)', '[1.5,2.0]'],
    'N': np.bincount(bin_index, minlength=4),
    'Records': [len(np.unique(record_id[bin_index == i])) for i in range(4)],
})
assert counts.N.gt(0).all() and counts.N.sum() == len(sample_id)
counts.to_csv(TABLE_OUT / 'noise_bin_counts.csv', index=False)
display(counts)
''')
md('''
### 3. Validate saved predictions or select checkpoint inference

Every archive must have the exact dataset hash, unique sample IDs, expected
output length, and finite predictions. IDs are explicitly aligned to the common
test order. The checkpoint identity is checked against the archive or the
adjacent evaluation receipt. Ambiguous matches require `PREDICTION_DIR`.
''')
code('''
def prediction_array(saved, length):
    p = np.asarray(saved['prediction'], dtype=np.float32)
    if p.ndim == 3 and p.shape[1] == 1: p = p[:, 0, :]
    elif p.ndim == 3 and p.shape[2] == 1: p = p[:, :, 0]
    if p.shape != (len(sample_id), length) or not np.isfinite(p).all():
        raise ValueError(f'Invalid prediction shape/values: {p.shape}, expected {(len(sample_id),length)}')
    return p

def validate_archive(path, spec, return_prediction=False):
    name, label, filename, length, weight_rel = spec
    expected_weight = EXPECTED_PROPOSED_SHA256 if name == 'Proposed' else WEIGHT_HASHES[weight_rel]
    with np.load(path, allow_pickle=False) as z:
        if str(z['data_sha256'].item()) != data_hash: raise ValueError('Dataset hash mismatch')
        ids = np.asarray(z['sample_id'], dtype=np.int64)
        if ids.shape != sample_id.shape or len(np.unique(ids)) != len(ids) or set(ids) != set(sample_id):
            raise ValueError('Missing, duplicate, or unrelated sample IDs')
        pred = prediction_array(z, length)
        if 'checkpoint_sha256' in z.files:
            actual_weight = str(z['checkpoint_sha256'].item())
        else:
            receipt = json.loads((path.parent / 'evaluation_metadata.json').read_text(encoding='utf-8'))
            if receipt['data_sha256'] != data_hash: raise ValueError('Receipt dataset mismatch')
            actual_weight = receipt.get('comparative_weight_sha256', {}).get(weight_rel)
        if actual_weight != expected_weight: raise ValueError(f'Checkpoint identity mismatch: {name}')
        if return_prediction:
            order = {int(v): i for i,v in enumerate(ids)}
            return pred[[order[int(v)] for v in sample_id]]
    return True

prediction_paths, cache_problems = {}, {}
for spec in MODEL_SPECS:
    roots = [Path(PREDICTION_DIR)] if PREDICTION_DIR else SEARCH_ROOTS
    candidates = find_files(spec[2], roots)
    valid, problems = [], []
    for path in candidates:
        try:
            validate_archive(path, spec)
            valid.append(path)
        except Exception as exc:
            problems.append(f'{path}: {exc}')
    if len(valid) > 1:
        raise RuntimeError(f'Multiple validated caches for {spec[0]}; set PREDICTION_DIR: {valid}')
    if valid: prediction_paths[spec[0]] = valid[0]
    else: cache_problems[spec[0]] = problems or ['No prediction archive found']

NEED_INFERENCE = MODE == 'inference' or len(prediction_paths) != len(MODEL_SPECS)
if MODE == 'cached' and NEED_INFERENCE:
    raise RuntimeError('MODE=cached needs all 13 valid predictions and provenance: ' + json.dumps(cache_problems, indent=2))
print('Validated cached models:', len(prediction_paths), '/', len(MODEL_SPECS))
print('Run saved-checkpoint inference:', NEED_INFERENCE)
''')
md('''
### 4. Saved-checkpoint inference (automatically skipped when caches are complete)

The following guarded cells reuse the existing Table IV notebook's strict model
loading and embedded architecture definitions. They need GPU and TensorFlow/Keras
only if inference is necessary. The complete test set is inferred before binning;
changing bin boundaries therefore does not change diffusion samples or batches.
''')
for i in [1,2,3,4,5,6,7,9,11,12,13,14,15]:
    src = base.cells[i].source
    if i == 1:
        src = src.replace('DATA_PATH = None', 'DATA_PATH = str(data_path)')
        src = src.replace('PROPOSED_PATH = None', 'PROPOSED_PATH = globals().get("PROPOSED_PATH")')
        src = src.replace('TFCDIFF_PATH = None', 'TFCDIFF_PATH = globals().get("TFCDIFF_PATH")')
        src = '\n'.join('OUT = INFERENCE_OUT' if l.startswith('OUT = ') else l for l in src.splitlines())
    if i == 2:
        src = src.replace('COMPARATIVE_BUNDLE_PATH = None', 'COMPARATIVE_BUNDLE_PATH = globals().get("COMPARATIVE_BUNDLE_PATH")')
    code('if NEED_INFERENCE:\n' + textwrap.indent(src, '    '))

md('### 5. Require complete inference outputs and checkpoint provenance')
code('''
if NEED_INFERENCE:
    if (status_df.status == 'FAILED').any():
        raise RuntimeError('At least one checkpoint failed; inspect checkpoint_status.csv before publishing tables.')
    missing = [s[0] for s in MODEL_SPECS if not (INFERENCE_OUT/s[2]).is_file()]
    if missing: raise RuntimeError(f'Cannot publish partial 13-model tables; missing: {missing}')
    # The original evaluator records exact hashes in its evaluation receipt.
    prediction_paths = {s[0]: INFERENCE_OUT/s[2] for s in MODEL_SPECS}
    for spec in MODEL_SPECS: validate_archive(prediction_paths[spec[0]], spec)
print('All 13 models ready. No training was performed.')
''')
md('### 6. Calculate per-segment metrics, preserving each model’s evaluation length')
code('''
METRICS = {
    'SSD': ('SSD (lower is better)', 3),
    'RMSE': ('RMSE (lower is better)', 4),
    'MAD': ('MAD: maximum absolute difference (lower is better)', 4),
    'PRD': ('PRD, mean-centered reference (%) (lower is better)', 3),
    'CosSim': ('Cosine similarity (higher is better)', 4),
    'SNR_out': ('Output SNR (dB) (higher is better)', 3),
    'DeltaSNR': ('SNR improvement (dB) (higher is better)', 3),
}

def segment_metrics(reference, observed, prediction):
    x, y, p = [np.asarray(v, dtype=np.float64) for v in (reference, observed, prediction)]
    assert x.ndim == 2 and x.shape == y.shape == p.shape
    e = p-x
    ssd = np.sum(e*e, axis=1)
    energy = np.sum(x*x, axis=1)
    centered_energy = np.sum((x-x.mean(axis=1, keepdims=True))**2, axis=1)
    pred_energy = np.sum(p*p, axis=1)
    noise_energy = np.sum((y-x)**2, axis=1)
    if np.any(energy <= 0) or np.any(centered_energy <= 0) or np.any(pred_energy <= 0):
        raise ValueError('Zero-energy reference or prediction: undefined PRD/cosine, not silently clamped.')
    with np.errstate(divide='ignore'):
        snr_in = 10*np.log10(energy/noise_energy)
        snr_out = 10*np.log10(energy/ssd)
    return pd.DataFrame({
        'SSD': ssd, 'RMSE': np.sqrt(ssd/x.shape[1]),
        'MAD': np.max(np.abs(e), axis=1),
        'PRD': 100*np.sqrt(ssd/centered_energy),
        'CosSim': np.sum(x*p, axis=1)/np.sqrt(energy*pred_energy),
        'SNR_in': snr_in, 'SNR_out': snr_out, 'DeltaSNR': snr_out-snr_in,
    })

frames, archive_receipts = [], []
for spec in MODEL_SPECS:
    name, label, filename, length, weight_rel = spec
    path = prediction_paths[name]
    pred = validate_archive(path, spec, return_prediction=True)
    batches = []
    for start in range(0, len(sample_id), 128):
        stop = min(start+128, len(sample_id))
        batches.append(segment_metrics(clean[start:stop,0,:length], noisy[start:stop,0,:length], pred[start:stop]))
    frame = pd.concat(batches, ignore_index=True)
    frame.insert(0, 'model', name)
    frame['metric_length'] = length
    frame['sample_id'], frame['record_id'], frame['q'] = sample_id, record_id, q_test
    frame['noise_bin'] = pd.Categorical(np.array(BIN_LABELS)[bin_index], categories=BIN_LABELS, ordered=True)
    if not np.isfinite(frame[list(METRICS)+['SNR_in']].to_numpy()).all():
        raise ValueError(f'{name}: undefined/infinite metric; inspect segment-level inputs before reporting means.')
    frames.append(frame)
    archive_receipts.append({'model':name, 'file':str(path), 'sha256':sha256_file(path), 'metric_length':length})
    del pred
detail = pd.concat(frames, ignore_index=True)
assert len(detail) == 13*5012
assert not detail.duplicated(['model','sample_id']).any()
assert detail.groupby(['model','noise_bin'], observed=True).size().unstack().reindex(MODEL_ORDER).eq(counts.N.to_numpy()).all().all()
detail.to_csv(TABLE_OUT/'per_segment_metrics.csv.gz', index=False, compression='gzip')
summary = detail.groupby('model', sort=False)[list(METRICS)+['SNR_in']].mean().reindex(MODEL_ORDER)
summary.to_csv(TABLE_OUT/'overall_metrics.csv')
print('Computed', len(detail), 'model/segment rows; all models share exactly the same bin counts.')
''')
md('''
## Results

Each table below has the requested four intensity columns. Cells are
**mean ± sample SD**, calculated from the actual segments in that bin.
`*` marks a 3584-point model; all other rows use 3600 points.
The CSV files ending in `_mean.csv` contain plain numeric means for paper tables.
''')
code('''
def metric_tables(metric):
    grouped = detail.groupby(['model','noise_bin'], observed=True)[metric]
    mean = grouped.mean().unstack().reindex(index=MODEL_ORDER, columns=BIN_LABELS)
    sd = grouped.std(ddof=1).unstack().reindex(index=MODEL_ORDER, columns=BIN_LABELS)
    n = grouped.count().unstack().reindex(index=MODEL_ORDER, columns=BIN_LABELS)
    reconstructed = (mean*n).sum(axis=1)/n.sum(axis=1)
    np.testing.assert_allclose(reconstructed, summary.loc[MODEL_ORDER,metric], rtol=1e-12, atol=1e-12)
    for table in (mean,sd,n):
        table.index = [MODEL_LABELS[v] for v in MODEL_ORDER]
        table.index.name = 'Model'
        table.columns.name = 'Noise intensity q'
    decimals = METRICS[metric][1]
    formatted = pd.DataFrame(index=mean.index, columns=mean.columns)
    for col in BIN_LABELS:
        formatted[col] = [f'{m:.{decimals}f} ± {s:.{decimals}f}' for m,s in zip(mean[col],sd[col])]
    return mean, sd, n, formatted

exported_tables = {}
def show_metric(metric):
    mean, sd, n, formatted = metric_tables(metric)
    for suffix, table in [('mean',mean),('sd',sd),('n',n),('mean_sd',formatted)]:
        table.to_csv(TABLE_OUT/f'{metric}_{suffix}.csv')
    caption = METRICS[metric][0] + '; mean ± sample SD. *: 3584 points; other rows: 3600 points.'
    styler = formatted.style.set_caption(caption).set_properties(**{'text-align':'right','white-space':'nowrap'})
    styler = styler.set_table_styles([
        {'selector':'caption','props':[('font-size','15px'),('font-weight','bold'),('text-align','left'),('padding','8px')]},
        {'selector':'th','props':[('text-align','left'),('padding','6px')]},
        {'selector':'td','props':[('padding','6px')]},
    ])
    html = '<meta charset="utf-8">'+styler.to_html()
    (TABLE_OUT/f'{metric}.html').write_text(html, encoding='utf-8')
    # Escape text safely, then use LaTeX's own math symbol for ±.
    latex = formatted.to_latex(escape=True, column_format='lrrrr', caption=caption,
                              label=f'tab:intensity_{metric.lower()}').replace('±', r'$\pm$')
    (TABLE_OUT/f'{metric}.tex').write_text(latex, encoding='utf-8')
    exported_tables[metric] = {'html':html,'latex':latex}
    display(styler)
''')
for metric, title in [('SSD','SSD'),('RMSE','RMSE'),('MAD','MAD'),('PRD','PRD (%)'),('CosSim','Cosine similarity'),('SNR_out','Output SNR (dB)'),('DeltaSNR','SNR improvement (dB)')]:
    md('### '+title)
    code(f'show_metric({metric!r})')

md('### Checks, reproducibility receipt, and downloads')
code('''
# Optional reconciliation against the exact original overall evaluation CSV.
comparison_rows = []
reference_paths = sorted({p.parent/'summary_metrics_paper_protocol.csv' for p in prediction_paths.values()})
reference_paths = [p for p in reference_paths if p.is_file()]
if len(reference_paths) == 1:
    ref = pd.read_csv(reference_paths[0]).set_index('model')
    mapping = {'SSD':'SSD','MAD':'MAD','PRD':'PRD_standard','CosSim':'COS_SIM','SNR_out':'SNR_out','DeltaSNR':'ImSNR'}
    for new, old in mapping.items():
        a = summary.loc[MODEL_ORDER,new].to_numpy()
        b = ref.loc[MODEL_ORDER,old].to_numpy()
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
        comparison_rows.append({'metric':new,'max_absolute_error':float(np.max(np.abs(a-b)))})
    display(pd.DataFrame(comparison_rows))

receipt = {
    'experiment':'Table IV metrics stratified by existing q_test',
    'data_file':str(data_path),'data_sha256':data_hash,
    'source_notebook':'evaluate-proposed-vs-tfcdiff-mixed-3600.ipynb',
    'requested_mode':MODE,'inference_executed':NEED_INFERENCE,
    'test_samples':len(sample_id),'models':len(MODEL_SPECS),
    'bin_edges':BIN_EDGES.tolist(),'intervals':counts.Interval.tolist(),
    'bin_counts':counts.N.astype(int).tolist(),'sd_ddof':1,
    'prd_definition':'100*sqrt(sum((prediction-clean)^2)/sum((clean-mean(clean))^2))',
    'mad_definition':'max(abs(prediction-clean))',
    'prediction_archives':archive_receipts,'overall_reconciliation':comparison_rows,
    'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
}
(TABLE_OUT/'experiment_metadata.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
(TABLE_OUT/'all_metric_tables.tex').write_text('\\n\\n'.join(v['latex'] for v in exported_tables.values()), encoding='utf-8')
(TABLE_OUT/'all_metric_tables.html').write_text('<meta charset="utf-8">'+'\\n'.join(v['html'] for v in exported_tables.values()),encoding='utf-8')
import zipfile
archive = TABLE_OUT.parent/'table4_noise_intensity_tables.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(TABLE_OUT.iterdir()):
        if path.is_file(): z.write(path, arcname=path.name)
print('Complete: 7 metric tables × 13 models × 4 intensity bins.')
print('Results:', TABLE_OUT)
print('Download:', archive)
''')
from noise_intensity_curve_cells import curve_cells
cells.extend(curve_cells())

md('''
## Takeaways

Use the seven executed tables above for reporting. Means are sample-weighted,
and every metric/bin cell is traceable to `per_segment_metrics.csv.gz`.
The weighted mean across bins is checked against the overall mean; when the
original summary is adjacent to the predictions, it is also reconciled numerically.
Interpret trends within the same evaluation-length group. This notebook does
not retrain, tune, or select checkpoints on the test set.
''')
nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.11'},
    'kaggle':{'accelerator':'gpu','isInternetEnabled':False,'language':'python','sourceType':'notebook'},
})
nbf.validate(nb)
for i,c in enumerate(nb.cells):
    if c.cell_type == 'code': compile(c.source, f'cell_{i}', 'exec')
nbf.write(nb, TARGET)
print(TARGET)
print(len(cells), 'cells; all code compiles')
