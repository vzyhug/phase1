"""Build the current Table VI sampler comparison notebook for the proposed U4 model."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def main():
    base = nbf.read(NOTEBOOKS / "colab_table06_ablation_u0_u4.ipynb", as_version=4)
    evaluator_source = (ROOT / "scripts/ablation512_evaluation.py").read_text(encoding="utf-8")
    helper_start = evaluator_source.index("def summarize_sampler_results(")
    helper_end = evaluator_source.find("\n\ndef ", helper_start + 1)
    if helper_end < 0:
        helper_end = len(evaluator_source)
    current_sampler_helper = evaluator_source[helper_start:helper_end]
    notebook_source = base.cells[9].source
    notebook_helper_start = notebook_source.index("def summarize_sampler_results(")
    notebook_helper_end = notebook_source.find("\n\ndef ", notebook_helper_start + 1)
    if notebook_helper_end < 0:
        notebook_helper_end = len(notebook_source)
    base.cells[9].source = (
        notebook_source[:notebook_helper_start]
        + current_sampler_helper
        + notebook_source[notebook_helper_end:]
    )
    base.cells[9].source = base.cells[9].source.replace(
        "Create Table VIII rows only after every sampler covers the same full test.",
        "Create official sampler rows only after every sampler covers the same full test.",
    )
    by_title = {}
    for cell in base.cells:
        if cell.cell_type == "markdown":
            by_title[cell.source.splitlines()[0]] = cell
    cells = [
        nbf.v4.new_markdown_cell("""# Bảng VI — khảo sát sampler 1-shot với mô hình đề xuất

So sánh DDPM 50 bước với DDIM (eta=0) 10, 25 và 50 bước. Cả bốn cấu hình dùng cùng checkpoint EMA HNF–FiLM 1D U-Net, cùng QTDB test giữ riêng, cặp nhiễu NSTDB, batch, thứ tự mẫu và Gaussian khởi tạo. Mỗi cấu hình chỉ lấy mẫu một lần (1-shot). Metric chất lượng chỉ tính trên vùng ECG không padding; latency tính thời gian suy luận trên đầu vào 512 điểm.

Trước khi chạy, đặt `best_u4_mix7_protocol1_mixed512_100ep_v1.pth` trong `MyDrive/table06/checkpoints/`. Bật Colab GPU và Internet. Notebook tái sử dụng cache dữ liệu ở thư mục đánh giá chung và lưu chunk sampler riêng.

Tiếp tục sau gián đoạn: mở lại notebook, kết nối Drive, chọn Runtime > Run all. Giữ nguyên GPU, RUN_TAG, batch và cấu hình sampler. Notebook kiểm tra/tái sử dụng chunk đã lưu và chỉ chạy phần còn thiếu. Chỉ xuất dòng LaTeX chính thức khi cả bốn sampler hoàn tất toàn bộ test. Thư mục chunk `table08_*` được giữ nguyên để có thể tiếp tục các lần chạy trước."""),
        nbf.v4.new_markdown_cell("## Setup"),
        base.cells[3],
        nbf.v4.new_markdown_cell("## Mount Drive and locate checkpoints"),
        nbf.v4.new_code_cell("from google.colab import drive\ndrive.mount('/content/drive')\nCHECKPOINT_DIR = CHECKPOINT_DIR_IN_DRIVE\nOUTPUT_DIR = OUTPUT_DIR_IN_DRIVE\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)\nU4_CHECKPOINT = CHECKPOINT_DIR/'best_u4_mix7_protocol1_mixed512_100ep_v1.pth'\nif not U4_CHECKPOINT.is_file():\n    raise FileNotFoundError(f'Missing U4 checkpoint: {U4_CHECKPOINT}')\nprint('U4 checkpoint found:', U4_CHECKPOINT)"),
        nbf.v4.new_markdown_cell("## Kiến trúc HNF–FiLM U-Net và tiền xử lý QTDB"),
        base.cells[7],
        nbf.v4.new_markdown_cell("## Hàm đánh giá, kiểm tra dữ liệu và chunk có thể tiếp tục"),
        base.cells[9],
        nbf.v4.new_markdown_cell("## Validate checkpoints and prepare the common test set"),
        nbf.v4.new_code_cell("""CHECKPOINTS, CHECKPOINT_RECEIPTS, REFERENCE = checkpoint_preflight(
    CHECKPOINT_DIR, NETWORK_SOURCES, EXPECTED_ARCHITECTURES, variants=('U4',))
u4 = CHECKPOINT_RECEIPTS['U4']
display(pd.DataFrame([{'model': 'U4', 'best_epoch': u4['best_epoch'],
                      'parameters': u4['parameters'],
                      'best_validation_loss': u4['best_validation_loss_raw'],
                      'checkpoint_sha256': u4['checkpoint_sha256']}]))
clean, noisy, manifest, DATA_RECEIPT = full_test_pairs(
    REFERENCE, OUTPUT_DIR/'data', PREPROCESSING_SHA256, clean_segments_for_record,
    lambda meta, audit, records: validate_test_statistics(meta, audit, records))
print('Full-test pairs:', len(clean), '| scope:', DATA_RECEIPT['scope'])
display(manifest.groupby('noise_group').size().rename('N').reset_index())"""),
        nbf.v4.new_markdown_cell("## Chạy bốn cấu hình sampler (mỗi cấu hình 1-shot)"),
        nbf.v4.new_code_cell("""SAMPLER_SPECS = [
    {'label': 'DDPM50', 'sampler': 'DDPM', 'steps': 50, 'shots': 1, 'nfe': 50, 'eta': 0.0},
    {'label': 'DDIM10', 'sampler': 'DDIM', 'steps': 10, 'shots': 1, 'nfe': 10, 'eta': 0.0},
    {'label': 'DDIM25', 'sampler': 'DDIM', 'steps': 25, 'shots': 1, 'nfe': 25, 'eta': 0.0},
    {'label': 'DDIM50', 'sampler': 'DDIM', 'steps': 50, 'shots': 1, 'nfe': 50, 'eta': 0.0},
]
BASE_EVAL_CONFIG = {'metric_region': 'valid', 'seed': 1234, 'batch_size': 8,
                    'chunk_size': 128, 'warmup_batches': 3}
for spec in SAMPLER_SPECS:
    folder = OUTPUT_DIR/'evaluation'/('table08_'+spec['label'])
    saved = sorted(folder.glob('chunk_*.npz')) if folder.exists() else []
    print(spec['label'], 'saved chunks:', len(saved))
deadline08 = time.perf_counter() + MAX_RUNTIME_HOURS * 3600
model = load_variant('U4', CHECKPOINTS['U4'], CHECKPOINT_RECEIPTS['U4'],
                     NETWORK_SOURCES, 'ema', DEVICE)
SAMPLER_RESULTS, SAMPLER_COMPLETE = {}, {}
for spec in SAMPLER_SPECS:
    print('===', spec['label'], '===', flush=True)
    config = {**BASE_EVAL_CONFIG, **spec,
              'run_name': 'table08_'+spec['label']}
    frame, complete = evaluate_chunks(
        'U4', model, clean, noisy, manifest, DATA_RECEIPT, CHECKPOINT_RECEIPTS['U4'],
        config, OUTPUT_DIR/'evaluation', DEVICE, deadline08)
    SAMPLER_RESULTS[spec['label']] = frame
    SAMPLER_COMPLETE[spec['label']] = complete
    print(spec['label'], 'complete:', complete, '|', len(frame), '/', len(clean))
    if time.perf_counter() >= deadline08:
        print('Time limit reached; saved chunks will be reused on the next Run all.')
        break
del model
gc.collect()
torch.cuda.empty_cache()
TABLE06, TABLE06_OFFICIAL = summarize_sampler_results(
    SAMPLER_RESULTS, SAMPLER_COMPLETE, DATA_RECEIPT, SAMPLER_SPECS, OUTPUT_DIR)
display(TABLE06)
print('Official full Table VI ready:', TABLE06_OFFICIAL)
if TABLE06_OFFICIAL:
    import shutil
    shutil.copy2(OUTPUT_DIR/'table08_rows.tex', OUTPUT_DIR/'table06_sampler_rows.tex')
    TABLE06.to_csv(OUTPUT_DIR/'table06_sampler_summary.csv', index=False)
    print('LaTeX rows:', OUTPUT_DIR/'table06_sampler_rows.tex')"""),
        nbf.v4.new_markdown_cell("## Output files"),
        nbf.v4.new_code_cell("""print('Folder:', OUTPUT_DIR)
print('LaTeX rows:', OUTPUT_DIR/'table06_sampler_rows.tex')
print('Summary CSV:', OUTPUT_DIR/'table06_sampler_summary.csv')
print('Per-sample metrics and chunks: evaluation/table08_DDPM50, table08_DDIM10, table08_DDIM25, table08_DDIM50')
print('Common test manifest:', OUTPUT_DIR/'data/pair_manifest.csv')"""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "colab": {"name": "colab_table06_sampler_u4.ipynb", "provenance": []},
    }
    path = NOTEBOOKS / "colab_table06_sampler_u4.ipynb"
    nbf.write(notebook, path)
    print(path)


if __name__ == "__main__":
    main()

