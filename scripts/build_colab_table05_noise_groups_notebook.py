"""Build a resumable Colab evaluator for the proposed U4 model by noise group."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def main():
    base = nbf.read(NOTEBOOKS / "colab_table08_sampler_u4.ipynb", as_version=4)
    cells = [
        nbf.v4.new_markdown_cell("""# Bảng V — kết quả mô hình đề xuất theo nhóm nhiễu

Notebook chỉ đánh giá checkpoint HNF–FiLM 1D U-Net (U4), không huấn luyện lại và không chạy các biến thể U0–U3. Mô hình được chấm trên cùng tập QTDB test giữ riêng, với bảy nhóm nhiễu BW, EM, MA, BW+EM, BW+MA, EM+MA và BW+EM+MA. Thiết lập suy luận cố định: EMA, một lần lấy mẫu, DDIM 50 bước, cùng seed và batch; metric tính trên phần ECG hợp lệ, không gồm padding.

Đặt checkpoint `best_u4_mix7_protocol1_mixed512_100ep_v1.pth` vào `MyDrive/table06/checkpoints/`. Bật GPU Colab. Các chunk được lưu trên Drive; sau khi phiên ngắt, chạy lại notebook với cùng GPU/cấu hình để tiếp tục. Chỉ khi toàn bộ tập test hoàn tất, notebook mới xuất các dòng LaTeX chính thức và CSV theo nhóm.

Nguồn notebook: checkpoint và tiền xử lý U4; hàm dựng test/đánh giá dùng chung với notebook Bảng VI/VIII. Bảng báo cáo trung bình ± độ lệch chuẩn (SD) theo từng đoạn; đây là thống kê mô tả, không phải khoảng tin cậy."""),
        nbf.v4.new_markdown_cell("## 1. Cài thư viện và cấu hình"),
        base.cells[2],
        nbf.v4.new_markdown_cell("## 2. Kết nối Drive và kiểm tra checkpoint U4"),
        base.cells[4],
        nbf.v4.new_markdown_cell("## 3. Kiến trúc U4 và tiền xử lý QTDB"),
        base.cells[6],
        nbf.v4.new_markdown_cell("## 4. Hàm dựng tập test, kiểm tra dữ liệu và đánh giá"),
        base.cells[8],
        nbf.v4.new_markdown_cell("## 5. Kiểm tra checkpoint và chuẩn bị tập test chung"),
        nbf.v4.new_code_cell("""CHECKPOINTS, CHECKPOINT_RECEIPTS, REFERENCE = checkpoint_preflight(
    CHECKPOINT_DIR, NETWORK_SOURCES, EXPECTED_ARCHITECTURES, variants=('U4',))
u4 = CHECKPOINT_RECEIPTS['U4']
display(pd.DataFrame([{'model': 'HNF–FiLM 1D U-Net', 'best_epoch': u4['best_epoch'],
                      'parameters': u4['parameters'],
                      'best_validation_loss': u4['best_validation_loss_raw'],
                      'checkpoint_sha256': u4['checkpoint_sha256']}]))
clean, noisy, manifest, DATA_RECEIPT = full_test_pairs(
    REFERENCE, OUTPUT_DIR/'data', PREPROCESSING_SHA256, clean_segments_for_record,
    lambda meta, audit, records: validate_test_statistics(meta, audit, records))
print('Full-test pairs:', len(clean), '| scope:', DATA_RECEIPT['scope'])
display(manifest.groupby('noise_group', sort=False).size().rename('N').reset_index())
expected_groups = {'BW','EM','MA','BW+EM','BW+MA','EM+MA','BW+EM+MA'}
if set(manifest.noise_group.unique()) != expected_groups:
    raise ValueError('Tập test không đủ đúng bảy nhóm nhiễu.')"""),
        nbf.v4.new_markdown_cell("## 6. Chạy suy luận U4 có thể tiếp tục sau gián đoạn"),
        nbf.v4.new_code_cell("""EVAL_CONFIG = {'weights': WEIGHTS, 'metric_region': METRIC_REGION,
               'sampler': 'DDIM', 'steps': DDIM_STEPS, 'eta': DDIM_ETA,
               'shots': SHOTS, 'seed': SEED, 'batch_size': BATCH_SIZE,
               'chunk_size': CHUNK_SIZE, 'warmup_batches': WARMUP_BATCHES,
               'run_name': 'table05_u4_by_noise'}
RUN_DIR = OUTPUT_DIR/'evaluation'/'table05_u4_by_noise'
saved = sorted(RUN_DIR.glob('chunk_*.npz')) if RUN_DIR.exists() else []
print('Đã lưu', len(saved), 'chunk; dự kiến', (len(clean)+CHUNK_SIZE-1)//CHUNK_SIZE)
deadline = time.perf_counter() + MAX_RUNTIME_HOURS * 3600
model = load_variant('U4', CHECKPOINTS['U4'], CHECKPOINT_RECEIPTS['U4'],
                     NETWORK_SOURCES, WEIGHTS, DEVICE)
FRAME, COMPLETE = evaluate_chunks(
    'U4', model, clean, noisy, manifest, DATA_RECEIPT, CHECKPOINT_RECEIPTS['U4'],
    EVAL_CONFIG, OUTPUT_DIR/'evaluation', DEVICE, deadline)
del model
gc.collect()
if DEVICE.type == 'cuda': torch.cuda.empty_cache()
print('Đầy đủ:', COMPLETE, '| số đoạn:', len(FRAME), '/', len(clean))"""),
        nbf.v4.new_markdown_cell("## 7. Tổng hợp và xuất dữ liệu cho Bảng V"),
        nbf.v4.new_code_cell("""if COMPLETE and DATA_RECEIPT.get('scope') == 'FULL_TEST':
    order = ('BW','EM','MA','BW+EM','BW+MA','EM+MA','BW+EM+MA')
    rows = []
    for group in order:
        part = FRAME.loc[FRAME.noise_group == group]
        if part.empty:
            raise ValueError(f'Thiếu kết quả cho nhóm {group}.')
        rows.append({
            'noise_group': group, 'N': len(part),
            'rmse_mean': part.rmse.mean(), 'rmse_sd': part.rmse.std(ddof=1),
            'prd_e_pct_mean': part.prd_e_pct.mean(), 'prd_e_pct_sd': part.prd_e_pct.std(ddof=1),
            'delta_snr_db_mean': part.delta_snr_db.mean(), 'delta_snr_db_sd': part.delta_snr_db.std(ddof=1),
        })
    TABLE05 = pd.DataFrame(rows)
    TABLE05.to_csv(OUTPUT_DIR/'table05_u4_by_noise.csv', index=False)
    tex = []
    for row in TABLE05.to_dict('records'):
        tex.append((f"{row['noise_group']} & {int(row['N'])} & "
                    f"${row['rmse_mean']:.4f} {chr(92)}pm {row['rmse_sd']:.4f}$ & "
                    f"${row['prd_e_pct_mean']:.2f} {chr(92)}pm {row['prd_e_pct_sd']:.2f}$ & "
                    f"${row['delta_snr_db_mean']:.2f} {chr(92)}pm {row['delta_snr_db_sd']:.2f}$"
                    + chr(92)*2))
    (OUTPUT_DIR/'table05_noise_group_rows.tex').write_text('\\n'.join(tex)+'\\n', encoding='utf-8')
    FRAME.to_csv(OUTPUT_DIR/'table05_u4_per_sample.csv', index=False)
    print('Đã xuất bảng đầy đủ:', OUTPUT_DIR/'table05_noise_group_rows.tex')
    display(TABLE05)
else:
    print('Kết quả chưa đủ toàn bộ test; không xuất bảng chính thức. Chạy lại để resume.')"""),
        nbf.v4.new_markdown_cell("## 8. Các tệp đầu ra"),
        nbf.v4.new_code_cell("""print('Drive output:', OUTPUT_DIR)
print('LaTeX rows:', OUTPUT_DIR/'table05_noise_group_rows.tex')
print('Group summary CSV:', OUTPUT_DIR/'table05_u4_by_noise.csv')
print('Per-sample CSV:', OUTPUT_DIR/'table05_u4_per_sample.csv')
print('Resumable inference chunks:', RUN_DIR)"""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "colab": {"name": "colab_table05_noise_groups_u4.ipynb", "provenance": []},
    }
    path = NOTEBOOKS / "colab_table05_noise_groups_u4.ipynb"
    nbf.write(notebook, path)
    print(path)


if __name__ == "__main__":
    main()
