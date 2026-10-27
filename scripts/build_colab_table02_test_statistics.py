"""Self-contained Colab notebook for completing only the missing Table II count."""

import ast
import hashlib
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def main():
    train = nbf.read(ROOT/'notebooks/kaggle_ablation_u4_all_noise_512_100ep.ipynb', as_version=4)
    setup = train.cells[4].source
    tree = ast.parse(setup)
    record_node = next(node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == 'TEST_RECORDS'
                               for target in node.targets))
    record_names = ast.literal_eval(record_node.value)
    assert len(record_names) == 14
    retry = next(ast.get_source_segment(setup, node) for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'wfdb_read_with_retry')
    preprocessing = train.cells[10].source
    preprocessing_hash = hashlib.sha256(preprocessing.encode('utf-8')).hexdigest()
    helpers = (ROOT/'scripts/table02_test_statistics.py').read_text(encoding='utf-8')
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md('''# Bảng II — thống kê đầy đủ 14 record QTDB test

**Không cần GPU, checkpoint, `src`, CSV train hoặc dữ liệu NSTDB. Không train, không DDIM.**
Chỉ đọc 14 record test QTDB và tạo các đoạn 512 điểm bằng **đúng mã tiền xử lý U4**.
Mở trên Colab CPU, bật Internet và **Run all**. Không giới hạn record hay lấy vài đoạn pilot.

Notebook train không xử lý test nên không tạo `test_record_audit.csv`; đây là bước bổ sung
để hoàn thiện Bảng II, không phải sửa lỗi huấn luyện. Số đoạn không thể lấy 30% train
hoặc lấy từ benchmark 3600 điểm vì khác tập/giao thức.
'''),
        md('## 1. Thư viện'),
        code('''import importlib.util
import subprocess
import sys
requirements = {'wfdb': 'wfdb>=4.1,<5', 'scipy': 'scipy>=1.10',
                'pandas': 'pandas>=2.0', 'numpy': 'numpy>=1.21'}
missing = [package for module, package in requirements.items()
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
'''),
        md('''## 2. Giao thức cố định

Đọc kênh 0 và annotation `.pu1`; bắt đầu trước P 40 ms, resample có reflection về
360 Hz, loại đoạn không hợp lệ hoặc dài hơn 496 điểm, hiệu chỉnh hai đầu và pad512
tại offset16. Không kéo giãn nhịp thành 512 điểm. Số record giữ riêng là 14;
số record thực sự có đoạn hợp lệ cũng được ghi riêng nếu có record không đóng góp đoạn.
'''),
        code('''import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
import scipy
import wfdb
from IPython.display import display

TARGET_FS, LENGTH, MAX_UNPADDED, INSERT_OFFSET = 360, 512, 496, 16
PHYSIONET_QT = 'qtdb/1.0.0'
OUTPUT_DIR = Path('/content/table02_test') if Path('/content').exists() else Path('output/table02_test')
''' + f'TEST_RECORDS = {record_names!r}\nPREPROCESSING_SHA256 = {preprocessing_hash!r}\n' + retry),
        md('## 3. Tiền xử lý nguyên bản U4 — đã nhúng, không cần tải mã nguồn'),
        code(preprocessing),
        md('''## 4. Thống kê toàn bộ test

Cache metadata/audit sau mỗi record để có thể chạy tiếp nếu mất mạng. Không bỏ qua record
khi lỗi; chỉ xuất tổng cuối khi xử lý đủ 14 record. Chạy lại cell sẽ tận dụng cache.
Không cần lưu toàn bộ waveform; file nguồn QTDB chỉ được dùng để dựng và kiểm tra đoạn.
'''),
        code(helpers+'''

TEST_META, TEST_AUDIT, TEST_SUMMARY = collect_test_statistics(
    TEST_RECORDS, clean_segments_for_record, OUTPUT_DIR, PREPROCESSING_SHA256)
TEST_SUMMARY['wfdb_version'] = wfdb.__version__
TEST_SUMMARY['scipy_version'] = scipy.__version__
'''),
        md('## 5. Kết quả và kiểm tra — hiển thị ngay trong phiên'),
        code('''display(TEST_AUDIT[['record_id', 'candidate_intervals', 'accepted_segments']])
display(pd.DataFrame([{
    'Record test giữ riêng': TEST_SUMMARY['reserved_test_records'],
    'Record đã xử lý': TEST_SUMMARY['processed_test_records'],
    'Record có đoạn hợp lệ': TEST_SUMMARY['test_records_with_valid_segments'],
    'Tổng đoạn ECG tham chiếu test': TEST_SUMMARY['test_valid_clean_segments'],
}]))
print('Số đoạn trên là toàn bộ test, không nhân với 7 nhóm nhiễu, số shot hay số epoch.')
'''),
        md('''## 6. Lưu output và tải xuống khi cần

Xuất CSV audit, metadata, JSON tổng hợp và dòng LaTeX của Bảng II. Không sửa paper tự động.
Không tự tải xuống. Sau khi chạy xong, gửi **`test_record_audit.csv` và
`test_metadata_full.csv`** để đối chiếu rồi điền số lượng cuối vào bài.
'''),
        code('''save_test_statistics(TEST_META, TEST_AUDIT, TEST_SUMMARY, OUTPUT_DIR)

DOWNLOAD_ZIP = False
if DOWNLOAD_ZIP:
    import zipfile
    from google.colab import files
    archive = OUTPUT_DIR/'table02_test_statistics.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for name in ('test_record_audit.csv', 'test_metadata_full.csv',
                     'table02_test_summary.json', 'table02_test_row.tex'):
            output.write(OUTPUT_DIR/name, arcname=name)
    files.download(str(archive))
'''),
    ], metadata={
        'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
        'colab': {'provenance': []},
        'table02': {'source_notebook': 'kaggle_ablation_u4_all_noise_512_100ep.ipynb',
                    'preprocessing_sha256': preprocessing_hash,
                    'execution_status': 'not_run_on_real_PhysioNet_data'},
    })
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook-cell>', 'exec')
    nbf.validate(notebook)
    destination = ROOT/'notebooks/colab_table02_test_statistics.ipynb'
    nbf.write(notebook, destination)
    print(destination)


if __name__ == '__main__':
    main()
