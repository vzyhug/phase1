"""Build and execute the local, source-backed Table II audit companion."""

from pathlib import Path
import subprocess

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def main():
    source = (ROOT / 'scripts/audit_table02_manifests.py').read_text(encoding='utf-8')
    source = source[:source.index("if __name__ == '__main__':")]
    source += "\nROOT = Path.cwd()\nif not (ROOT / 'output/logs').is_dir():\n    ROOT = ROOT.parent\nmain(ROOT)\n"
    result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'),
                             str(ROOT / 'scripts/audit_table02_manifests.py')],
                            cwd=ROOT, capture_output=True, encoding='utf-8', check=True)
    cell = nbf.v4.new_code_cell(source, execution_count=1, outputs=[
        nbf.v4.new_output('stream', name='stdout', text=result.stdout)])
    notebook = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell('''# Bảng II — kiểm tra manifest QTDB 512

## Kết quả

Đã xác minh 72.395 đoạn ECG tham chiếu: **50.676 train**, **21.719 validation**.
Mỗi split có đoạn từ **90 record**; không có mã đoạn trùng giữa hai split.
`sel33` được xử lý nhưng cả 522 đoạn ứng viên đều vượt giới hạn 496 điểm.
Chỉ số split khớp fingerprint trong checkpoint U4. Ba CSV không có số đoạn test.

## Nguồn và phương pháp

Đọc ba file gốc trong `output/logs`, không sửa nguồn. Kiểm tra mã mẫu, thứ tự,
record giữ riêng, giới hạn độ dài, tổng theo record và phép chia seed 1234.
Đếm đoạn sạch duy nhất, không nhân với bảy tổ hợp nhiễu hay số epoch/batch.
Đây là notebook audit local: cần chạy từ repo hoặc thư mục notebooks, với
NumPy, pandas, PyTorch và checkpoint hiện tại. Không tải PhysioNet hoặc huấn luyện.
Kiểm tra từ CSV không chứng minh waveform trùng hash clean vì chưa có NPY.

## Kiểm tra và số liệu chi tiết
'''), cell], metadata={
        'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
        'validation': {'status': 'executed_local', 'data_scope': 'supplied training manifests'},
    })
    nbf.validate(notebook)
    destination = ROOT / 'notebooks/table02_dataset_audit.ipynb'
    nbf.write(notebook, destination)
    print(result.stdout)
    print(destination)


if __name__ == '__main__':
    main()
