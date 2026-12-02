from pathlib import Path
p=Path('scripts/build_colab_fig03_blocks_notebook.py');s=p.read_text(encoding='utf-8')
s=s.replace('Cấu hình và phép tính được đối chiếu với **U4 mix 512**; các lớp trong `src` và notebook huấn luyện đã được kiểm tra khớp AST khi tạo notebook này.', 'Hình dùng cấu hình **U4 3600 mẫu**, bottleneck **640 × 450**, bốn head và 160 kênh/head. Các phép tính của ba khối được đối chiếu với mã nguồn trong `src/models/blocks`.')
s=s.replace('Kích thước 640 × 64 là kích thước kiến trúc cho đoạn 512, không phải kết quả đo.', 'Với đầu vào 3600 mẫu, bottleneck dài 450; mỗi ma trận attention có kích thước 450 × 450.')
s=s.replace('FiLM nằm tại bốn encoder, không nằm tại decoder hoặc trên nhánh skip.', 'FiLM nằm tại bốn encoder; các nhánh skip lấy đặc trưng sau FiLM. Decoder không có FiLM riêng.')
s=s.replace('        for old, new in replacements.items():\n            cell.source = cell.source.replace(old, new)', '        if cell.cell_type == "code":\n            for old, new in replacements.items():\n                cell.source = cell.source.replace(old, new)')
s=s.replace("        cell.source = cell.source.replace('3.png'", "        cell.source = cell.source.replace('`3a`', '`blocks_3600_a`').replace('`3b`', '`blocks_3600_b`').replace('`3c`', '`blocks_3600_c`')\n        cell.source = cell.source.replace('3.png'")
p.write_text(s,encoding='utf-8')
