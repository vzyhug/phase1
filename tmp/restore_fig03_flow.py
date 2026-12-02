from pathlib import Path
p=Path('scripts/build_colab_fig03_blocks_notebook.py')
s=p.read_text(encoding='utf-8')
needle='    nbf.validate(notebook)\n'
insert=r'''    # Retain the original branch/residual diagram while updating the paper length.
    replacements = {
        '(a) Khối HNF': '(a) Multiscale HNF',
        '(b) Điều chế FiLM': '(b) FiLM modulation',
        '128 chiều': '128 dimensions',
        ' kênh': ' channels',
        'Mỗi nhánh Conv1D sinh ': 'Each Conv1D branch: ',
        'Scale và shift theo kênh,\\nbroadcast trên chiều thời gian.':
            'Channel-wise scale and shift,\\nbroadcast along time.',
        'Scale và shift theo channels,\\nbroadcast trên chiều thời gian.':
            'Channel-wise scale and shift,\\nbroadcast along time.',
        'Tạo Q, K, V': 'Q, K, V projection',
        'Chia 4 head': 'Split into 4 heads',
        'Nối kết quả 4 head': 'Concatenate 4 heads',
        'Chiếu đầu ra': 'Output projection',
        r'640\\times64': r'640\\times450',
        'Đầu ra 640 × 64\\n(kích thước minh họa với L = 512)':
            'Output: 640 × 450\\nAttention matrix: 450 × 450',
        "basename = '3' if panel is None else f'3{panel}'":
            "basename = 'blocks_3600' if panel is None else f'blocks_3600_{panel}'",
        "'source_notebook': 'kaggle_ablation_u4_all_noise_512_100ep.ipynb'":
            "'input_length': 3600, 'bottleneck_length': 450",
        " / 'fig03_blocks'": " / 'paper_figures_3600'",
    }
    for cell in notebook.cells:
        for old, new in replacements.items():
            cell.source = cell.source.replace(old, new)
        cell.source = cell.source.replace('3.png', 'blocks_3600.png').replace('3.pdf', 'blocks_3600.pdf').replace('3.svg', 'blocks_3600.svg')
    notebook.metadata['paper_figure'] = {
        'length': 3600, 'bottleneck_length': 450, 'sampling_rate': 360,
        'source': 'scripts/build_colab_fig03_blocks_notebook.py',
        'connections': 'HNF branches and residual; FiLM multiply/add; attention V bypass',
    }
'''
# Exact strings inside generated code use one literal backslash before n/times.
insert=insert.replace('\\\\n','\\n').replace('\\\\times','\\times')
assert s.count(needle)==1
s=s.replace(needle,insert+needle)
s=s.replace('# Hình 3 — Chi tiết các khối HNF, FiLM và self-attention','# Hình 3 — Luồng chi tiết HNF, FiLM và self-attention (3600 mẫu)')
p.write_text(s,encoding='utf-8')
p=Path('tools/update_figure_notebooks_3600.py');s=p.read_text(encoding='utf-8')
a=s.index("write('colab_draw_fig03_blocks.ipynb'");b=s.index("write('colab_draw_fig04_objective.ipynb'",a)
s=s[:a]+'''# Keep Fig. 3's detailed branch/residual flow instead of reducing it to a pipeline.
import runpy
runpy.run_path(str(ROOT/'scripts/build_colab_fig03_blocks_notebook.py'), run_name='__main__')
'''+s[b:];p.write_text(s,encoding='utf-8')
p=Path('scripts/validate_colab_fig03_notebook.py');s=p.read_text(encoding='utf-8').replace("for name in ('3', '3a', '3b', '3c')", "for name in ('blocks_3600', 'blocks_3600_a', 'blocks_3600_b', 'blocks_3600_c')")
p.write_text(s,encoding='utf-8')
