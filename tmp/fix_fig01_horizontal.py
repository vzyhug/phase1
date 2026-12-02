import nbformat

path = 'colab_draw_fig01_system (1).ipynb'
nb = nbformat.read(path, as_version=4)
for cell in nb.cells:
    if cell.cell_type == 'code' and 'def make_system_figure' in cell.source:
        start = cell.source.index('def make_system_figure():')
        end = cell.source.index('    return combined_fig', start) + len('    return combined_fig')
        cell.source = cell.source[:start] + '''def make_system_figure():
    # One horizontal figure with equal-height, vertically aligned panels.
    height = max(PANEL_HEIGHTS_IN.values())
    combined_fig = plt.figure(figsize=(3 * PANEL_WIDTH_IN, height), facecolor=WHITE)
    for index, name in enumerate('abc'):
        axis = combined_fig.add_axes((
            (index + 0.008) / 3, 0.012,
            0.984 / 3, 0.976,
        ))
        axis.set(xlim=(0, 10), ylim=(0, PANEL_YMAX[name]))
        axis.axis('off')
        {'a': draw_panel_a, 'b': draw_panel_b, 'c': draw_panel_c}[name](axis)
    return combined_fig''' + cell.source[end:]
        break
else:
    raise RuntimeError('make_system_figure not found')

for cell in nb.cells:
    if cell.cell_type == 'markdown':
        cell.source = cell.source.replace(
            'theo chiều dọc, giữ nguyên bề rộng 3.5 inch và cỡ chữ để các nhãn không tràn khung. Tổng chiều cao khoảng 20.65 inch; đây là một ảnh duy nhất dạng infographic dài.',
            'theo hàng ngang, mỗi panel giữ bề rộng 3.5 inch để nhãn vừa khung. Hình xuất rộng 10.5 inch; khi chèn trong paper hai cột, đặt ở đầu trang với `width=\\textwidth`.'
        )
        cell.source = cell.source.replace('infographic dọc cao khoảng 20.65 inch', 'hình ngang rộng 10.5 inch gồm ba panel')
        cell.source = cell.source.replace('xếp ba phần theo chiều dọc', 'xếp ba phần theo hàng ngang')

nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type == 'code':
        compile(cell.source, '<fig01-cell>', 'exec')
nbformat.write(nb, path)
