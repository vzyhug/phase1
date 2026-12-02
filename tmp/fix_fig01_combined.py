import nbformat

path = 'colab_draw_fig01_system (1).ipynb'
nb = nbformat.read(path, as_version=4)
for cell in nb.cells:
    if cell.cell_type != 'code' or 'def make_system_figure' not in cell.source:
        continue
    start = cell.source.index('def make_system_figure():')
    end = cell.source.index('    return combined_fig', start) + len('    return combined_fig')
    cell.source = cell.source[:start] + '''def make_system_figure():
    # One vertical figure with three stacked panels at their original width.
    height = sum(PANEL_HEIGHTS_IN.values())
    combined_fig = plt.figure(figsize=(PANEL_WIDTH_IN, height), facecolor=WHITE)
    y_top = 1.0
    for name in 'abc':
        panel_height = PANEL_HEIGHTS_IN[name] / height
        y_bottom = y_top - panel_height
        axis = combined_fig.add_axes((
            0.008, y_bottom + 0.012 * panel_height,
            0.984, 0.976 * panel_height,
        ))
        axis.set(xlim=(0, 10), ylim=(0, PANEL_YMAX[name]))
        axis.axis('off')
        {'a': draw_panel_a, 'b': draw_panel_b, 'c': draw_panel_c}[name](axis)
        y_top = y_bottom
    return combined_fig''' + cell.source[end:]
    break
else:
    raise RuntimeError('make_system_figure() was not found')

for cell in nb.cells:
    if cell.cell_type == 'code':
        compile(cell.source, '<fig01-cell>', 'exec')
nbformat.validate(nb)
nbformat.write(nb, path)
