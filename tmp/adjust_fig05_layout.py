from pathlib import Path

import nbformat


path = Path('notebooks/colab_draw_fig05_results.ipynb')
notebook = nbformat.read(path, as_version=4)
source = notebook.cells[12].source
source = source.replace(
    "figsize=(7.05, 4.95),\n                             sharex=True, layout='constrained'",
    "figsize=(7.05, 5.85),\n                             sharex='col', layout='constrained'",
)
source = source.replace(
    "windows = {'5a': slice(beat_left, beat_right),",
    """beat_slice = slice(beat_left, beat_right)
row_ylim = []
for clean, noisy, pred in zip(CLEAN, NOISY, PRED):
    values = np.concatenate((clean[beat_slice], noisy[beat_slice], pred[beat_slice]))
    lo, hi = float(values.min()), float(values.max())
    margin = max(0.08 * (hi - lo), 0.015)
    row_ylim.append((lo - margin, hi + margin))

windows = {'5a': slice(beat_left, beat_right),""",
)
source = source.replace("color='#A47B26', alpha=.72,\n                    lw=.70", "color='#A47B26', alpha=.82,\n                    lw=.85")
source = source.replace("color='#222222', lw=.90", "color='#222222', lw=1.10")
source = source.replace("color='#245A81', lw=.90", "color='#245A81', lw=1.10")
source = source.replace("color='#245A81', lw=.70", "color='#245A81', lw=.90")
source = source.replace(
    "        ax.set_title(group, fontsize=8, loc='left', pad=1)",
    "        if key in ('5a', '5b'):\n            ax.set_ylim(*row_ylim[j])\n        ax.set_title(group, fontsize=9, fontweight='bold', loc='left', pad=2)",
)
source = source.replace(
    "ax.yaxis.set_major_locator(MaxNLocator(nbins=3))",
    "ax.yaxis.set_major_locator(MaxNLocator(nbins=3))\n        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))",
)
source = source.replace(
    "ax.tick_params(labelsize=7, length=2, pad=1)",
    "ax.tick_params(labelsize=8, length=2.5, pad=2)\n        ax.tick_params(labelbottom=j in (5, 6))",
)
source = source.replace("loc='center left', fontsize=8,", "loc='center left', fontsize=9,")
source = source.replace("fig.supxlabel('Time (s)', fontsize=9)", "fig.supxlabel('Time (s)', fontsize=10)")
source = source.replace("'Prediction - reference (normalized)', fontsize=8)", "'Prediction - reference (normalized)', fontsize=9)")
notebook.cells[12].source = source
nbformat.validate(notebook)
compile(source, '<fig05-cell-12>', 'exec')
nbformat.write(notebook, path)
