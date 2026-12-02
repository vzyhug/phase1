from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
import numpy as np


root = Path('output/fig05_mix7_3600/figures')
data = np.load(root / 'MIX7_waveforms.npz')
scope = {
    'np': np,
    'plt': plt,
    'LENGTH': data['clean'].shape[1],
    'FS': int(data['sampling_rate']),
    'CLEAN': data['clean'],
    'NOISY': data['noisy'],
    'PRED': data['prediction'],
    'NOISE_GROUPS': data['groups'],
}
notebook = nbformat.read('notebooks/colab_draw_fig05_results.ipynb', as_version=4)
source = notebook.cells[12].source.split('    buf = BytesIO()')[0]
source = source.replace('from IPython.display import display as ipy_display\n', '')
exec(compile(source, '<fig05-cell-12-preview>', 'exec'), scope)
for name, fig in scope['figures'].items():
    fig.savefig(root / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(root / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(Path('output/imgs') / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print(name, (root / f'{name}.png').stat().st_size)
