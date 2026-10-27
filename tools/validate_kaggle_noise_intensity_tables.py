"""Validate notebook syntax and actual metrics; optionally execute all cells."""
from pathlib import Path
import argparse
import ast
import contextlib
import io
import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT/'notebooks/kaggle_table4_metrics_by_noise_intensity.ipynb'

def validate():
    nb = nbformat.read(PATH, as_version=4)
    nbformat.validate(nb)
    ns = {'np':np, 'pd':pd}
    definitions = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != 'code': continue
        tree = ast.parse(cell.source, f'cell_{i}')
        compile(tree, f'cell_{i}', 'exec')
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {'intensity_bins','segment_metrics','prediction_array','validate_archive'}:
                definitions.append(node)
    exec(compile(ast.Module(body=definitions, type_ignores=[]),'metric_functions','exec'),ns)
    ns['BIN_EDGES'] = np.array([.2,.6,1.,1.5,2.])
    np.testing.assert_array_equal(ns['intensity_bins']([.2,.599,.6,.999,1.,1.499,1.5,2.]), [0,0,1,1,2,2,3,3])
    for invalid in ([.19],[2.01],[np.nan]):
        try: ns['intensity_bins'](invalid)
        except ValueError: pass
        else: raise AssertionError('Out-of-range q was not rejected')
    x = np.array([[1.,2.,3.]])
    y = x+2
    p = x+1
    m = ns['segment_metrics'](x,y,p).iloc[0]
    assert m.SSD == 3 and m.MAD == 1 and m.RMSE == 1
    np.testing.assert_allclose(m.PRD,100*np.sqrt(3/2))
    np.testing.assert_allclose(m.CosSim,20/np.sqrt(14*29))
    np.testing.assert_allclose(m.DeltaSNR,10*np.log10(4))
    try: ns['segment_metrics'](np.zeros_like(x),y,p)
    except ValueError: pass
    else: raise AssertionError('Undefined zero-energy metric accepted')
    print('PASS: notebook schema, all code cells, exact bin boundaries, metric formulas, zero-energy rejection')
    return nb

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--kernel', default='python3')
    args = parser.parse_args()
    nb = validate()
    if args.execute:
        from nbclient import NotebookClient
        client = NotebookClient(nb, timeout=1800, kernel_name=args.kernel,
                                resources={'metadata':{'path':str(ROOT)}})
        client.execute()
        nbformat.write(nb,PATH)
        errors = [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
        assert not errors
        tables = [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if 'text/html' in o.get('data',{})]
        assert len(tables) >= 8, len(tables)
        print('PASS: executed top-to-bottom; retained all seven metric tables and audit outputs')
