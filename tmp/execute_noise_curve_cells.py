import ast, os, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'tools'))
from noise_intensity_curve_cells import curve_cells
path=root/'notebooks/kaggle_table4_metrics_by_noise_intensity.ipynb'
nb=nbformat.read(path,as_version=4)
constants={}
for c in nb.cells:
    if c.cell_type!='code': continue
    for node in ast.parse(c.source).body:
        if isinstance(node,ast.Assign):
            for t in node.targets:
                if isinstance(t,ast.Name) and t.id in {'MODEL_SPECS','METRICS'}:
                    constants[t.id]=ast.literal_eval(node.value)
preamble='''from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display
TABLE_OUT=Path('output/table4_noise_intensity')
detail=pd.read_csv(TABLE_OUT/'per_segment_metrics.csv.gz')
'''
preamble+='MODEL_SPECS='+repr(constants['MODEL_SPECS'])+'\nMETRICS='+repr(constants['METRICS'])+'\n'
preamble+='MODEL_ORDER=[s[0] for s in MODEL_SPECS]\nMODEL_LABELS={s[0]:s[1] for s in MODEL_SPECS}\n'
new=curve_cells()
work=nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(preamble)]+new)
NotebookClient(work,kernel_name='noise-local',timeout=120,resources={'metadata':{'path':str(root)}}).execute()
start=next(i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Fine-grained noise-intensity curves'))
prior=max(c.get('execution_count') or 0 for c in nb.cells)
for i,c in enumerate(work.cells[1:]):
    if c.cell_type=='code':
        prior+=1
        c.execution_count=prior
    nb.cells[start+i]=c
nbformat.validate(nb)
nbformat.write(nb,path)
print('Executed three fine-grained curve figures; original table outputs preserved.')
