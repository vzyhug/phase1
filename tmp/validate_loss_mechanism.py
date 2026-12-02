from pathlib import Path
from io import BytesIO,StringIO
from contextlib import redirect_stdout
from unittest.mock import patch
import base64
import nbformat
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
p=Path('notebooks/loss_visualize.ipynb');n=nbformat.read(p,as_version=4)
qa=Path('tmp/loss_mechanism_qa');qa.mkdir(exist_ok=True)
outputs=[];images=[];scope={};original=Figure.savefig

def capture(item):
 if hasattr(item,'data') and isinstance(item.data,bytes):
  images.append(item.data)
  outputs.append(nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(item.data).decode()},metadata={}))
 elif isinstance(item,pd.DataFrame):
  outputs.append(nbformat.v4.new_output('display_data',data={'text/html':item.to_html(index=False),'text/plain':item.to_string(index=False)},metadata={}))
 else:raise TypeError(type(item))
def memory(fig,target,*a,**kw):
 assert isinstance(target,BytesIO),'Unexpected automatic export'
 return original(fig,target,*a,**kw)
count=0
with patch('IPython.display.display',capture),patch.object(Figure,'savefig',memory):
 for i,c in enumerate(n.cells):
  if c.cell_type!='code':continue
  outputs=[];buf=StringIO();count+=1
  with redirect_stdout(buf):exec(compile(c.source,f'cell{i}','exec'),scope)
  if buf.getvalue():outputs.insert(0,nbformat.v4.new_output('stream',name='stdout',text=buf.getvalue()))
  c.outputs=outputs;c.execution_count=count
assert len(images)==1 and not scope['EXPORT_FILES'] and not scope['DOWNLOAD_ZIP']
(qa/'loss_mechanism_preview.png').write_bytes(images[0])
n.metadata['validation']={'execution':'all code cells executed in order on local CPU','colab_run':False,'checks':['reconstruction error identity','STFT dimensions','finite nonnegative losses','weighted loss sum'],'default_export':False}
nbformat.validate(n);nbformat.write(n,p)
print('PASS:',count,'code cells; figure and table saved in notebook; no automatic export')
print(scope['summary'].round(5).to_string(index=False))
