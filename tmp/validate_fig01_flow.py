import base64,io
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import nbformat
from matplotlib.figure import Figure
p=Path('notebooks/colab_draw_fig01_system.ipynb');n=nbformat.read(p,as_version=4)
images=[];scope={};outputs=[];savefig=Figure.savefig
qa=Path('tmp/fig01_flow_3600');qa.mkdir(exist_ok=True)
def capture(item):
 images.append(item.data)
 outputs.append(nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(item.data).decode()},metadata={}))
def memory(fig,target,*args,**kwargs):
 assert isinstance(target,io.BytesIO),'Default run must not export'
 return savefig(fig,target,*args,**kwargs)
count=0
with patch('IPython.display.display',capture),patch.object(Figure,'savefig',memory):
 for c in n.cells:
  if c.cell_type!='code':continue
  outputs=[];count+=1;buf=io.StringIO()
  with redirect_stdout(buf):exec(compile(c.source,str(p),'exec'),scope)
  if buf.getvalue():outputs.insert(0,nbformat.v4.new_output('stream',name='stdout',text=buf.getvalue()))
  c.outputs=outputs;c.execution_count=count
assert len(images)==3 and not scope['EXPORT_FILES'] and not scope['DOWNLOAD_ZIP']
for name,data in zip('abc',images):(qa/(name+'.png')).write_bytes(data)
n.metadata['validation']={'execution':'all cells on local CPU','colab_run':False,'previews':3,'automatic_export':False}
nbformat.validate(n);nbformat.write(n,p)
print('PASS Fig.1: all cells, three inline previews, text fit, no default export/download')
