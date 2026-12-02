import nbformat, time, torch
from pathlib import Path
n=nbformat.read('notebooks/colab_draw_fig05_results.ipynb',as_version=4)
s=n.cells[4].source.replace("torch.cuda.get_device_name(0)", "'CPU'").replace('from IPython.display import display, Image', 'display = lambda *args, **kwargs: None; Image = object').replace("if DEVICE.type != 'cuda': raise RuntimeError('Enable GPU before running seven DDIM inferences.')", "torch.set_num_threads(4)")
ns={}
exec(s,ns)
exec(n.cells[6].source,ns)
x=torch.randn((1,1,3600),device=ns['DEVICE'])
level=torch.tensor([[0.5]],device=ns['DEVICE'])
t0=time.perf_counter()
with torch.inference_mode():
    y=ns['model'].model(x,x,level)
print('One network call:',round(time.perf_counter()-t0,3),'s','shape',tuple(y.shape),flush=True)
