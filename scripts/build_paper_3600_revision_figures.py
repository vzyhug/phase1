"""Vector diagrams and actual 3600-sample test illustrations for the revision."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                     'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
INK='#243746'; BLUE='#245A81'; GOLD='#956818'; FILL='#EAF1F7'; YELLOW='#FBF1DC'

def canvas(w,h,xmax,ymax):
    f,a=plt.subplots(figsize=(w,h));a.set_xlim(0,xmax);a.set_ylim(0,ymax);a.axis('off')
    f.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)
    return f,a

def box(a,x,y,w,h,text,fill=FILL,size=8):
    a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.03,rounding_size=0.06',
                              facecolor=fill,edgecolor=INK,lw=.8))
    a.text(x,y,text,ha='center',va='center',fontsize=size,color=INK)

def arrow(a,points,color=BLUE,dashed=False):
    for p,q in zip(points[:-2],points[1:-1]):
        a.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=.8,ls='--' if dashed else '-')
    a.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=8,
                               color=color,lw=.8,linestyle='--' if dashed else '-'))

def save(f,name):
    for ext in ('pdf','png','svg'):
        f.savefig(OUT/(name+'.'+ext),dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.04)
    plt.close(f)

def pipeline(name,items,heading):
    f,a=canvas(3.45,3.4,6,9)
    a.text(3,8.65,heading,ha='center',va='center',fontsize=9,fontweight='bold',color=INK)
    yy=np.linspace(7.4,1.0,len(items))
    for i,(y,text) in enumerate(zip(yy,items)):
        box(a,3,y,5.45,1.06,text,size=8.3,fill=YELLOW if i==len(items)-1 else FILL)
        if i:arrow(a,[(3,yy[i-1]-.53),(3,y+.53)])
    save(f,name)

pipeline('system_data_3600',[
    'QTDB reference ECG + NSTDB artifacts\nResample to 360 Hz',
    'Segment into 10-s windows\n1 channel x 3600 samples',
    'Mix BW, EM and MA\nScale using noise intensity q',
    'Shared noisy-derived normalization\nPaired clean and observed ECG',
    'Train: 22,804 | Validation: 9,774\nTest: 5,012 pairs'], 'Data preparation')
pipeline('system_training_3600',[
    'Normalized clean and observed ECG\nx0, y: 1 x 3600',
    'Sample diffusion level s and Gaussian noise\nConstruct diffusion state xs',
    'HNF-FiLM U-Net\nPredict Gaussian noise: 1 x 3600',
    'Noise L1 + weighted relative STFT loss\nBackpropagation, Adam and EMA',
    'Validate after each epoch\nRetain the best network and its EMA'], 'Conditional diffusion training')
pipeline('system_inference_3600',[
    'Observed ECG: 1 x 3600\nNormalize using its own max amplitude',
    'Initialize a Gaussian diffusion state\nxT: 1 x 3600',
    'Predict noise using state, ECG and level\nHNF-FiLM U-Net',
    'DDIM update; repeat for 50 evaluations\nSame observed ECG at every call',
    'Restore original amplitude scale\nDenoised ECG: 1 x 3600'], 'ECG restoration with DDIM')

f,a=canvas(7.16,5.25,14,12)
box(a,2.8,10.55,4.1,1.0,r'$[x_s,y]$: 2 x 3600'+'\nChannel concatenation',size=8.5)
box(a,11.1,10.55,4.2,1.0,r'$\hat\epsilon$: 1 x 3600'+'\nConv1D (kernel 1)',size=8.5)
box(a,7,11.65,4.2,.57,r'$s \rightarrow e(s)\in\mathbb{R}^{128}$',fill=YELLOW,size=8.5)
arrow(a,[(4.85,11.65),(.35,11.65),(.35,1.0),(4.4,1.0)],color=GOLD,dashed=True)
ys=[8.65,6.15,3.65]
shapes=[(80,3600),(160,1800),(320,900)]
for i,(y,(c,l)) in enumerate(zip(ys,shapes)):
    enc=f'Encoder {i+1}\nHNF + FiLM\n{c} x {l}'
    if i:enc=f'Encoder {i+1}\nDown x2; HNF + FiLM\n{c} x {l}'
    box(a,2.8,y,4.1,1.35,enc,size=8.4)
    dec=f'Decoder {i+1}\nUp: {c} x {l}; concat: {2*c} x {l}\nHNF output: {c} x {l}'
    box(a,11.1,y,4.7,1.35,dec,fill='#F0F3F5',size=8.0)
    arrow(a,[(4.85,y),(8.75,y)],dashed=True)
    a.text(6.75,y+.13,'skip after FiLM',ha='center',fontsize=7.3,color=BLUE)
    arrow(a,[(.35,y),(0.75,y)],color=GOLD,dashed=True)
    if i==0:
        arrow(a,[(2.8,10.05),(2.8,y+.675)])
        arrow(a,[(11.1,y+.675),(11.1,10.05)])
    else:
        arrow(a,[(2.8,ys[i-1]-.675),(2.8,y+.675)])
        arrow(a,[(11.1,y+.675),(11.1,ys[i-1]-.675)])
box(a,7,1.1,5.2,1.55,'Encoder 4 / bottleneck: 640 x 450\nDown x2 -> HNF -> FiLM\n4-head self-attention (160 channels/head)',fill='#F0EBF5',size=8.3)
arrow(a,[(2.8,2.975),(2.8,1.1),(4.4,1.1)])
arrow(a,[(9.6,1.1),(11.1,1.1),(11.1,2.975)])
save(f,'architecture_3600')

f,a=canvas(7.16,3.3,15,10)
for x,title in [(2.5,'(a) Multiscale HNF'),(7.5,'(b) FiLM'),(12.5,'(c) Bottleneck attention')]:
    a.text(x,9.65,title,ha='center',fontsize=8.5,fontweight='bold',color=INK)
items=[(2.5,8.35,'Input: B x Cin x L'),(2.5,6.85,'Parallel Conv1D: k = 3, 5, 9, 15\nEach: Cout / 4 channels'),
       (2.5,5.15,'Concatenate -> Conv1D (k = 1)'),(2.5,3.55,'Split channels equally\nInstanceNorm on first half'),
       (2.5,1.65,'Concatenate -> ReLU\nAdd identity / Conv1D residual'),
       (7.5,8.35,'Diffusion level s'),(7.5,6.85,'Sinusoidal embedding\n128 dimensions'),
       (7.5,5.15,'Linear -> SiLU\nSplit into scale and shift'),(7.5,3.55,'Broadcast along L\nOne pair per feature channel'),
       (7.5,1.65,r'$h\,(1+\gamma(s))+\xi(s)$'),
       (12.5,8.35,'Input: B x 640 x 450'),(12.5,6.85,'Conv1D (k = 1) -> Q, K, V\n4 heads; 160 channels/head'),
       (12.5,5.15,'Each Q, K, V: B x 4 x 450 x 160'),
       (12.5,3.55,r'$A=\mathrm{softmax}(QK^T/\sqrt{160})$'+'\nAttention matrix: 450 x 450'),
       (12.5,1.65,'A V -> concatenate heads\nOutput projection: B x 640 x 450')]
for x,y,text in items:box(a,x,y,4.55,1.02,text,fill=YELLOW if x==7.5 else FILL,size=7.6)
for x in (2.5,7.5,12.5):
    yy=[8.35,6.85,5.15,3.55,1.65]
    for y,z in zip(yy,yy[1:]):arrow(a,[(x,y-.51),(x,z+.51)])
save(f,'blocks_3600')

f,a=canvas(7.16,2.4,14,6)
box(a,1.8,4.65,3.25,1.15,r'Target $\epsilon$ and predicted $\hat\epsilon$'+'\n1 x 3600 each',size=8)
box(a,6.1,4.65,4.5,1.15,'Mean absolute noise error\n'+r'$\mathcal{L}_{\epsilon}$',size=8.5)
box(a,1.8,1.65,3.25,1.15,r'Reconstruct $\hat x_0$ from $x_s,\hat\epsilon,s$'+'\n1 x 3600',size=7.6)
box(a,6.1,1.65,4.5,1.15,'Relative STFT magnitude error\nFFT 128; hop 64; weight w(s)',fill=YELLOW,size=8)
box(a,11.2,3.2,4.6,1.8,r'$\mathcal{L}=\mathcal{L}_{\epsilon}+0.1\mathcal{L}_f$'+'\nBackpropagate through both branches',size=8.3)
arrow(a,[(3.425,4.65),(3.85,4.65)]);arrow(a,[(3.425,1.65),(3.85,1.65)])
arrow(a,[(8.35,4.65),(8.65,4.65),(8.65,3.6),(8.9,3.6)])
arrow(a,[(8.35,1.65),(8.65,1.65),(8.65,2.8),(8.9,2.8)])
save(f,'loss_3600')

# Actual test segment closest to the median U4 PRD: fixed, reproducible selection.
details=pd.read_csv(ROOT/'output/u3_u4_3600/per_segment_metrics.csv.gz',dtype={'sample_id':str})
u4=details[details.model=='U4']
row=u4.loc[(u4.PRD-u4.PRD.median()).abs().idxmin()]
sid=str(row.sample_id)
with np.load(ROOT/'common_qtdb_mixed_bwem_ma_3600_ntype1.npz',allow_pickle=False) as z:
    ii=int(np.flatnonzero(z['sample_id_test'].astype(str)==sid)[0])
    clean,noisy=z['clean_test'][ii,0],z['noisy_test'][ii,0]
with np.load(ROOT/'results (4)/tfcdiff_mixed_evaluation/proposed_predictions.npz',allow_pickle=False) as z:
    jj=int(np.flatnonzero(z['sample_id'].astype(str)==sid)[0])
    pred=z['prediction'].reshape(5012,3600)[jj]
t=np.arange(3600)/360
peak=int(np.argmax(abs(clean)))
lo=max(0,peak-144);hi=min(3600,lo+288);lo=max(0,hi-288)
for mode,name in [('full','waveforms_3600'),('zoom','waveforms_zoom_3600'),('error','waveforms_error_3600')]:
    f,a=plt.subplots(figsize=(3.45,2.65),layout='constrained')
    if mode=='error':
        a.plot(t,pred-clean,color=BLUE,lw=.7)
        a.axhline(0,color='#555555',lw=.6,ls='--')
        a.set_ylabel('Prediction - reference',fontsize=9)
    else:
        sl=slice(lo,hi) if mode=='zoom' else slice(None)
        if mode=='full':a.plot(t,noisy,color='#BA9D4B',alpha=.65,lw=.65,label='Noisy')
        a.plot(t[sl],clean[sl],color='#222222',lw=.9,label='Reference')
        a.plot(t[sl],pred[sl],color=BLUE,lw=.8,ls='--',label='U4')
        a.set_ylabel('Amplitude',fontsize=9)
        if mode=='full':
            a.axvspan(t[lo],t[hi-1],color='#888888',alpha=.16)
            a.legend(loc='upper right',fontsize=7,ncol=3,handlelength=1.3,columnspacing=.7)
    a.set_xlabel('Time (s)',fontsize=9);a.grid(alpha=.15);a.tick_params(labelsize=8)
    a.set_xlim((t[lo],t[hi-1]) if mode=='zoom' else (0,10))
    save(f,name)
receipt={k:row[k].item() if hasattr(row[k],'item') else row[k] for k in ('sample_id','record_id','q','SSD','MAD','PRD','CosSim','SNR_out','DeltaSNR')}
receipt.update({'samples':3600,'sampling_rate':360,'selection':'closest to median U4 PRD across 5012 test pairs',
                'zoom_start_s':lo/360,'zoom_end_s':hi/360})
(OUT/'waveforms_3600_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt,indent=2))
print('Created 9 vector figures, with matching PNG/SVG previews.')
