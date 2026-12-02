from pathlib import Path
import nbformat,re
p=Path('notebooks/loss_visualize.ipynb');n=nbformat.read(p,as_version=4)
for c in n.cells:
 if c.cell_type!='code':continue
 if 'FIGSIZE =' in c.source:
  c.source=c.source.replace('FIGSIZE = (10.8, 7.5)','FIGSIZE = (7.16, 5.2)').replace("'font.size': 9","'font.size': 8").replace("'axes.titlesize': 10.5, 'axes.labelsize': 9.5","'axes.titlesize': 9, 'axes.labelsize': 8")
 if 'def make_loss_figure' in c.source:
  s=c.source
  s=re.sub(r'    [abc]\.text\(.*?\n\s*bbox=dict\(.*?\)\)\n','',s,flags=re.S)
  s=s.replace("title=r'(a) Fixed noise-prediction error $\\Delta\\epsilon$'","title='(a) Noise error'")
  s=s.replace("ylabel='Noise-prediction error'", "ylabel=r'$\\Delta\\epsilon$'")
  s=s.replace("title=r'(b) Propagation into ECG reconstruction'", "title='(b) Reconstruction error'")
  s=s.replace("ylabel='Diffusion level $s$'", "ylabel='$s$'")
  s=s.replace("label=r'$|\\hat x_0-x_0|$ (benchmark scale)'", "label=r'$|\\hat x_0-x_0|$'")
  s=s.replace("title=f'(c) Relative STFT error map at s = {S_SELECTED:.2f}'", "title='(c) STFT error'")
  s=s.replace("label='Normalized squared magnitude error'", "label=r'$E_f$'")
  s=s.replace("label=r'Before weighting: $0.1r_f$'", "label=r'$0.1r_f$'")
  s=s.replace("label=r'Weighted spectrum: $0.1w(s)r_f$'", "label=r'$0.1w(s)r_f$'")
  s=s.replace("label=r'Noise L1: $\\ell_\\epsilon$'", "label=r'$\\ell_\\epsilon$'")
  s=s.replace("label=r'Total: $\\ell_\\epsilon+0.1w(s)r_f$'", "label=r'$\\ell$'")
  s=s.replace("title='(d) Contributions to the multi-domain loss'", "title='(d) Loss components'")
  s=s.replace("ylabel='Loss contribution (log scale)'", "ylabel='Loss (log scale)'")
  s=s.replace("fontsize=7.8, loc='best'", "fontsize=7.2, loc='lower left'")
  s=re.sub(r'    fig\.suptitle\([^\n]+\)\n','',s)
  c.source=s
nbformat.validate(n);nbformat.write(n,p)
p=Path('paper-eng.tex');s=p.read_text(encoding='utf-8')
Path('tmp/paper-eng-before-loss-illustration.tex').write_text(s,encoding='utf-8')
a=s.index('To illustrate the quantities in~');b=s.index(r'\begin{figure*}',a)
s=s[:a]+r'''Fig.~\ref{fig:loss} illustrates the objective using a 3600-sample benchmark reference ECG and a controlled, simulated prediction error. A fixed sequence $\Delta\epsilon=\hat\epsilon-\epsilon$ is used across diffusion levels $s\in[0.10,0.99]$. Panel (a) shows this sequence; panel (b) shows the resulting absolute ECG reconstruction error. The increased error at small $s$ follows the factor $\sqrt{1-s^2}/s$, rather than a change in the simulated noise-prediction error.

Panel (c) shows the normalized pointwise squared STFT magnitude error $E_f$ at $s=0.35$; its mean over time--frequency elements equals $r_f$ in~\eqref{eq:relative}. Both STFTs are computed directly from the reference and reconstructed waveforms. The color mapping uses a power normalization with exponent $0.5$ to reveal smaller values; colorbar ticks remain in the original error scale. The dashed horizontal line in panel (b) identifies this diffusion level. Panel (d) compares the spectral contribution before weighting, $0.1r_f$, with $0.1w(s)r_f$, alongside the noise L1 contribution $\ell_\epsilon$ and their weighted total $\ell$, on a logarithmic axis. The vertical dotted line marks $s=1/\sqrt{2}$, above which $w(s)=1$. Here $\ell$ denotes a single-example contribution to the expectation in~\eqref{eq:total}. The flat noise L1 curve follows from the fixed simulated error. This controlled illustration explains the weighting mechanism; it is not a model prediction, a training curve, or an ablation result.

'''+s[b:]
s=s.replace(r'\includegraphics[width=\textwidth]{loss_3600.pdf}',r'\includegraphics[width=\textwidth]{loss_mechanism_3600.pdf}')
a=s.index(r' \caption{Illustration of a multi-domain objective function.');b=s.index('\n',a)
s=s[:a]+r' \caption{Controlled illustration of the multi-domain objective: (a) fixed noise-prediction error; (b) ECG reconstruction error across diffusion levels; (c) relative STFT error at $s=0.35$; and (d) loss contributions before and after diffusion-SNR weighting.}'+s[b:]
p.write_text(s,encoding='utf-8')
