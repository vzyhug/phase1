from pathlib import Path
p=Path('paper-eng.tex');s=p.read_text(encoding='utf-8')
Path('tmp/paper-eng-before-loss-caption-latest.tex').write_text(s,encoding='utf-8')
a=s.index('To illustrate the quantities in~');b=s.index(r'\begin{figure*}',a)
text=r'''Fig.~\ref{fig:loss} illustrates how the two domains contribute to the objective using a 3600-sample reference ECG and a fixed simulated noise-prediction error. Panel (a) shows $\Delta\epsilon=\hat\epsilon-\epsilon$; its mean absolute value gives the time-domain term $\ell_\epsilon$. Panel (b) shows the absolute ECG reconstruction error across diffusion levels. The increased error at small $s$ follows the amplification factor $\sqrt{1-s^2}/s$. This panel explains error propagation and does not introduce an additional loss term.

Panel (c) shows the time--frequency error at $s=0.35$, computed directly from the reference and reconstructed STFT magnitudes. The colorbar quantity $E_f$ is the pointwise squared magnitude difference normalized by the reference spectral energy in~\eqref{eq:relative}; its mean over all time--frequency elements is $r_f$. A power normalization with exponent $0.5$ is used for the color mapping, while colorbar ticks retain the original values. The dashed horizontal line in panel (b) marks the selected level. Panel (d) combines the two domains: the dotted red curve is $\ell_\epsilon$, the solid blue curve is the weighted spectral contribution $0.1w(s)r_f$, and the dark curve is their sum, $\ell=\ell_\epsilon+0.1w(s)r_f$. The dashed orange curve, $0.1r_f$, shows the spectral contribution before weighting and is not added separately to the total. The vertical dotted line marks $s=1/\sqrt{2}$, above which $w(s)=1$. These curves use a logarithmic axis and represent single-example contributions to~\eqref{eq:total}. The noise L1 term remains constant because the simulated prediction error is fixed across $s$; the illustration does not represent checkpoint predictions or loss evolution over training epochs.

'''
s=s[:a]+text+s[b:]
a=s.index(r' \caption{Illustration of a multi-domain objective function.');b=s.index('\n',a)
caption=r' \caption{Controlled illustration of the multi-domain loss: (a) time-domain noise-prediction error; (b) propagation into ECG reconstruction; (c) normalized time--frequency error at $s=0.35$; and (d) the time-domain and weighted spectral contributions combined into the total loss. The prediction error is simulated and held fixed across diffusion levels.}'
s=s[:a]+caption+s[b:]
# Convert paragraph separators from the raw prose block into actual newlines.
s=s.replace(r'\n\n','\n\n')
p.write_text(s,encoding='utf-8')
