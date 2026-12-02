"""Insert the reported BW+EM+MA ablation without mixing 512/3600 protocols."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'paper-eng.tex'
s=path.read_text(encoding='utf-8')
backup=ROOT/'tmp/paper-eng-before-mixed-ablation.tex'
if not backup.exists(): backup.write_text(s,encoding='utf-8')
d=pd.read_csv(ROOT/'summary_u0_u4_by_noise.csv')
def noise_set(value): return frozenset(value.upper().replace(' ','').split('+'))
t=d[d.noise_group.map(noise_set)==frozenset(['BW','EM','MA'])].copy()
assert len(t)==5 and set(t.variant)=={'U0','U1','U2','U3','U4'}
assert not t.variant.duplicated().any() and t.N.eq(1902).all()
t=t.set_index('variant').loc[['U0','U1','U2','U3','U4']]
metrics=[('rmse',4,False),('prd_e_pct',2,False),('cosine',4,True),('delta_snr_db',2,True)]
for name,decimals,high in metrics:
    assert np.isfinite(t[[name+'_mean',name+'_std']].to_numpy()).all()
    assert t[name+'_std'].ge(0).all()
architecture={'U0':('No','Additive','No'),'U1':('Yes','Additive','No'),
              'U2':('No','FiLM','No'),'U3':('Yes','FiLM','No'),'U4':('Yes','FiLM','Yes')}
lines=[r'\begin{table*}[!tp]',
       r' \caption{Supplementary architectural ablation on BW+EM+MA noise: 1902 test segments per variant, 512-point inputs (mean $\pm$ standard deviation)}',
       r' \label{tab:ablation_mixed512}',r' \centering\footnotesize',
       r' \setlength{\tabcolsep}{4pt}',r' \begin{tabular}{@{}lccc rrrr@{}}',
       r' \toprule',
       r' Variant & HNF & Conditioning & Attention & RMSE $\downarrow$ & PRD$_E$ (\%) $\downarrow$ & CosSim $\uparrow$ & $\Delta$SNR (dB) $\uparrow$\\',
       r' \midrule']
for variant,row in t.iterrows():
    values=[]
    for name,decimals,high in metrics:
        mean=float(row[name+'_mean']); sd=float(row[name+'_std'])
        best=t[name+'_mean'].max() if high else t[name+'_mean'].min()
        a=f'{mean:.{decimals}f}'
        if np.isclose(mean,best,rtol=0,atol=1e-12): a=r'\mathbf{'+a+'}'
        values.append('$'+a+r'\pm'+f'{sd:.{decimals}f}'+'$')
    lines.append(' '+variant+' & '+' & '.join(architecture[variant])+' & '+' & '.join(values)+r'\\')
lines += [r' \bottomrule',r' \end{tabular}',
          r' \par\smallskip{\raggedright\footnotesize U0 uses plain Conv1D blocks and additive diffusion-level embedding; U4 uses the full HNF--FiLM--attention architecture. All variants are trained on the seven noise combinations; only the three-source BW+EM+MA test subgroup is shown. Metrics exclude padding. PRD$_E$ uses uncentered reference energy, unlike the mean-centered PRD of the 3600-point benchmark. Bold indicates the best mean.\par}',r'\end{table*}']
rmse_gain=100*(t.loc['U0','rmse_mean']-t.loc['U4','rmse_mean'])/t.loc['U0','rmse_mean']
section=r'''
\subsection{Supplementary Architectural Ablation}
\label{sec:ablation}
To examine the network components, a separate short-segment experiment compares U0--U4 using 512-point inputs. This supplementary experiment is not part of the 3600-point benchmark. The variants share the conditional diffusion framework, multi-domain objective, 100-epoch training budget, data preparation, and validation-based model selection. U0 uses ordinary Conv1D blocks with additive diffusion-level embedding and no attention. U1 replaces these blocks with HNF; U2 instead replaces additive conditioning with FiLM; U3 combines HNF and FiLM; U4 adds bottleneck self-attention to U3. These comparisons assess HNF as a complete block rather than separating its multi-scale, normalization, and residual mechanisms.

Table~\ref{tab:ablation_mixed512} reports only the BW+EM+MA subgroup, containing 1902 test segments for each variant. All five models are trained on the same seven noise combinations. Evaluation uses EMA weights, 50-step DDIM with $\eta=0$, one sampling run, and a common evaluation seed. Metrics are calculated over each segment's valid, unpadded region. RMSE measures amplitude error, cosine similarity measures waveform alignment, and $\Delta$SNR measures the improvement over the noisy input. The relative error reported here is
\begin{equation}
 \mathrm{PRD}_E=100\sqrt{\frac{\sum_{\ell\in\mathcal V}(x_\ell-\hat x_\ell)^2}
                                  {\sum_{\ell\in\mathcal V}x_\ell^2}},
 \label{eq:prd_ablation}
\end{equation}
where $\mathcal V$ is the valid signal region. Its uncentered denominator differs from~\eqref{eq:prd}; the ablation values are therefore interpreted only within this supplementary experiment.
'''
section+='\n\n'+'\n'.join(lines)+'\n\n'
section+=rf'''
Replacing the plain blocks with HNF reduces mean RMSE from 0.1375 (U0) to 0.1067 (U1) and PRD$_E$ from 67.99\% to 53.12\%. FiLM alone yields only a small error reduction from U0 to U2, with a lower mean cosine similarity. Combining HNF and FiLM in U3 gives the most favorable means across all four reported metrics: RMSE 0.1061, PRD$_E$ 52.61\%, cosine similarity 0.8362, and $\Delta$SNR 13.07~dB. Relative to U1, the additional improvement is modest.

The full U4 model improves mean RMSE by {rmse_gain:.2f}\% relative to U0, but does not outperform U3: its RMSE is 0.1084 and PRD$_E$ is 54.07\%, with cosine similarity 0.8259 and $\Delta$SNR 12.73~dB. Thus, the reported means support the utility of the HNF block in this setting but do not demonstrate a benefit from adding attention to HNF--FiLM. Differences are descriptive; the subgroup summary alone does not establish statistical significance or reproducibility across training seeds. These findings do not establish the same component effects for 3600-point inputs.
'''
marker=r'\FloatBarrier'+'\n'+r'\subsection{Qualitative Waveform Illustrations}'
assert s.count(marker)==1 and r'\label{tab:ablation_mixed512}' not in s
s=s.replace(marker,section.strip()+'\n\n'+marker)
s=s.replace('The individual contributions of each block or loss function have not yet been quantified through ablation experiments.',
            r'Architectural variants are examined in the supplementary short-segment ablation in Section~\ref{sec:ablation}; the contribution of the spectral loss is not isolated in that experiment.')
s=s.replace('This configuration is kept fixed in the experiments presented in this paper; the paper focuses on reporting the performance of this configuration and does not draw quantitative conclusions about the individual contributions of each block.',
            r'This configuration is fixed throughout the 3600-point benchmark. A separate 512-point experiment in Section~\ref{sec:ablation} examines architectural variants without attributing those short-segment effects to the 3600-point results.')
s=s.replace('The reported quantitative results use the fixed 3600-point mixed-noise benchmark and its four noise-intensity strata.',
            'The main quantitative comparisons use the fixed 3600-point mixed-noise benchmark and its four noise-intensity strata.')
s=s.replace('The overall and intensity-specific tables describe the same test population; no short-segment sampler results are pooled into these comparisons.',
            'The overall and intensity-specific tables describe the same test population. The supplementary 512-point ablation uses a different population and PRD definition and is not pooled with the main comparisons.')
s=s.replace('In this study, HNF, FiLM, attention, and multi-domain loss are evaluated as an integrated configuration. Ablation experiments and impact assessments on the ECG analysis task are appropriate next steps to further clarify the role of each component and its practical significance.',
            'The main benchmark evaluates the complete architecture and multi-domain loss jointly. The supplementary ablation provides component comparisons only for short segments; equivalent controlled experiments on 3600-point inputs, explicit loss ablation, and downstream ECG analysis remain necessary to establish component effects at the main evaluation length and their practical significance.')
path.write_text(s,encoding='utf-8')
print(t[['N']+[name+'_mean' for name,_,_ in metrics]].to_string())
print('Inserted five BW+EM+MA rows; explicitly separated 512-point ablation from main benchmark.')
