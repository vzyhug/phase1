"""Focus the English paper on the audited 3600-point mixed-noise experiment."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'paper-eng.tex'
s=path.read_text(encoding='utf-8')
backup=ROOT/'tmp/paper-eng-before-3600.tex'
if not backup.exists(): backup.write_text(s,encoding='utf-8')

def between(start,end,new):
    global s
    a=s.index(start); b=s.index(end,a)
    s=s[:a]+new.strip()+'\n\n'+s[b:]

between(r'\begin{abstract}',r'\end{abstract}',r'''
\begin{abstract}
Electrocardiogram (ECG) recordings are susceptible to baseline wander, electrode motion, and muscle artifacts. This study presents a conditional diffusion method for single-lead ECG denoising using an HNF--FiLM 1D U-Net. The network combines multi-scale half-normalized filtering, diffusion-level feature modulation, and bottleneck self-attention. Its training objective combines time-domain noise prediction with a diffusion-SNR-weighted relative spectral error. Evaluation uses 10-s segments containing 3600 samples at 360~Hz, with reference ECGs from the QT Database and mixed artifacts from the MIT-BIH Noise Stress Test Database. On $5\,012$ test pairs from 14 held-out records, the proposed method achieves MAD 0.313, PRD 27.513\%, cosine similarity 0.9528, and an SNR improvement of 13.609~dB. Comparisons include 13 methods, with three variants evaluated on 3584 samples reported separately. Results are further stratified into four noise-intensity ranges. The proposed method yields the lowest mean PRD, SSD, and MAD among the 3600-point methods in the first three ranges; at the highest intensity, TCDAE and CBAM--Transformer obtain lower errors and higher cosine similarity. These results demonstrate competitive denoising performance while identifying a limitation under stronger corruption.
''')
s=s.replace('and are validated through ablation experiments. The main findings include:',
            'and evaluated on a common 3600-point mixed-noise benchmark. The main contributions are:')
s=s.replace(r'\item Establish a protocol in which one HNF--FiLM 1D U-Net handles all seven BW/EM/MA combinations, and evaluate it through quantitative measurements, visual inspection, and sampler experiments.',
            r'\item Evaluate a single model on 3600-point ECG segments corrupted by mixed BW/EM/MA noise, with comparisons against reference methods and analysis across four noise-intensity ranges.')
s=s.replace('focusing on the structure of noise-predicting networks and component-based validation.',
            'focusing on the noise prediction architecture and its performance on a common mixed-noise benchmark.')
s=s.replace('how these mechanisms are combined and their contributions within a specific ECG denoising system.',
            'the combined use of these mechanisms within a single ECG denoising system.')
s=s.replace('Reference ECG data from the QTDB and seven non-empty combinations of BW/EM/MA from the NSTDB form the $(x_0,y)$ pairs.',
            'Reference ECGs from QTDB and mixed BW/EM/MA artifacts from NSTDB form the $(x_0,y)$ pairs.')
s=s.replace('for a 512-point input.', 'for a 3600-point input.')
s=s.replace(r'\caption{Feature dimensions for input $L=512$}',r'\caption{Feature dimensions for input $L=3600$}')
for a,b in [('2\\times512','2\\times3600'),('80\\times512','80\\times3600'),
            ('160\\times256','160\\times1800'),('320\\times128','320\\times900'),
            ('640\\times64','640\\times450'),('1\\times512','1\\times3600')]: s=s.replace(a,b)
# Artwork is intentionally retained; captions distinguish old labels from actual dimensions.
s=s.replace(r'\caption{HNF--FiLM 1D U-Net architecture for 512-point segments.',
            r'% TODO: update the retained 512-point artwork to the 3600-point tensor dimensions in Table~\ref{tab:architecture}.'+'\n'+r' \caption{HNF--FiLM 1D U-Net architecture. The schematic retains illustrative 512-point labels; the 3600-point benchmark dimensions are given in Table~\ref{tab:architecture}.')
s=s.replace('The size in (c) corresponds to the bottleneck at the 512 point.',
            'Panel (c) retains illustrative short-segment dimensions; the benchmark bottleneck contains 450 temporal positions.')
s=s.replace('Dimensions in (c) correspond to the bottleneck for a 512-point segment.',
            'Panel (c) retains illustrative short-segment dimensions; the 3600-point benchmark has 450 temporal positions at the bottleneck.')

between(r'\subsection{Data Sources and Protocol Scope}',r'\subsection{Configuration and Training Process}',r'''
\subsection{Data Sources and Benchmark Scope}
Reference ECGs are obtained from QTDB\cite{qtdb}, and BW, EM, and MA artifacts are obtained from NSTDB\cite{nstdb}. Each example is a single-channel ECG segment containing 3600 samples at 360~Hz, corresponding to 10~s. The proposed network is trained and evaluated at this length. Comparisons use the same held-out clean--noisy test pairs for all methods; variants restricted to 3584 samples are identified separately.

\subsection{ECG Preprocessing and Data Partitioning}
The two QTDB channels are processed as separate single-channel examples. Reference preparation applies a fifth-order Butterworth band-pass filter from 0.5 to 40~Hz, a nine-sample moving average, and piecewise linear baseline correction between beat-related boundaries, with interpolation at segment junctions. Signals are then resampled to 360~Hz and divided into complete 3600-point windows. Additional randomly positioned windows are included in the prepared dataset; these can overlap other windows from the same record. The resulting signals serve as references for the synthetic-noise experiment and are not assumed to be physiologically noise-free.

Fourteen records are reserved for testing: \texttt{sel123}, \texttt{sel233}, \texttt{sel302}, \texttt{sel307}, \texttt{sel820}, \texttt{sel853}, \texttt{sel16420}, \texttt{sel16795}, \texttt{sele0106}, \texttt{sele0121}, \texttt{sel32}, \texttt{sel49}, \texttt{sel14046}, and \texttt{sel15814}. The remaining 91 records supply $32\,578$ segments, partitioned into $22\,804$ training and $9\,774$ validation examples. Table~\ref{tab:data} reports the segment counts. Training and validation are split at the segment level and share source records; validation therefore does not measure generalization to entirely unseen records. The 14 test records are disjoint from both sets. Because windows within a record can overlap, segment-level measurements are not independent patient-level observations.

\begin{table}[t]
 \caption{Dataset composition for the 3600-point benchmark}
 \label{tab:data}
 \centering\small
 \begin{tabular}{@{}lrr@{}}
 \toprule
 Split & Source records & Segments\\
 \midrule
 Training & 91 & $22\,804$\\
 Validation & 91 & $9\,774$\\
 Test (held out) & 14 & $5\,012$\\
 \bottomrule
 \end{tabular}
 \par\smallskip{\raggedright\footnotesize Training and validation share 91 source records; these record counts are not additive. All segments contain 3600 samples at 360~Hz.\par}
\end{table}

\subsection{Mixed-Noise Generation and Normalization}
For each reference ECG $x_0$, a 3600-point patch is selected from each NSTDB noise source. Let $a_1$ and $a_2$ be integers sampled from $\{0,\ldots,100\}$. The mixed artifact and its amplitude scaling are
\begin{equation}
 \begin{aligned}
 n_{\mathrm{mix}}={}&\frac{a_1n_{\mathrm{BW}}+(100-a_1)
       [a_2n_{\mathrm{EM}}+(100-a_2)n_{\mathrm{MA}}]}{100},\\
 \kappa={}&q\,\frac{\operatorname{ptp}(x_0)}{\operatorname{ptp}(n_{\mathrm{mix}})},\\
 q\in{}&\{0.20,0.21,\ldots,1.99\},
 \end{aligned}
 \label{eq:mix}
\end{equation}
where $\operatorname{ptp}(u)=\max(u)-\min(u)$ and $y=x_0+\kappa n_{\mathrm{mix}}$. The coefficient $q$ controls the peak-to-peak artifact-to-reference ratio and is not an SNR value in dB. The mixture is scaled after combining its components. Boundary values of $a_1$ or $a_2$ can suppress individual noise sources in some examples; the protocol does not assign examples to seven discrete noise classes.

Training and validation use noise patches from the first temporal half of NSTDB channel index 0; test noise uses the second temporal half of channel index 1. Training and validation mixtures are generated once with fixed seeds and remain unchanged across epochs. All methods are evaluated on the same fixed test pairs. Input SNR is measured from these pairs rather than inferred from $q$.

Both signals in each training pair are normalized using the noisy observation:
\begin{equation}
 a_i=\max(\|y_i\|_{\infty},10^{-8}),\quad
 x'_{0,i}=x_{0,i}/a_i,\quad y'_i=y_i/a_i.
 \label{eq:normalization}
\end{equation}
The same noisy-derived rule is used for the proposed model at inference, so no clean reference is needed to determine the scale. The prediction is multiplied by $a_i$ before evaluation. Metrics are computed in the original amplitude scale without independently renormalizing model outputs.
''')
s=s.replace(r'\caption{Training configuration for the 512-point architecture experiment}',r'\caption{Training configuration for the 3600-point experiment}')
s=s.replace('ECG channels / tensor length & 1 / 512 points', 'ECG channels / tensor length & 1 / 3600 points')
between('Training uses StepLR',r'\begin{table}[t]',r'''
Training uses Adam with learning rate $10^{-4}$, gradient clipping norm 1.0, and an effective batch size of 96. Gradient accumulation permits micro-batches of four examples. The run considered here uses 100 training epochs. A StepLR schedule with period 150 epochs and decay factor 0.1 therefore does not reduce the learning rate during this run. The EMA decay is 0.9, and the two loss weights are $\lambda_{\epsilon}=1$ and $\lambda_f=0.1$.
''')

between('MAD here refers',r'\begin{equation}'+'\n'+r' \mathrm{CosSim}',r'''
MAD denotes the maximum absolute difference, rather than the mean absolute error. PRD is calculated using the mean-centered reference energy:
\begin{equation}
 \mathrm{PRD}=100\sqrt{\frac{\sum_\ell e_\ell^2}{\sum_\ell(x_\ell-\bar x)^2}},\qquad
 \bar x=\frac{1}{L}\sum_{\ell=1}^{L}x_\ell.
 \label{eq:prd}
\end{equation}
Cosine similarity is
''')
between('Zero-energy samples are detected', 'The output SNR and the improvement are',
        'Zero-energy or nonfinite inputs are checked before aggregation. The same metric definitions and amplitude scale are used for all methods.')
between('The models receive the same noisy test data',r'\FloatBarrier'+'\n'+r'\section{Results and Discussion}',r'''
Metrics are calculated separately for each segment and then averaged across the test set. For noise-intensity analysis, the fixed test pairs are divided into $[0.2,0.6)$, $[0.6,1.0)$, $[1.0,1.5)$, and $[1.5,2.0]$, containing 1077, 1172, 1381, and 1382 pairs, respectively. Each table entry is the arithmetic mean $\pm$ sample standard deviation across segments in that interval. These are intensity strata of the existing test set, rather than repeated corruption of the same clean segments. Standard deviation describes between-segment variation, not uncertainty across independent training runs.

Evaluation uses seed 2024 and a Tesla T4 GPU. The proposed model uses EMA weights and 50-step deterministic DDIM ($\eta=0$, 1-shot). Proposed, TFCDiff, and DeScoD use inference batches of four examples; the other methods use batches of 16 or 32. TFCDiff operates on the first 1000 orthonormal DCT coefficients, scaled by $1/3$, followed by 50-step DDPM and inverse DCT reconstruction. The other baselines receive the noisy waveform directly. Methods are scored on 3600 samples except DF--FCN-DAE, CBAM--Attention-Skip, and CBAM--ECA-Skip, which use the first 3584 samples. Timing procedures differ across model pipelines, so inference speed is not ranked here.
''')
s=s.replace(' This benchmark is reported separately from the 512-point protocol.', '')
s=s.replace('PRD$_{\mathrm{std}}$ uses the energy of the mean-centered clean signal for each segment as its denominator and differs from PRD$_E$ in~\eqref{eq:prd}.',
            'PRD uses the energy of the mean-centered clean reference for each segment, as defined in~\eqref{eq:prd}.')

table_dir=ROOT/'output/table4_noise_intensity'
specs=[('TFCDiff','TFCDiff'),('DeScoD','DeScoD'),('DF--DRNN','DF--DRNN'),
       ('DF--Vanilla-L','DF--Vanilla-L'),('DF--Vanilla-NL','DF--Vanilla-NL'),
       ('DF--Multibranch LANL','DF--Multibranch LANL'),('DF--Multibranch LANLD','DF--Multibranch LANLD'),
       ('TCDAE','TCDAE'),('CBAM--Transformer','CBAM--Transformer'),
       ('Proposed (HNF--FiLM 1D U-Net)','Proposed (HNF--FiLM)'),
       ('DF--FCN-DAE *','DF--FCN-DAE'),('CBAM--Attention-Skip *','CBAM--Attention-Skip'),
       ('CBAM--ECA-Skip *','CBAM--ECA-Skip')]
titles={'PRD':r'PRD (\%) $\downarrow$', 'SSD':r'SSD $\downarrow$',
        'MAD':r'MAD $\downarrow$', 'CosSim':r'Cosine similarity $\uparrow$'}
tables=[]
for metric in ['PRD','SSD','MAD','CosSim']:
    mean=pd.read_csv(table_dir/f'{metric}_mean.csv',index_col=0)
    sd=pd.read_csv(table_dir/f'{metric}_sd.csv',index_col=0)
    assert mean.shape==sd.shape==(13,4)
    assert list(mean.columns)==['0.2-0.6','0.6-1.0','1.0-1.5','1.5-2.0']
    decimals=4 if metric in {'MAD','CosSim'} else 3
    lines=[r'\begin{table*}[!tp]',
           r' \caption{'+titles[metric]+r' by noise intensity on the QTDB benchmark (mean $\pm$ sample standard deviation)}',
           r' \label{tab:intensity_'+metric.lower()+'}',r' \centering\footnotesize',
           r' \setlength{\tabcolsep}{4pt}',r' \renewcommand{\arraystretch}{1.08}',
           r' \begin{tabular}{@{}lrrrr@{}}',r' \toprule',
           r' Method & \shortstack{$0.2\le q<0.6$\\$N=1077$} & \shortstack{$0.6\le q<1.0$\\$N=1172$} & \shortstack{$1.0\le q<1.5$\\$N=1381$} & \shortstack{$1.5\le q\le2.0$\\$N=1382$}\\',
           r' \midrule',r' \multicolumn{5}{@{}l}{\textit{Evaluated on 3600 points}}\\']
    for i,(key,label) in enumerate(specs):
        if i==10: lines += [r' \midrule',r' \multicolumn{5}{@{}l}{\textit{Evaluated on 3584 points: separate comparison group}}\\']
        vals=[]
        group=[k for k,l in specs[:10 if i<10 else 13]] if i<10 else [k for k,l in specs[10:]]
        for col in mean.columns:
            best=mean.loc[group,col].max() if metric=='CosSim' else mean.loc[group,col].min()
            a=f'{mean.loc[key,col]:.{decimals}f}'; b=f'{sd.loc[key,col]:.{decimals}f}'
            if np.isclose(mean.loc[key,col],best,rtol=0,atol=1e-12): a=r'\mathbf{'+a+'}'
            vals.append('$'+a+r'\pm'+b+'$')
        lines.append(' '+label+' & '+' & '.join(vals)+r'\\')
    lines += [r' \bottomrule',r' \end{tabular}',
              r' \par\smallskip{\raggedright\footnotesize Bold indicates the best mean within each evaluation-length group. All methods use the same test pairs in each intensity interval; 3584-point and 3600-point rows are not ranked jointly.\par}',r'\end{table*}']
    tables.append('\n'.join(lines))
intensity_text=r'''
\subsection{Performance Across Noise Intensities}
Tables~\ref{tab:intensity_prd}--\ref{tab:intensity_cossim} report PRD, SSD, MAD, and cosine similarity across the four intensity ranges. Among methods evaluated on 3600 points, the proposed model obtains the lowest mean PRD, SSD, and MAD in the first three ranges. At $0.2\le q<0.6$, it also achieves the highest cosine similarity, 0.9842. As corruption increases, its cosine similarity falls below the transformer-based comparators, despite retaining lower error metrics through the third range.

At $1.5\le q\le2.0$, the proposed method yields PRD 39.121\%, SSD 46.403, MAD 0.5016, and cosine similarity 0.9118. CBAM--Transformer achieves 37.764\%, 39.880, 0.4760, and 0.9244, respectively, while TCDAE also outperforms the proposed method on these four measures. The proposed method has greater between-segment variability than these two comparators in this interval, particularly for SSD. This pattern motivates further analysis of difficult segments rather than a claim of uniformly superior robustness under strong noise.

Within the diffusion-based comparison, the proposed method has more favorable means than TFCDiff and DeScoD on all four measures in every interval. These are descriptive comparisons of the evaluated models. Statistical significance is not inferred from mean and standard deviation alone; the shared records and potentially overlapping windows must be considered when quantifying uncertainty.
'''
between(r'\subsection{Analysis by Noise Combination and Waveform}',r'\begin{figure}[!tp]',
        intensity_text+'\n\n'+'\n\n'.join(tables)+r'''

\FloatBarrier
\subsection{Qualitative Waveform Illustrations}
Figures~\ref{fig:waveforms-snr}--\ref{fig:waveforms-error} illustrate reference, noisy, and reconstructed ECG waveforms, a magnified peak region, and reconstruction error. These retained short-segment illustrations are separate from the 3600-point quantitative benchmark and do not contribute to its reported metrics.
% TODO: replace the three retained short-segment waveform panels with 3600-point examples.
''')
between('In this example, the output SNR ranges',r'\subsection{Limitations and Future Work}',r'''
\subsection{Evaluation Scope}
The reported quantitative results use the fixed 3600-point mixed-noise benchmark and its four noise-intensity strata. Three baseline variants process 3584 points and remain a separate comparison group. The overall and intensity-specific tables describe the same test population; no short-segment sampler results are pooled into these comparisons.
''')
between('This paper presents a single-lead ECG denoising method',r'\FloatBarrier'+'\n'+r'\begin{thebibliography}',r'''
This paper presents a conditional diffusion method for single-lead ECG denoising with an HNF--FiLM 1D U-Net and a joint time--frequency objective. On $5\,012$ held-out 3600-point test pairs, it achieves MAD 0.313, PRD 27.513\%, cosine similarity 0.9528, and an SNR improvement of 13.609~dB. Intensity-stratified comparisons show leading mean PRD, SSD, and MAD among the 3600-point methods over the first three noise ranges, while TCDAE and CBAM--Transformer perform better on these error metrics and cosine similarity in the highest range. The proposed method remains competitive against the diffusion-based references across all four ranges. Further work should assess multiple training and sampling seeds, performance on independent datasets, and the causes of larger errors under strong corruption.
''')
# Make the benchmark PRD naming consistent; legacy waveform captions remain untouched.
s=s.replace(r'PRD$_{\mathrm{standard}}$', 'PRD').replace(r'PRD$_{\mathrm{std}}$', 'PRD')
path.write_text(s,encoding='utf-8')
print('Revised English paper; inserted four tables from validated numeric means and SDs.')
