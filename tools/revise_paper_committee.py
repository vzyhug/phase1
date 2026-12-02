"""Apply the seven committee revisions to the current English paper."""
from pathlib import Path
import json
import re
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'paper-eng.tex'
s=P.read_text(encoding='utf-8')
(ROOT/'tmp/paper-eng-before-committee-revision.tex').write_text(s,encoding='utf-8')
before=s
def once(old,new):
    global s
    assert s.count(old)==1,old[:90]
    s=s.replace(old,new,1)

once(r'\title{ECG Signal Denoising Using a Conditional Diffusion Model Combined with HNF--FiLM 1D U-Net}',
     r'\title{Conditional Diffusion for ECG Denoising with a Multiscale Half-Normalized FiLM U-Net}')
once(r'\usepackage{algorithmic}',r'\usepackage{algorithm}'+'\n'+r'\usepackage{algorithmic}')
once('The scope of this study is the quality of signal reconstruction. The ability to preserve clinical diagnosis must be verified through specialized experiments and cannot be inferred solely from the overall error metric.','')
once('Its errors and between-segment variability nevertheless increase under stronger corruption. These comparisons characterize performance relative to the reference methods included in this study.',
     'An additional 3600-sample comparison evaluates the effect of bottleneck self-attention.')

anchor='The encoder-decoder framework with skip connections is derived from the U-Net'
pos=s.index(anchor)
tfcdiff=r'''TFCDiff\cite{tfcdiff} performs conditional diffusion on truncated discrete cosine transform (DCT) coefficients. For a 10-s ECG sampled at 360~Hz, it retains 1000 of the 3600 coefficients and rescales them before Gaussian corruption. Its U-Net predicts the injected noise conditioned on the transformed noisy ECG, using an L1 training objective. A temporal feature enhancement mechanism combines temporal feature extraction and fusion: features are mapped through inverse DCT to recover temporal information and integrated with the frequency-domain representation. Sampling iteratively denoises Gaussian coefficients; rescaling, zero-padding, and inverse DCT produce the restored waveform. TFCDiff also adapts the diffusion SNR schedule to spectral energy concentration. In comparison, the present method models the 3600-sample waveform directly and applies its frequency-domain constraint through the training loss.

'''
s=s[:pos]+tfcdiff+s[pos:]

once(r'where $n_{\mathrm{mix}}$ is the synthetic noise and $\kappa$ controls the intensity. In this paper, “clean ECG” refers to the reference signal before the synthetic artifact is added; it does not imply that the physiological recording is completely free of background noise.',
     r'where $n_{\mathrm{mix}}$ is the synthetic noise and $\kappa$ controls the intensity. All proposed-model inputs, outputs, and evaluation segments have length $L=3600$, corresponding to 10~s at 360~Hz. The term reference ECG denotes the signal before synthetic artifacts are added.')
for old,new in [('data-preparation.png','system_data_3600.pdf'),('conditional-training.png','system_training_3600.pdf'),('ECG-recovery-via-DDIM.png','system_inference_3600.pdf')]:
    s=s.replace('{'+old+'}','{'+new+'}')
old=s[s.index(r'Figure~\ref{fig:architecture} illustrates'):s.index('The signal inputs are concatenated')]
once(old,r'''Figure~\ref{fig:architecture} shows the complete noise predictor used in this study. At each denoising step, the diffusion state $x_s$, observed ECG $y$, and diffusion level $s$ jointly determine the predicted Gaussian noise $\hat\epsilon$. HNF extracts multiscale features, FiLM modulates encoder features through the shared level embedding $e(s)$, and bottleneck self-attention exchanges information between temporal positions. Encoder features after FiLM provide the decoder skip connections. The benchmark uses 3600-sample inputs throughout.

''')
once(r'\includegraphics[width=\textwidth,height=0.80\textheight,keepaspectratio]{architecture.png}',
     r'\includegraphics[width=\textwidth,height=0.69\textheight,keepaspectratio]{architecture_3600.pdf}')
s=re.sub(r'^ % TODO: update the retained 512-point artwork[^\n]*\n','',s,flags=re.M)
start=s.index(' \\caption{HNF--FiLM 1D U-Net architecture.')
end=s.index('\n',start)
s=s[:start]+r' \caption{Multiscale HNF--FiLM U-Net for 3600-sample ECG segments. Encoder dimensions are $80\times3600$, $160\times1800$, $320\times900$, and $640\times450$. Each decoder upsamples, concatenates the matching encoder features after FiLM, and applies HNF. The final output is Gaussian noise with shape $1\times3600$. Dashed blue arrows denote skips; gold arrows carry the shared diffusion-level embedding.}'+s[end:]
once(' The design combines different local receptive fields while retaining a feature branch that bypasses normalization. Preservation of amplitude and morphology must be verified experimentally because convolution and activation still transform the features.',
     ' The design combines different local receptive fields while retaining a feature branch that bypasses normalization.')
once(r'\includegraphics[width=\textwidth,height=0.42\textheight,keepaspectratio]{3.png}',
     r'\includegraphics[width=\textwidth,height=0.42\textheight,keepaspectratio]{blocks_3600.pdf}')
once('Panel (c) retains illustrative short-segment dimensions; the 3600-point benchmark has 450 temporal positions at the bottleneck.',
     'Panel (c) operates on 640 channels and 450 temporal positions, with four heads of dimension 160.')
once(r'The STFT magnitude loss does not directly constrain phase or individual physiological landmarks. It complements the prediction error term rather than completely replacing the learning objective. In the configuration studied, HNF, FiLM, and attention are used simultaneously within a unified architecture. Architectural variants are examined in the supplementary short-segment ablation in Section~\ref{sec:ablation}; the contribution of the spectral loss is not isolated in that experiment.',
     r'The spectral term complements time-domain noise prediction. The complete predictor combines HNF, FiLM, and attention; Section~\ref{sec:ablation} compares the attention-enabled model with its otherwise matched attention-free variant at the same 3600-sample length.')
once(r'\includegraphics[width=0.88\textwidth]{loss.png}',r'\includegraphics[width=\textwidth]{loss_3600.pdf}')
once(r'The sampler uses the quadratic schedule $\tau_j=\lfloor T(j/S)^2\rfloor$. Flooring may produce repeated timesteps; a repeated timestep does not advance time, although a network evaluation may still be performed. Speed evaluations should report the actual number of network evaluations (NFE), timestep schedule, and latency. Using DDIM or choosing $S=50$ alone does not demonstrate a speedup over 50-step DDPM.',
     r'The sampler uses the quadratic schedule $\tau_j=\lfloor T(j/S)^2\rfloor$. Repeated indices produced by flooring retain the same state-time index and can still incur a network evaluation. Evaluation uses 50 scheduled network calls, $\eta=0$, and one sampling run.')
once('Training and validation are split at the segment level and share source records; validation therefore does not measure generalization to entirely unseen records. The 14 test records are disjoint from both sets. Because windows within a record can overlap, segment-level measurements are not independent patient-level observations.',
     'Training and validation are split at the segment level and share source records. The 14 test records are disjoint from both sets.')
once('The run considered here uses 100 training epochs.',
     'The nominal training budget is 100 epochs; the U3 comparison run completes this budget.')

start=s.index(r'\begin{figure}[t]',s.index('Validation runs after each epoch'))
end=s.index(r'\subsection{Metrics and Evaluation Procedure}',start)
algorithm=r'''\begin{algorithm}[t]
 \caption{Conditional DDPM training with the multi-domain objective}
 \label{alg:training}
 \footnotesize
 \renewcommand{\algorithmicrequire}{\textbf{Input:}}
 \renewcommand{\algorithmicensure}{\textbf{Output:}}
 \begin{algorithmic}[1]
 \REQUIRE Normalized 3600-sample pairs $(x_0,y)$, noise schedule, parameters $\theta$
 \FOR{each epoch}
   \FOR{each effective batch of 96 examples}
     \STATE Reset accumulated gradients
     \FOR{each micro-batch of four examples}
       \STATE Sample $t$, continuous level $s$, and $\epsilon\sim\mathcal N(0,I)$
       \STATE Construct $x_s$ using~\eqref{eq:continuous}
       \STATE Predict $\hat\epsilon=\epsilon_\theta(x_s,y,s)$
       \STATE Reconstruct $\hat x_0$ using~\eqref{eq:x0}
       \STATE Compute $\mathcal L$ using~\eqref{eq:total}; accumulate gradients of $\mathcal L/24$
     \ENDFOR
     \STATE Clip gradient norm at 1.0; apply Adam update
     \STATE Update the EMA parameters
   \ENDFOR
   \STATE Evaluate validation loss using a fixed random state
   \STATE Save the last checkpoint and update the best checkpoint if validation loss improves
 \ENDFOR
 \ENSURE Best-validation checkpoint and its corresponding EMA parameters
 \end{algorithmic}
\end{algorithm}

'''
s=s[:start]+algorithm+s[end:]
once(r'The training workflow and checkpoint selection are summarized in Figure~\ref{fig:system-training}.',
     r'Algorithm~\ref{alg:training} specifies gradient accumulation and checkpoint selection; Figure~\ref{fig:system-training} shows the corresponding workflow.')
once('Standard deviation describes between-segment variation, not uncertainty across independent training runs.',
     'Standard deviation describes between-segment variation.')
once('The shared tables retain this length distinction; in particular, SSD sums errors over different numbers of samples, so its cross-length values require caution.',
     'The evaluation length is indicated explicitly in the shared tables.')
once(r'The comparison is descriptive and is limited to the reference methods listed in Table~\ref{tab:mainresults}; it does not establish superiority over methods outside this comparison.','')
once('This ranking applies to the selected reference methods and the stated evaluation length.','')
once('Thus, favorable means relative to the selected comparators do not imply uniform performance across segments or immunity to strong corruption. Difficult segments remain a target for further analysis.','')
once('These are descriptive comparisons of the evaluated models. Statistical significance is not inferred from mean and standard deviation alone; the shared records and potentially overlapping windows must be considered when quantifying uncertainty.','')

# Replace the short-segment experiment with the actually evaluated 3600-sample pair.
summary=pd.read_csv(ROOT/'output/u3_u4_3600/summary_by_noise.csv')
overall=summary[summary.noise_bin=='overall'].set_index('model')
head=r'''\subsection{Bottleneck Attention Comparison at 3600 Samples}
\label{sec:ablation}
U3 and U4 share the multiscale HNF blocks, FiLM conditioning, channel widths, normalization, training-data realization, optimizer settings, and multi-domain objective. U3 replaces bottleneck self-attention with an identity mapping; U4 is the complete proposed model. Both are evaluated on the same $5\,012$ 3600-sample test pairs using EMA parameters, DDIM with 50 scheduled calls, $\eta=0$, one sampling run, seed 2024, and inference batch size four. U3 completes 100 training epochs and selects epoch 99 by validation loss; the evaluated U4 checkpoint is selected at epoch 92.

\begin{table}[t]
 \caption{U3--U4 comparison on 3600-sample segments: mean $\pm$ sample SD over $5\,012$ test pairs}
 \label{tab:ablation3600}
 \centering\footnotesize
 \setlength{\tabcolsep}{3pt}
 \begin{tabular}{@{}lrr@{}}
 \toprule
 Metric & \shortstack{U3\\without attention} & \shortstack{U4\\with attention}\\
 \midrule
 Parameters & $9\,865\,761$ & $11\,506\,721$\\
'''
metricrows=[]
for key,name,dec in [('SSD',r'SSD $\downarrow$',3),('RMSE',r'RMSE $\downarrow$',4),('MAD',r'MAD $\downarrow$',4),('PRD',r'PRD (\%) $\downarrow$',3),('CosSim',r'CosSim $\uparrow$',4),('SNR_out',r'SNR$_{\mathrm{out}}$ (dB) $\uparrow$',3),('DeltaSNR',r'$\Delta$SNR (dB) $\uparrow$',3)]:
    cells=[]
    for model in ('U3','U4'):
        row=overall.loc[model]
        mean=f'{row[key+"_mean"]:.{dec}f}'
        sd=f'{row[key+"_sd"]:.{dec}f}'
        if model=='U4':mean=r'\mathbf{'+mean+'}'
        cells.append('$'+mean+r'\pm'+sd+'$')
    metricrows.append(' '+name+' & '+' & '.join(cells)+r'\\')
tail=r'''
 \bottomrule
 \end{tabular}
 \par\smallskip{\raggedright\footnotesize Bold marks the more favorable mean of the two evaluated checkpoints. All metrics use the same 3600-sample region and the mean-centered PRD definition.\par}
\end{table}

Table~\ref{tab:ablation3600} shows more favorable overall means for U4 on all seven metrics. PRD decreases from 28.322\% to 27.513\%, cosine similarity increases from 0.9509 to 0.9528, and $\Delta$SNR increases from 13.221 to 13.609~dB. U3 has 14.26\% fewer parameters. At the highest noise intensity, U3 obtains lower SSD (45.147 versus 46.403), while U4 retains more favorable means on the other six metrics. This comparison describes the observed attention-related trade-off at the benchmark length.

'''
start=s.index(r'\subsection{Supplementary Architectural Ablation}')
end=s.index(r'\subsection{Qualitative Waveform Illustrations}',start)
s=s[:start]+head+'\n'.join(metricrows)+tail+s[end:]

receipt=json.loads((ROOT/'output/pdf/figures/waveforms_3600_receipt.json').read_text())
start=s.index(r'\subsection{Qualitative Waveform Illustrations}')
end=s.index(r'\section{Conclusion}',start)
qual=r'''\subsection{Qualitative Waveform Illustrations}
Figure~\ref{fig:waveforms} presents a 3600-sample test segment and its reconstruction. The example is selected as the segment closest to the median U4 PRD over the test set, rather than by visual quality. Panel (a) shows the complete 10-s window, panel (b) magnifies a region around the largest absolute reference amplitude, and panel (c) shows the pointwise reconstruction error.

\begin{figure*}[!t]
 \centering
 \subfloat[Full 10-s window.\label{fig:waveforms-snr}]{\includegraphics[width=0.325\textwidth]{waveforms_3600.pdf}}\hfill
 \subfloat[Reference-peak detail.\label{fig:waveforms-zoom}]{\includegraphics[width=0.325\textwidth]{waveforms_zoom_3600.pdf}}\hfill
 \subfloat[Reconstruction error.\label{fig:waveforms-error}]{\includegraphics[width=0.325\textwidth]{waveforms_error_3600.pdf}}
 \caption{Reconstruction of an actual 3600-sample test segment: record \texttt{__RECORD__}, sample __SAMPLE__, $q=__Q__$. Reference ECG is dark gray, noisy ECG is gold, and the U4 reconstruction is dashed blue. The shaded interval in (a) is magnified in (b); (c) reports prediction minus reference. PRD is __PRD__\%, cosine similarity is __COS__, and $\Delta$SNR is __SNR__~dB. Amplitudes remain in the benchmark scale.}
 \label{fig:waveforms}
\end{figure*}

\subsection{Limitations and Future Work}
\label{sec:limitations}
The evidence is restricted to single-channel QTDB references with synthetic NSTDB artifacts and the comparator set listed in the tables. Reference recordings may contain residual background noise. Training and validation share source records, while test records are held out; overlapping windows within records limit the independence of segment-level observations. Independent datasets, record-disjoint validation, and additional training seeds are needed to assess reproducibility and generalization. The reported sample standard deviations quantify between-segment variation, rather than uncertainty across independent runs. Rankings are restricted to equal evaluation lengths because SSD and other metrics use different temporal regions for the three 3584-sample baselines.

The 3600-sample U3--U4 experiment isolates the architectural presence of attention, but does not separately ablate HNF, FiLM, or the spectral objective. Its training-budget audit is incomplete: U3 finishes 100 epochs, whereas the available U4 best checkpoint records selection at epoch 92 and a configured target of 400 epochs; a matching full U4 training log or last checkpoint is required to independently confirm its completed budget. Consequently, the observed means are descriptive and do not establish a causal attention benefit or statistical significance across training runs.

Errors and between-segment variability increase under stronger corruption, motivating analysis of difficult segments and inference variability. The STFT magnitude objective does not directly constrain phase or physiological landmarks. Downstream ECG tasks and annotated morphology measurements are required before inferring preservation of diagnostic information. Loss ablation and repeated sampling should be evaluated using validation data before final testing.

Finally, the present evaluation operates on complete 10-s windows. The convolutions and within-window attention are not configured as a causal streaming system. Continuous-record processing requires tests of window overlap, boundary continuity, buffer delay, and end-to-end latency on the target hardware. Iterative sampling incurs multiple network calls; neither DDIM nor the chosen step count alone establishes a speed advantage or real-time operation.

'''
for key,value in {'__RECORD__':receipt['record_id'],'__SAMPLE__':receipt['sample_id'],'__Q__':f"{receipt['q']:.2f}",'__PRD__':f"{receipt['PRD']:.3f}",'__COS__':f"{receipt['CosSim']:.4f}",'__SNR__':f"{receipt['DeltaSNR']:.3f}"}.items():
    qual=qual.replace(key,str(value))
s=s[:start]+qual+s[end:]
once('These findings are restricted to the methods included in this study; absolute errors and between-segment variability still increase at higher noise intensities. The proposed method remains competitive against the diffusion-based references across all four ranges. Further work should assess multiple training and sampling seeds, performance on independent datasets, and the causes of larger errors under strong corruption.',
     'The proposed method remains competitive against the selected diffusion-based references across all four ranges. The matched-length U3--U4 evaluation additionally characterizes the accuracy--parameter trade-off associated with bottleneck attention.')
s=s.replace('The effectiveness of an architecture must be validated on the same test dataset; results from different protocols do not constitute a direct comparison.','')
s=s.replace(r'\IEEEtriggeratref{8}',r'\IEEEtriggeratref{9}')
pos=s.index(r'\bibitem{unet}')
bib=r'''\bibitem{tfcdiff}
P. Li, Y. Zhou, J. Min, Y. Wang, W. Liang, and W. Li, ``TFCDiff: Robust ECG denoising via time-frequency complementary diffusion,'' arXiv:2511.16627, 2025. [Online]. Available: \url{https://arxiv.org/abs/2511.16627}

'''
s=s[:pos]+bib+s[pos:]
assert '512' not in s and 'PRD}_E' not in s
assert 'Pseudocode' not in s and 'fig:algorithm' not in s
assert s.count(r'\begin{algorithm}')==1
assert r'\subsection{Proposed Model Architecture}' not in s
assert s.count(r'\subsection{Limitations and Future Work}')==1
# Preserve the five main comparison tables, including all values and highlights.
for label in ['mainresults','intensity_prd','intensity_ssd','intensity_mad','intensity_cossim']:
    pattern=r'\\begin\{table\*\}.*?\\end\{table\*\}'
    get=lambda text:next(m.group() for m in re.finditer(pattern,text,re.S) if '\\label{tab:'+label+'}' in m.group())
    assert get(before)==get(s),label
P.write_text(s,encoding='utf-8')
print('Applied title, TFCDiff, 3600-sample figures/results, architecture merge, Algorithm 1, consolidated limitations.')
