from pathlib import Path
import re
p = Path(__file__).resolve().parents[2] / 'paper-eng.tex'
s = p.read_text(encoding='utf-8')
replacements = {
    'Chuẩn bị cặp dữ liệu ECG tham chiếu--nhiễu.': 'Preparing reference--noisy ECG data pairs.',
    'Huấn luyện mô hình khuếch tán có điều kiện.': 'Training the conditional diffusion model.',
    'Khôi phục ECG bằng quá trình lấy mẫu DDIM.': 'ECG reconstruction using DDIM sampling.',
    'Dạng sóng và SNR.': 'Waveforms and SNR.',
    'Vùng phóng to quanh đỉnh tham chiếu.': 'Magnified region around the reference peak.',
    'Sai số phục hồi và RMSE.': 'Reconstruction error and RMSE.',
    'nối skip': 'skip concatenation',
    'Self-attention tại bottleneck': 'Self-Attention at the Bottleneck',
    'Tách train, validation và test': 'Training, Validation, and Test Splits',
    'ms/đoạn': 'ms/segment',
    'multi-ratio': 'multi-scale',
    'Multi-ratio': 'Multi-Scale',
    'unidirectional noise-predicting': 'one-dimensional noise prediction',
    'Traditional filtration methods': 'Traditional Filtering Methods',
    'Related Studies': 'Related Work',
    'Diffusion and Mechanisms of Characteristic Behavior': 'Diffusion and Feature Representation Mechanisms',
    'Conditioned diffusion process': 'Conditional Diffusion Process',
    'ECG Estimation and Inversion Process': 'ECG Estimation and the Reverse Process',
    'HNF--FiLM Network Architecture 1D U-Net': 'HNF--FiLM 1D U-Net Architecture',
    'The building blocks of the architecture': 'Architectural Building Blocks',
    'Time-Frequency Target Function': 'Time--Frequency Objective Function',
    'Reasoning using DDIM': 'Inference Using DDIM',
    'Create a reference ECG segment': 'Reference ECG Segment Generation',
    'Indicators and Evaluation Process': 'Metrics and Evaluation Procedure',
    'Comparison against the QTDB benchmark 3600 score': 'Comparison on the 3600-Point QTDB Benchmark',
    'Scope of Protocols to Be Evaluated': 'Scope of the Evaluation Protocols',
    'Limits and Directions for Expansion': 'Limitations and Future Work',
    'Characteristic dimensions with input': 'Feature dimensions for input',
    'local reception fields': 'local receptive fields',
    'sine-shaped embedding': 'sinusoidal embedding',
    'component-wise elimination experiments': 'ablation experiments',
    'an MAD': 'a MAD',
    'amplitude error': 'magnitude error',
    'STFT amplitude': 'STFT magnitude',
    'The reference ECG is sourced from the QT Database; noise sources are sourced from the MIT-BIH Noise Stress Test Database.': 'Reference ECGs are obtained from the QT Database, and noise recordings are obtained from the MIT-BIH Noise Stress Test Database.',
    'the 3584 scoring variants': 'variants evaluated on 3584 points',
    'The observed model is written as': 'The observation model is written as',
    'the diffusion rate as inputs': 'the diffusion level as inputs',
    'the $\\beta_t$ calendar': 'the $\\beta_t$ schedule',
    'The $\\beta_t$ calendar': 'The $\\beta_t$ schedule',
    'The signal inputs are connected according to the channel order:': 'The signal inputs are concatenated along the channel dimension:',
    'A synthesis method is': 'The modulation is defined as',
    'The results are concatenated and displayed on the original number of channels:': 'The results are concatenated and projected back to the original channel count:',
    'The current block does not use the affine parameters learned during instance normalization.': 'The current block does not use learnable affine parameters in instance normalization.',
    'The spectral components are normalized according to $w(s)$': 'The spectral term is weighted by $w(s)$',
    'Test (keep separate)': 'Test (held out)',
    'Position & Main processing & Channel': 'Location & Main operation & Channels',
    'Input: & Connect': 'Input & Concatenate',
    'Proposal (HNF-FiLM': 'Proposed (HNF-FiLM',
    'diagnostic conservation': 'preservation of diagnostic information',
    'Figure ~': 'Figure~',
    'Table ~': 'Table~',
    'Section ~': 'Section~',
    'in ~\\eqref': 'in~\\eqref',
    'for ~\\eqref': 'for~\\eqref',
    '250~ Hz': '250~Hz',
    '40~ ms': '40~ms',
}
for a,b in replacements.items(): s = s.replace(a,b)
s = re.sub(r'^với$', 'where', s, flags=re.M)
s = re.sub(r'(\\(?:section|subsection|subsubsection|paragraph|caption)\{)\s+', r'\1', s)
s = re.sub(r' +\}', '}', s)
s = s.replace(r'\caption{: ', r'\caption{')
s = s.replace(r'\pdfstringdefDisableCommands{\def\ecircumflex{e}}'+'\n', '')
# Edits below correct terminology, grammar, and misplaced LaTeX delimiters in the machine translation.
edits = {
 ' \\item Establishes a protocol': r' \item Establish a protocol in which one HNF--FiLM 1D U-Net handles all seven BW/EM/MA combinations, and evaluate it through quantitative measurements, visual inspection, and sampler experiments.',
 'Set $\\beta_t': r'Let $\beta_t\in(0,1)$, $\alpha_t=1-\beta_t$, and $\bar\alpha_t=\prod_{j=1}^{t}\alpha_j$, with $\bar\alpha_0=1$. The forward DDPM chain is defined by\cite{ddpm}',
 'Gaussian noise $\\epsilon$': r'The Gaussian noise $\epsilon$ in~\eqref{eq:forward} is used in the diffusion process; it differs from the BW/EM/MA artifacts in the observed ECG $y$ in~\eqref{eq:observation}. During the forward process, $y$ remains unchanged as the conditioning signal.',
 'During training, the condition score': r'During training, the conditioning level is sampled continuously between two adjacent steps. Sample $t$ uniformly from $\{1,\ldots,T\}$ and',
 'This representation is conditioned': r'This representation conditions the network on the same coefficient used to generate the sample. The network predicts',
 'The source code limits the denominator': r'The source code clamps the denominator to a minimum of $10^{-6}$ for numerical stability. Using the same $s$ as in~\eqref{eq:continuous} avoids a mismatch between the noise level used to generate the sample and the level used for reconstruction.',
 'At discrete points,': r'At discrete timesteps, the DDPM reverse process takes the form',
 'The decoder performs upsampling': r'The decoder upsamples using ConvTranspose1D layers with kernel size 4, stride 2, and padding 1. At each level, the features are concatenated with the corresponding encoder output after FiLM and then passed through HNF. A final Conv1D layer with kernel size 1 maps the features to a single noise prediction channel. No sigmoid or tanh is applied at the output because the target Gaussian noise is not bounded within a fixed interval.',
 'For $\\mathcal{H}$': r'where $\mathcal{H}$, $\mathcal{F}$, $\mathcal{A}$, $\mathcal{D}$, and $\mathcal{U}$ denote HNF, FiLM, attention, downsampling, and upsampling, respectively. Table~\ref{tab:architecture} lists the tensor dimensions for a 512-point input.',
 ' \\caption{HNF--FiLM architecture': r' \caption{HNF--FiLM 1D U-Net architecture for 512-point segments. The bottom central block combines Encoder 4 and self-attention; each decoder performs Up $\rightarrow$ Concat $\rightarrow$ HNF. Skip connections use encoder features after FiLM. The labels $e(s)$ denote the same conditioning embedding for all four encoders. Inputs are the observed ECG $y$ and diffusion state $x_s$; the output $\hat\epsilon$ is predicted Gaussian noise, rather than a clean ECG. Synthetic waveforms illustrate signal types and are not experimental results.}',
 'where $\\mathcal{R}$ is the identity': r'where $\mathcal{R}$ is the identity mapping when the channel count is unchanged, or a Conv1D layer with kernel size 1 when it changes. The design combines different local receptive fields while retaining a feature branch that bypasses normalization. Preservation of amplitude and morphology must be verified experimentally because convolution and activation still transform the features.',
 'Given a $e_4$': r'For $e_4$ of length $L_b=L/8$, convolutions with kernel size 1 generate the query, key, and value. Within each head, the representations are arranged along the time dimension as $Q_h,K_h,V_h\in\mathbb{R}^{L_b\times d_h}$. Attention is computed as',
 ' \\caption{Component blocks:': r' \caption{Architectural building blocks: (a) HNF aggregates four kernel branches, normalizes half the channels, and adds the residual after ReLU; (b) FiLM generates scale and shift from the diffusion-level embedding and broadcasts them along the time dimension; (c) four-head self-attention with the value branch and output projection. Dimensions in (c) correspond to the bottleneck for a 512-point segment.}',
 'Predicted noise components': r'The noise prediction term uses the mean L1 error:',
 'Here, “time domain”': r'Here, ``time domain'' refers to the error in the predicted noise sequence, rather than a direct L1 loss between the ECG signals $x_0$ and $\hat x_0$. Averaging prevents the loss scale from increasing linearly with batch size or segment length.',
 'The notebook currently uses the': r'The notebook currently uses the quadratic schedule $\tau_j=\lfloor T(j/S)^2\rfloor$. Flooring may produce repeated timesteps; a repeated timestep does not advance time, although the implementation may still call the network. Speed evaluations should report the actual number of network evaluations (NFE), timestep schedule, and latency. Using DDIM or choosing $S=50$ alone does not demonstrate a speedup over 50-step DDPM.',
 'The main architectural experiment': r'The main architecture experiment uses preprocessed 512-point segments and a single model trained on multiple noise combinations. Checkpoints specialized for BW, EM, or MA belong to a different protocol and do not replace the model trained on mixed data. Comparisons with external models in Table~\ref{tab:mainresults} use the 3600-point benchmark described in Section~\ref{sec:benchmark3600}; this differs from the 512-point input size used to describe and train the model in the main protocol.',
 'Each record is read from': r'Channel index 0 is read from each record. The \texttt{pu1} annotation, generated automatically from channel index 1 of the same record, is used to identify P-wave onsets and beat landmarks on the shared time axis\cite{qtdb}. These landmarks should not be equated with boundaries manually annotated by experts. Each segment starts approximately 40~ms before the P-wave onset. Two consecutive start positions define a candidate segment.',
 'The segment is reflected at': r'Each segment is reflection-padded at its boundaries before resampling to 360~Hz, after which the resampling padding is removed. Segments that are invalid, contain more than one R landmark, exceed 496 points after resampling, contain nonfinite values, or have constant amplitude are discarded. For a valid segment $u$, $[u(0)+u(L_u-1)]/2$ is subtracted from the entire segment to correct the boundary level. The segment is placed in a zero-padded array of length 512 starting at index 16. Thus, 512 is the tensor size; the useful physiological duration also depends on the unpadded segment length. This procedure does not directly extract fixed 512-point windows from continuous recordings.',
 'Protocols reserved for': r'The protocol reserves 14 records for testing: \texttt{sel123}, \texttt{sel233}, \texttt{sel302}, \texttt{sel307}, \texttt{sel820}, \texttt{sel853}, \texttt{sel16420}, \texttt{sel16795}, \texttt{sele0106}, \texttt{sele0121}, \texttt{sel32}, \texttt{sel49}, \texttt{sel14046}, and \texttt{sel15814}. Of the remaining 91 records processed for training/validation, 90 contain valid segments, yielding $72\,395$ reference ECG segments. Record \texttt{sel33} contributes no valid segments because all 522 candidates exceed the 496-point limit after resampling. Valid segments are shuffled with seed 1234 and split at $\lfloor0.70N\rfloor$, yielding $50\,676$ training and $21\,719$ validation segments. Segment identifiers and manifest order are checked against per-record audits; split indices match the fingerprint stored in the HNF--FiLM 1D U-Net checkpoint. Table~\ref{tab:data} reports unique reference segments without multiplying by the number of noise combinations.',
 ' \\caption{Reference ECG statistics': r' \caption{Reference ECG statistics for the 512-point protocol}',
 ' Set & Record number': r' Split & Records & Valid segments\\',
 ' \\par\\smallskip{\\raggedright\\footnotesize The training and validation': r' \par\smallskip{\raggedright\footnotesize Training and validation share the same 90 records but have disjoint segment identifiers; record counts should not be added across these rows. Segment counts are measured before the DataLoader drops the final batch. The test set contains 14 held-out records and 13\,316 valid ECG segments; each segment is paired with exactly one MIX7 noise group.\par}',
 'Independent testing is performed': r'The test set is independent at the record level from the data used for optimization and checkpoint selection. Training and validation are not independent at the record level: segments from the same record may appear in both sets. Validation should therefore not be interpreted as a measure of generalization to entirely new patients. Split lists, segment identifiers, noise combinations, intensities, and fingerprints are saved with the HNF--FiLM 1D U-Net checkpoint.',
 'For long patches': r'For 512-point patches:',
 'In the current training notebook, each pair': r'In the current training notebook, both signals in each pair are divided by the same factor:',
 ' \\caption{Training configuration': r' \caption{Training configuration for the 512-point architecture experiment}',
 ' ECG channel /': r' ECG channels / tensor length & 1 / 512 points\\',
 ' Frequency after resampling:': r' Sampling rate after resampling & 360~Hz\\',
 ' Network Input/Output': r' Network input / output channels & 2 / 1\\',
 ' Number of encoder channels:': r' Encoder channels & 80, 160, 320, 640\\',
 ' Calendar $\\beta$': r' $\beta$ schedule & Quadratic\\',
 ' Seed data and training:': r' Data and training seed & 1234\\',
 ' GPU / &': r' GPU / library version & GPU-T4\\',
 '     \\STATE Select': r'     \STATE Sample $t$, the level $s$, and Gaussian noise $\epsilon$',
 '     \\STATE creates': r'     \STATE Construct $x_s$ using~\eqref{eq:continuous}',
 '     \\STATE Reconstruct': r'     \STATE Reconstruct $\hat x_0$ using~\eqref{eq:x0}',
 '     \\STATE Updated': r'     \STATE Update $\theta^{\mathrm{EMA}}$',
 'The energy model': r'Zero-energy samples are detected during data validation or handled using a consistent numerical stability constant. Some benchmarks use a different PRD denominator, such as mean-centered energy or a prediction-based quantity; these variants must be named separately and cannot directly replace~\eqref{eq:prd}.',
 'Specifically, for the 3600 benchmark': r'For the 3600-point benchmark, the evaluation notebook uses seed 2024, a Tesla T4 GPU, and PyTorch 2.11.0+cu128. Proposed/TFCDiff/DeScoD use batch size 4; the Keras models use batch size 16 for DRNN and 32 for the other variants. Proposed uses 50-step EMA-DDIM ($\eta=0$, 1-shot), normalizes each segment by the maximum absolute value of its noisy input, and rescales the output accordingly. TFCDiff uses an orthonormal DCT, retains the first 1000 coefficients divided by 3, applies 50-step DDPM, and reconstructs with the IDCT; baseline models receive raw noisy input. Metrics are computed on the same clean--noisy pairs according to the notebook; $\mathrm{PRD}_{\mathrm{standard}}=100\sqrt{\mathrm{SSD}/\sum_t(y_t-\bar y)^2}$ uses the mean-centered clean-signal energy of each segment and differs from PRD$_E$ in~\eqref{eq:prd}. Timing is measured in a single run without warm-up or independent repetitions; the timed scope differs across Proposed, TFCDiff, and the Keras models. Therefore, benchmark latencies are reported for reference and are not used to rank speed.',
 ' \\caption{The mean value reported': r' \caption{Reported means on the 3600-point QTDB mixed-noise benchmark; variants evaluated on 3584 points are listed separately}',
 ' \\multicolumn{8}{@ {}l}{\\textit{Dot': r' \multicolumn{8}{@{}l}{\textit{Evaluated on all 3600 points}}\\',
 ' \\multicolumn{8}{@ {}l}{\\textit{.': r' \multicolumn{8}{@{}l}{\textit{Evaluated on 3584 points: ranked separately}}\\',
 '\\par\\smallskip{\\raggedright\\footnotesize DF:': r'\par\smallskip{\raggedright\footnotesize DF: DeepFilter. PRD$_{\mathrm{std}}$ uses the energy of the mean-centered clean signal for each segment as its denominator, following the evaluation code; it therefore differs from PRD$_E$ in~\eqref{eq:prd}.\par}',
 'Among the group of models': r'Among methods evaluated on all 3600 points, the proposed model achieves MAD 0.313, PRD$_{\mathrm{std}}$ 27.513\%, output SNR 12.414 dB, and SNR improvement 13.609 dB; these are leading values within the group for the corresponding metrics. CBAM--Transformer achieves SSD 21.929 and CosSim 0.9572, compared with 22.464 and 0.9528 for the proposed model. Overall, the methods exhibit different strengths depending on the metric, while the proposed model remains competitive across multiple criteria. These results constitute a descriptive comparison on a common benchmark.',
 ' \\caption{HNF--FiLM Results': r' \caption{HNF--FiLM 1D U-Net results by noise group on the 512-point QTDB test set (mean $\pm$ standard deviation)}',
 ' \\par\\smallskip{\\raggedright\\footnotesize The values are': r' \par\smallskip{\raggedright\footnotesize Values are mean $\pm$ standard deviation across valid ECG segments, excluding padding. Each test segment belongs to exactly one group in the MIX7 manifest; $N$ is the group size. Inference uses the EMA checkpoint, 50-step DDIM, and 1-shot sampling.\par}',
 'Table~\\ref{tab:ddimresults} examines': r'Table~\ref{tab:ddimresults} examines four sampler configurations using the same HNF--FiLM 1D U-Net checkpoint and the same 13\,316 test pairs: 50-step DDPM and deterministic DDIM ($\eta=0$) with 10, 25, or 50 steps. Each configuration uses one sampling run (1-shot), the same initial Gaussian seed, and the same test-pair order. RMSE is calculated over the valid ECG region; latency is the mean inference time per 512-point segment after warm-up. DDIM step counts are specified in advance to study the quality--cost trade-off and are not optimized directly on the test set.',
 ' \\caption{Survey of the 1-shot': r' \caption{1-shot sampler evaluation on 13\,316 test pairs using the HNF--FiLM 1D U-Net checkpoint}',
 'This paper presents a method': r'This paper presents a single-lead ECG denoising method based on conditional DDPM with an HNF--FiLM 1D U-Net. The model combines multi-scale feature extraction, diffusion-level modulation, and bottleneck self-attention; the learning objective combines noise prediction with a weighted relative spectral error. Across 13\,316 test segments from seven BW/EM/MA combinations, group-average RMSE ranges from 0.0857--0.1100, and BW achieves the highest mean SNR improvement of 19.48 dB. Using the same test pairs and 1-shot sampling, 10-step DDIM achieves RMSE 0.0966 and mean latency 19.192 ms/segment, compared with 0.0980 and 95.434 ms/segment for 50-step DDPM. On the 3600-point benchmark, the model achieves MAD 0.313, PRD$_{\mathrm{standard}}$ 27.513\%, and SNR improvement 13.609 dB. The two protocols provide complementary perspectives on short-segment denoising, sampling, and long-segment processing; benchmark results compare the proposed model with reference models on the same test set.',
}
lines = s.splitlines()
found = set()
for i,line in enumerate(lines):
    for prefix,new in edits.items():
        if line.startswith(prefix):
            lines[i] = new
            found.add(prefix)
            break
missing = set(edits)-found
assert not missing, missing
s = '\n'.join(lines)+'\n'
s = s.replace(r'\FOR{ for each training mini-batch}', r'\FOR{each training mini-batch}')
s = s.replace(r'\FOR{ each epoch}', r'\FOR{each epoch}')
p.write_text(s, encoding='utf-8')
print('Applied terminology, syntax, and academic English review.')
