"""Portrait Figure 1 panels embedded into the self-contained Colab notebook.

Drawing helpers and palette are supplied by the notebook builder. Coordinates
are local to each panel: x in [0, 10]; y extents are configured in the notebook.
This is method-diagram code, not a simulation or experimental result.
"""


def draw_panel_a(ax):
    label(ax, 5, 19.55, '(a) Data preparation', size=9.2, weight='bold')
    qt = box(ax, 2.7, 18.25, 4.2, 1.3,
             'QTDB\nSingle-lead ECG', fill=WHITE)
    nst = box(ax, 7.3, 18.25, 4.2, 1.3,
              'NSTDB\nBW / EM / MA', fill=WHITE)
    prep = box(ax, 2.7, 15.75, 4.2, 2.4,
               'Resample to 360 Hz\n10-s windows\n3600 samples')
    mix = box(ax, 7.3, 15.75, 4.2, 2.4,
              'BW / EM / MA patches\nRandom weighted mix\n3600 samples', fill=HNF_FILL)
    pairs = box(ax, 5, 12.35, 8.4, 2.4,
                'Create reference / noisy pairs\n'
                + r'$n_{\rm mix}=\mathrm{WeightedMix}(n_{BW},n_{EM},n_{MA})$' + '\n'
                + r'$y=x_0+\kappa n_{\rm mix}$' + '\n'
                + r'Scale once: $\kappa=q\,\mathrm{ptp}(x_0)/\mathrm{ptp}(n_{mix})$', fill=HNF_FILL)
    norm = box(ax, 5, 8.9, 8.4, 1.8,
               'Shared normalization of ' + r'$(x_0,y)$' + '\nScale from the noisy ECG only')
    split = box(ax, 5, 5.9, 8.4, 2.0,
                'Fixed train / validation / test pairs\nStore record ID, sample ID and noise level')
    output = box(ax, 5, 2.95, 8.4, 1.8,
                 'Output pairs ' + r'$(x_0,y)$' + '\nEach signal: '
                 + r'$1\times3600$', fill=WHITE)
    arrow(ax, [qt['bottom'], prep['top']])
    arrow(ax, [nst['bottom'], mix['top']])
    arrow(ax, [prep['bottom'], (2.7, 14.0), (3.5, 14.0), (3.5, 13.55)])
    arrow(ax, [mix['bottom'], (7.3, 14.0), (6.5, 14.0), (6.5, 13.55)])
    label(ax, 2.2, 13.95, r'$x_0$', size=8.2)
    label(ax, 7.9, 13.95, r'$n_{\rm mix}$', size=8.2)
    for upper, lower in zip((pairs, norm, split), (norm, split, output)):
        arrow(ax, [upper['bottom'], lower['top']])
    label(ax, 5, 0.95,
          'Mixed BW / EM / MA; q = 0.20, ..., 1.99.\n'
          'Artifact mixing is separate from diffusion.', size=7.8, color=MUTED)


def draw_panel_b(ax):
    label(ax, 5, 21.55, '(b) Conditional diffusion training', size=9.2, weight='bold')
    source = box(ax, 5, 19.9, 7.6, 1.6,
                 'Pairs ' + r'$(x_0,y)$; $\epsilon\sim\mathcal{N}(0,I)$'
                 + '\nSample diffusion level ' + r'$s$', fill=WHITE)
    forward = box(ax, 5, 17.4, 7.6, 1.8,
                  'Forward diffusion\n' + r'$x_s=sx_0+\sqrt{1-s^2}\epsilon$')
    net = box(ax, 5, 14.4, 7.6, 2.2,
              'HNF–FiLM 1D U-Net (U4)\n'
              + r'Concat $[x_s,y]$; encoder FiLM($s$)'
              + '\nEncoder / decoder HNF\nBottleneck attention', fill=HNF_FILL)
    prediction = box(ax, 5, 11.85, 7.6, 1.2,
                     'Gaussian noise prediction\n' + r'$\hat\epsilon=\epsilon_\theta(x_s,y,s)$',
                     fill=WHITE)
    reconstruction = box(ax, 5, 9.4, 7.6, 1.8,
                         'Estimate the reference ECG\n'
                         + r'$\hat x_0=(x_s-\sqrt{1-s^2}\hat\epsilon)/s$')
    loss = box(ax, 5, 6.4, 7.6, 2.4,
               'Joint objective\n' + r'$\mathcal{L}=\mathcal{L}_\epsilon+0.1\mathcal{L}_f$'
               + '\nL1: ' + r'$\hat\epsilon$' + ' versus ' + r'$\epsilon$'
               + '\nSTFT: ' + r'$\hat x_0,x_0$' + '; diffusion-SNR weighting',
               fill=FILM_FILL)
    optimizer = box(ax, 5, 3.9, 7.6, 1.2,
                    'Backpropagation\nAdam; update ' + r'$\theta$', fill=HNF_FILL)
    checkpoint = box(ax, 5, 1.55, 7.6, 1.5,
                     'Select by validation loss\nSave network and matching EMA', fill=WHITE)
    for upper, lower in zip(
        (source, forward, net, prediction, reconstruction, loss, optimizer),
        (forward, net, prediction, reconstruction, loss, optimizer, checkpoint),
    ):
        arrow(ax, [upper['bottom'], lower['top']])
    label(ax, 5.5, 16.0, r'$x_s$', size=8.2)
    arrow(ax, [source['right'], (9.45, 19.9), (9.45, 14.4), net['right']],
          color=GOLD, dashed=True)
    label(ax, 9.75, 17.1, r'Condition $y,s$', rotation=90, size=7.8, color=GOLD)
    arrow(ax, [prediction['right'], (9.2, 11.85), (9.2, 6.8), (8.8, 6.8)])
    label(ax, 9.65, 9.1, r'$\hat\epsilon$ for $\mathcal{L}_\epsilon$',
          rotation=90, size=7.8)
    arrow(ax, [optimizer['left'], (0.6, 3.9), (0.6, 14.4), net['left']],
          color=BLUE, dashed=True)
    label(ax, 0.22, 9.1, r'Backpropagate; update $\theta$',
          rotation=90, size=7.8, color=BLUE)


def draw_panel_c(ax):
    label(ax, 5, 16.55, '(c) ECG reconstruction with DDIM', size=9.2, weight='bold')
    checkpoint = box(ax, 5, 15.0, 7.6, 1.5,
                     'Load selected EMA checkpoint\nKeep network weights fixed', fill=WHITE)
    inputs = box(ax, 5, 12.5, 7.6, 1.8,
                 'Observed ECG ' + r'$y$' + '\nNormalize; initialize '
                 + r'$x_T\sim\mathcal{N}(0,I)$', fill=WHITE)
    prediction = box(ax, 5, 9.7, 7.6, 1.8,
                     'Predict at step ' + r'$\tau$' + '\n'
                     + r'$\hat\epsilon_\tau=\epsilon_\theta(x_\tau,y,s_\tau)$',
                     fill=HNF_FILL)
    update = box(ax, 5, 7.0, 7.6, 1.8,
                 'DDIM state update\n' + r'$x_\tau\rightarrow x_{\tau^\prime}$',
                 fill=HNF_FILL)
    repeat = box(ax, 5, 4.6, 7.6, 1.5,
                 'More scheduled DDIM steps?\nReuse the network and condition ' + r'$y$')
    output = box(ax, 5, 1.95, 7.6, 1.6,
                 'Restore amplitude scale\nDenoised ECG\n' + r'$\hat x_0\in\mathbb{R}^{1\times3600}$', fill=WHITE)
    for upper, lower in zip((checkpoint, inputs, prediction, update),
                            (inputs, prediction, update, repeat)):
        arrow(ax, [upper['bottom'], lower['top']])
    arrow(ax, [repeat['bottom'], output['top']])
    label(ax, 5.8, 3.35, 'No', size=8.2)
    arrow(ax, [repeat['right'], (9.45, 4.6), (9.45, 9.7), prediction['right']],
          color=BLUE, dashed=True)
    label(ax, 9.75, 7.15, 'Yes: next scheduled step', rotation=90, size=7.8, color=BLUE)
    label(ax, 5, 0.45, '50 network calls; same observed ECG at every step.', size=7.8, color=MUTED)
