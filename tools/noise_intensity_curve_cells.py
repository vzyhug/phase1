"""Notebook cells for fine-grained descriptive curves from existing test metrics."""
import textwrap
import nbformat as nbf

def curve_cells():
    cells = [nbf.v4.new_markdown_cell(textwrap.dedent('''
    ## Fine-grained noise-intensity curves — no additional inference

    Plot existing per-segment metrics at finer q intervals. All 13 models are
    shown in separate comparison panels; the three 3584-point models remain
    separate from the 3600-point comparisons. Points represent means within
    intervals, not repeated corruption of the same clean ECG.

    Set `CURVE_RECORD = "sel123"` to restrict the plot to that held-out record,
    or leave `None` to use all 14 test records. The 0.10 interval width gives
    18 points instead of four. Smaller widths are allowed, but may leave too
    few samples per point, especially for a single record. Counts and SD are
    exported; SD is segment variability, not a confidence interval. Lines merely
    connect descriptive estimates; they do not imply continuous measurements.

    For a **controlled sweep**, choose clean segments and noise waveforms before
    inspecting model outcomes, hold them fixed, and vary only q. From an existing
    pair at q_i > 0, its fixed noise waveform can be defined as
    `n_i = (noisy_i - clean_i) / q_i`; then construct
    `noisy_i(q) = clean_i + q*n_i`. This requires fresh model inference but no
    retraining. A single record is an illustrative case study, not evidence of
    generalization across patients. Select diffusion seeds and normalization rules
    consistently across levels and report the sampling policy.
    ''').strip())]
    cells.append(nbf.v4.new_code_cell(textwrap.dedent('''
    import matplotlib.pyplot as plt
    CURVE_RECORD = None  # e.g. "sel123"; None = all held-out records
    CURVE_Q_WIDTH = 0.10  # 0.10 -> 18 intervals; 0.05 -> 36
    CURVE_MIN_SAMPLES = 10
    curve_dir = TABLE_OUT / 'fine_curves'
    curve_dir.mkdir(exist_ok=True)
    curve_data = detail.copy()
    if CURVE_RECORD is not None:
        curve_data = curve_data[curve_data.record_id == CURVE_RECORD].copy()
        if curve_data.empty: raise ValueError(f'Unknown test record: {CURVE_RECORD}')
    width_cents = int(round(CURVE_Q_WIDTH*100))
    if width_cents < 1 or not np.isclose(width_cents/100, CURVE_Q_WIDTH) or 180 % width_cents:
        raise ValueError('Use a width in 0.01 increments that divides the 0.2–2.0 range.')
    q_cents = np.rint(curve_data.q.to_numpy()*100).astype(int)
    if not np.allclose(q_cents/100, curve_data.q) or np.any((q_cents<20)|(q_cents>200)):
        raise ValueError('Unexpected q grid or range')
    curve_data['q_bin'] = np.minimum((q_cents-20)//width_cents, 180//width_cents-1)
    curve_data['q_center'] = 0.2+(curve_data.q_bin+0.5)*CURVE_Q_WIDTH
    curve_stats = curve_data.groupby(['model','metric_length','q_bin','q_center'], observed=True)[list(METRICS)].agg(['mean','std','count'])
    curve_stats.columns = ['_'.join(c) for c in curve_stats.columns]
    curve_stats = curve_stats.reset_index()
    scope = CURVE_RECORD or 'all_records'
    curve_stats.to_csv(curve_dir/f'fine_curve_metrics_{scope}.csv', index=False)
    curve_counts = curve_data[curve_data.model=='Proposed'].groupby(['q_bin','q_center'],observed=True).size()
    display(curve_counts.rename('N segments per model').to_frame())
    print(f'{scope}: {len(curve_counts)} intervals; N/point {curve_counts.min()}–{curve_counts.max()}')
    print('Existing predictions only: no model inference was rerun.')
    ''').strip()))
    cells.append(nbf.v4.new_code_cell(textwrap.dedent('''
    CURVE_GROUPS = [
        ('Diffusion models | 3600 points', ['Proposed','TFCDiff','DeScoD']),
        ('Transformer comparisons | 3600 points', ['Proposed','TCDAE','CBAM_Transformer_DAE']),
        ('DeepFilter comparisons | 3600 points', ['Proposed','DeepFilter_DRNN','DeepFilter_Vanilla_L','DeepFilter_Vanilla_NL','DeepFilter_Multibranch_LANL','DeepFilter_Multibranch_LANLD']),
        ('Separate evaluation group | 3584 points', ['DeepFilter_FCN_DAE','CBAM_Attention_Skip_DAE','CBAM_ECA_Skip_DAE']),
    ]
    other_models = [v for v in MODEL_ORDER if v != 'Proposed']
    palette = ['#2166ac','#b27d12','#c65e28','#71832f','#aa517e']
    curve_colors = {name:palette[i%5] for i,name in enumerate(other_models)}
    curve_styles = {name:['-','--',':','-.'][i//5] for i,name in enumerate(other_models)}
    curve_colors['Proposed'], curve_styles['Proposed'] = '#222222', '-'

    def plot_noise_curve(metric):
        fig, axes = plt.subplots(2,2,figsize=(15,10),sharex=True,sharey=True)
        for ax,(title,names) in zip(axes.flat,CURVE_GROUPS):
            for name in names:
                g = curve_stats[curve_stats.model==name].sort_values('q_center')
                g = g.set_index('q_bin').reindex(range(180//width_cents))
                x = 0.2+(np.arange(len(g))+0.5)*CURVE_Q_WIDTH
                values = g[f'{metric}_mean'].where(g[f'{metric}_count']>=CURVE_MIN_SAMPLES)
                ax.plot(x,values,label=MODEL_LABELS[name].replace(' *',''),
                        color=curve_colors[name],linestyle=curve_styles[name],
                        marker='o' if name=='Proposed' else None,markersize=3,linewidth=1.7)
            ax.set_title(title,fontsize=12,loc='left')
            ax.set_xlabel('Noise intensity q (peak-to-peak scaling)',fontsize=10)
            ax.set_ylabel(METRICS[metric][0],fontsize=10)
            ax.set_xlim(.2,2.0)
            ax.set_xticks(np.arange(.2,2.01,.2))
            if metric=='CosSim': ax.set_ylim(0,1)
            else: ax.set_ylim(0, float(curve_stats[f'{metric}_mean'].max())*1.08)
            ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
            ax.legend(fontsize=9,loc='best',frameon=False)
        fig.suptitle(f'{metric} versus noise intensity | {scope}',fontsize=16,y=.99)
        fig.text(.5,.015,f'Mean per q interval (width {CURVE_Q_WIDTH:.2f}); different existing segments across intervals. '
                 f'Points with N < {CURVE_MIN_SAMPLES} omitted. 3584-point group evaluated separately.',
                 ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.045,1,.96))
        for ext in ('png','pdf'):
            fig.savefig(curve_dir/f'{metric}_vs_q_{scope}.{ext}',dpi=180,bbox_inches='tight')
        plt.show()
        plt.close(fig)
    ''').strip()))
    for metric in ['PRD','RMSE','CosSim']:
        cells.append(nbf.v4.new_markdown_cell(f'### {metric}: finer noise-intensity intervals'))
        cells.append(nbf.v4.new_code_cell(f'plot_noise_curve({metric!r})'))
    return cells
