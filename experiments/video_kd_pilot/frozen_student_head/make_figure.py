"""Render the prespecified C1 head comparison from the saved analysis tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    analysis, out = args.root / 'analysis', args.root / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(analysis / 'metrics_by_seed.csv')
    scores = scores[scores.source_condition.eq('C1')]
    means = scores.groupby('method').mean(numeric_only=True)
    intervals = pd.read_csv(analysis / 'paired_group_intervals.csv')
    intervals = intervals[intervals.source_condition.eq('C1') & intervals.reference_method.eq('original')]
    differences = pd.read_csv(analysis / 'differences_by_seed.csv')
    differences = differences[differences.source_condition.eq('C1') & differences.reference_method.eq('original')]
    order = ['original', 'margin_affine', 'linear32']
    names = ['Original head', 'Positive affine', '32-D linear']
    colors = ['#7a8594', '#148082', '#466cc2']
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.5), gridspec_kw={'width_ratios': [1.2, 1, 1]})
    for j, method in enumerate(order[1:]):
        y = 1 - j
        row = intervals[intervals.method.eq(method) & intervals.metric.eq('f1_percent')].iloc[0]
        ax[0].errorbar(row.delta, y, xerr=[[row.delta-row.lower], [row.upper-row.delta]],
                       fmt='o', color=colors[j+1], capsize=5, lw=2, markersize=7)
        values = differences[differences.method.eq(method)].sort_values('seed').delta_f1_percent.to_numpy()
        ax[0].scatter(values, y + np.array([-.13, -.19, -.25]), s=20, color=colors[j+1], alpha=.6)
        ax[0].text(row.delta, y+.17, f'{row.delta:+.2f} [{row.lower:+.2f}, {row.upper:+.2f}]',
                   ha='center', fontsize=9)
    ax[0].axvline(0, lw=1, color='#777777', ls='--')
    ax[0].set(yticks=[1, 0], yticklabels=names[1:], xlabel='Macro-F1 change (percentage points)',
               ylim=(-.55, 1.6), xlim=(-1.6, 2.6), title='A  Classification gain is uncertain')
    ax[0].spines['left'].set_visible(False)
    nll = [means.loc[m, 'nll'] for m in order]
    bars = ax[1].bar(np.arange(3), nll, color=colors, width=.65)
    for bar, v in zip(bars, nll):
        ax[1].text(bar.get_x()+bar.get_width()/2, v+.025, f'{v:.3f}', ha='center')
    ax[1].set(xticks=range(3), xticklabels=['Original', 'Affine', '32-D'], ylabel='NLL (lower is better)',
               ylim=(0, .92), title='B  Probability scores worsen')
    total = scores.groupby('method')[['false_positives', 'false_negatives', 'high_conf_errors']].sum().loc[order]
    x = np.arange(3)
    ax[2].bar(x, total.false_positives, color='#c78d32', label='Nonviolent false alarms', width=.65)
    ax[2].bar(x, total.false_negatives, bottom=total.false_positives, color='#657e9c', label='Violence misses', width=.65)
    for i, (_, row) in enumerate(total.iterrows()):
        ax[2].text(i, row.false_positives/2, str(int(row.false_positives)), ha='center', va='center', color='white')
        ax[2].text(i, row.false_positives+row.false_negatives/2, str(int(row.false_negatives)), ha='center', va='center', color='white')
        ax[2].text(i, row.false_positives+row.false_negatives+15,
                   f'HC errors: {int(row.high_conf_errors)}', ha='center', fontsize=9)
    ax[2].set(xticks=range(3), xticklabels=['Original', 'Affine', '32-D'], ylabel='Error judgments across three seeds',
               ylim=(0, 710), title='C  Fewer false alarms, more misses')
    ax[2].legend(loc='upper left', bbox_to_anchor=(-.03, -.1), frameon=False, fontsize=8)
    fig.suptitle('Frozen C=1 students: refitting the last head does not resolve persistent false alarms',
                 fontsize=14, x=.51, y=.99)
    fig.text(.01, .015,
        '924 development clips / 80 material groups; four outer folds and three paired seeds. '
        'Scores: equal fold/seed means. Counts: 2,772 repeated judgments.\n'
        'A: 95% group-conditional intervals with fixed fitted models; small dots are the three seed effects. '
        'High confidence (HC): predicted-class probability >= 0.95.', fontsize=8, color='#444444')
    fig.tight_layout(rect=[0, .105, 1, .93], w_pad=2.2)
    fig.savefig(out / 'c1_head_diagnostic.png', dpi=180, bbox_inches='tight')
    fig.savefig(out / 'c1_head_diagnostic.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
