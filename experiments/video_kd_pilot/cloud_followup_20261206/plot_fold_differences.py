"""Plot the observed per-fold F1 changes; no seed-uncertainty error bars are implied."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.analysis / 'fold_differences.csv')
    data = data[data.reference.eq('CE')]
    methods = ['C1_lambda0.1', 'C1_lambda0.25', 'C1_lambda0.5', 'C01_lambda05', 'centered_feature_beta1']
    labels = ['Logit KD: C=1, lambda=0.10', 'Logit KD: C=1, lambda=0.25',
              'Logit KD: C=1, lambda=0.50', 'Logit KD: C=0.1, lambda=0.50',
              'CE + centered feature: beta=1']
    colors = ['#3570b5', '#d48320', '#288a69', '#ad517a']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    for ax, rule, title in zip(axes, ['fixed30','selected'], ['Fixed epoch 30','Independently selected epoch']):
        ax.axvline(0, color='#4b5563', linewidth=1.2, zorder=1)
        for row, method in enumerate(methods):
            g = data[data.rule.eq(rule) & data.method.eq(method)].sort_values('fold')
            assert len(g) == 4 and set(g.fold) == {0,1,2,3}
            for fold, offset, color in zip(range(4), np.linspace(-.16,.16,4), colors):
                value = float(g[g.fold.eq(fold)].delta_f1_pp.iloc[0])
                ax.scatter(value, row+offset, s=38, color=color, label=f'Fold {fold}' if row==0 else None, zorder=3)
            mean = float(g.delta_f1_pp.mean())
            ax.scatter(mean, row, s=65, marker='D', facecolor='white', edgecolor='#151b26',
                       linewidth=1.4, label='Equal-fold mean' if row==0 else None, zorder=4)
            ax.text(9.6,row,f'{mean:+.2f}',ha='right',va='center',fontsize=10,color='#151b26')
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=15)
        ax.set_xlabel('Change in macro-F1 relative to paired CE (percentage points)',fontsize=9)
        ax.set_xlim(-7.3,10.1)
        ax.set_xticks([-6,-3,0,3,6,9])
        ax.set_yticks(range(len(methods)),labels)
        ax.set_ylim(len(methods)-.55,-.65)
        ax.grid(axis='x',alpha=.12)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(axis='y',length=0,labelsize=10)
    fig.suptitle('Fixed student: the effects vary across development folds',x=.015,ha='left',fontsize=16,fontweight='bold')
    fig.text(.015,.915,'19,258 deployment parameters | 4 fixed group folds | 1 seed | CPU float32',fontsize=10,color='#505968')
    handles, legends = axes[0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.58,.03),fontsize=9)
    fig.text(.015,.005,'Observed fold variation only. Selected scores use development labels for epoch selection; neither panel establishes seed robustness.',fontsize=9,color='#505968')
    fig.subplots_adjust(left=.29,right=.985,top=.80,bottom=.20,wspace=.16)
    fig.savefig(args.output/'fold_f1_changes.png',dpi=170,bbox_inches='tight')
    fig.savefig(args.output/'fold_f1_changes.svg',bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__': main()
