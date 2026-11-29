"""Redraws documented values; does not recompute dataset statistics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                     'axes.labelsize': 9, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6), layout='constrained')
axes[0].plot([1, 3, 6, 12, 24], [.895, .587, .298, .128, .135],
             'o-', color='#245779', ms=3)
axes[0].set(xlabel='Lag (h)', ylabel='Pearson correlation',
            ylim=(0, 1), xticks=[1, 3, 6, 12, 24])
axes[1].plot([1, 2, 4, 8, 16], [.003539, .003063, .002542, .001968, .001403],
             's-', color='#9b4a1b', ms=3)
axes[1].set(xlabel='Block side length (grid points)', ylabel='Mean spatial variance',
            xticks=[1, 2, 4, 8, 16])
axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
for ax in axes:
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(ROOT / 'figuras' / 'diagnosticos.pdf')
plt.close(fig)
