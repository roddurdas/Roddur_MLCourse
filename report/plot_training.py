"""Plot the saved Vasist training history; does not load a model or train."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
with (root/'results/vasist/runs/paper/loss.csv').open() as f:
    rows = list(csv.DictReader(f))
epoch = [int(r['epoch']) for r in rows]
fig, ax = plt.subplots(figsize=(8, 3.5))
for key, label, color in [('train_nll', 'Training', '#0072B2'), ('valid_nll', 'Validation', '#D55E00')]:
    ax.plot(epoch, [float(r[key]) for r in rows], lw=.8, label=label, color=color)
ax.axvline(929, color='.3', lw=.8, ls='--', label='Best checkpoint (929)')
ax.set(xlabel='Epoch (fixed resampled minibatches)', ylabel='Negative log density', ylim=(-1.1, 2.5))
ax.grid(alpha=.18); ax.legend(frameon=False); fig.tight_layout()
fig.savefig(root/'report/figures/vasist_training.pdf')
