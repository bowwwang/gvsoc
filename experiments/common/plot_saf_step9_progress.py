#!/usr/bin/env python3
"""Step 9, the week of 2026-11-30: the loaded 8x8 point (64 requesters, 16-token blocks unless noted) through the week's changes,
uniform and convoy lists side by side, rate over the chip window. Bars: the kept kernel at the start of the week (no cluster
grouping), + the job FIFO (unit 1), + the command templates (unit 2), + 8-token striping; hatched references: the best step-8
point with owner pairs and 64-flit router FIFOs, and the upper bound with the whole NoC at 1024 bits (pairs). Slide-sized.
Usage: plot_saf_step9_progress.py out.png
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEPS = [('kept kernel\n(start of the week)', 1606, 1393), ('+ job FIFO\n(unit 1)', 1755, 1521), ('+ command templates\n(unit 2)', 1835, 1531),
         ('+ 8-token striping', 1844, 1830)]
REFS = [('step 8 best: owner pairs\n+ 64-flit router FIFOs', 2037, 1565), ('upper bound: whole NoC\nat 1024 bits (pairs)', 2381, 1797)]
COL = {'uniform': '#1269B0', 'convoy': '#A8322C'}


def main():
    out = sys.argv[1]
    fig, ax = plt.subplots(figsize=(8.75, 4.0))
    labels = [s[0] for s in STEPS] + [r[0] for r in REFS]
    xs = list(range(len(labels))); w = 0.36
    for k, (name, col) in enumerate((('uniform', COL['uniform']), ('convoy', COL['convoy']))):
        vals = [s[1 + k] for s in STEPS] + [r[1 + k] for r in REFS]
        for i, v in enumerate(vals):
            ref = i >= len(STEPS)
            ax.bar(i + (k - 0.5) * w, v, w, color=col, alpha=0.45 if ref else 0.95, hatch='//' if ref else None, edgecolor='white', linewidth=0.6, label=name if i == 0 else None)
            ax.text(i + (k - 0.5) * w, v + 20, f'{v}', ha='center', va='bottom', fontsize=6.5, color='#2b2a28')
    ax.axhline(3686, color='#8f8e8a', lw=0.8, ls=':'); ax.text(len(labels) - 0.5, 3700, '64 channels x 57.6 GB/s', ha='right', va='bottom', fontsize=6, color='#8f8e8a')
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylabel('GB/s of rows read over the chip window', fontsize=7.5); ax.tick_params(axis='y', labelsize=7)
    ax.set_ylim(0, 3900); ax.legend(fontsize=7, frameon=False, loc='upper left')
    ax.set_title('8x8, 64 requesters, no cluster grouping: the week of 2026-11-30 on the loaded chip (hatched: references with owner pairs)', fontsize=8)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=200); print('wrote', out)


if __name__ == '__main__':
    main()
