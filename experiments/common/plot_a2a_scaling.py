#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""All-to-all (org CA: every cluster reads every channel) from 4x4 to 8x8, 2D edge HBM vs 3D stacked
channels, from experiments/exp7_mesh_scaling/results.csv: aggregate useful read bandwidth and DRAM
bandwidth utilisation (aggregate / (57.6 GB/s x channels)). Trials are averaged; missing points show n/a.
Usage: plot_a2a_scaling.py [out.png]"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parents[1]/'exp7_mesh_scaling'
PEAK = 57.6                                   # HBM2E-3600 channel peak, GB/s
S2D, S3D, SURF, TXT, TXT2, GRID = '#2a78d6', '#eb6834', '#fcfcfb', '#0b0b0b', '#52514e', '#e7e6e2'
CASES = [('4 × 4', 'm4', 'm4_3d'), ('8 × 8', 'm8', 'm8_3d')]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP/'a2a_scaling_2d_vs_3d.png'
    agg, ch = defaultdict(list), {}
    with (EXP/'results.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['point'].startswith('CA_'):
                agg[r['config']].append(float(r['agg_gbps'])); ch[r['config']] = int(r['channels'])
    val = {c: (np.mean(v) if v else np.nan) for c, v in agg.items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), layout='constrained', facecolor=SURF)
    x = np.arange(len(CASES)); w = 0.36
    for ax, metric, ylab, fmt in ((a1, 'agg', 'Aggregate useful read bandwidth (GB/s)', '{:.0f}'),
                                  (a2, 'util', 'DRAM bandwidth utilisation (% of 57.6 GB/s × channels)', '{:.0f}%')):
        ax.set_facecolor(SURF)
        for k, (series, col, lab) in enumerate(((1, S2D, '2D: HBM2E channels on the mesh edges'),
                                                (2, S3D, '3D: one HBM2E channel stacked on every cluster'))):
            vals, labs = [], []
            for name, c2d, c3d in CASES:
                cfg = (c2d, c3d)[series - 1]
                v = val.get(cfg, np.nan); n = ch.get(cfg)
                vals.append(v if metric == 'agg' else (v / (PEAK * n) * 100 if n else np.nan))
                labs.append(f'{n} ch' if n else '')
            pos = x + (k - 0.5) * (w + 0.02)
            bars = ax.bar(pos, np.nan_to_num(vals), w, color=col, label=lab)
            for b, v, l in zip(bars, vals, labs):
                cx = b.get_x() + b.get_width()/2
                if np.isnan(v):
                    ax.text(cx, 2, 'n/a', ha='center', va='bottom', fontsize=9, color=TXT2)
                else:
                    ax.text(cx, b.get_height() + (6 if metric == 'agg' else 0.8), fmt.format(v), ha='center', va='bottom', fontsize=10, color=TXT)
                    ax.text(cx, -(45 if metric == 'agg' else 4.5), l, ha='center', va='top', fontsize=9, color=TXT2)
        ax.set_xticks(x, [c[0] for c in CASES], fontsize=11, color=TXT)
        ax.tick_params(axis='x', length=0, pad=24)
        ax.set_ylabel(ylab, color=TXT2, fontsize=10)
        ax.set_ylim(0, (1100 if metric == 'agg' else 100))
        ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'): ax.spines[s].set_color('#c9c8c3')
        ax.tick_params(axis='y', colors=TXT2)
    a1.legend(loc='upper left', frameon=False, fontsize=9)
    fig.suptitle('All-to-all gather (every cluster reads every channel, whole 8 KiB regions), 4 × 4 to 8 × 8, '
                 'per-output round-robin arbiter; mean of trials', fontsize=10.5, color=TXT)
    fig.savefig(out, dpi=160, facecolor=SURF)
    print('wrote', out, {c: round(v, 1) for c, v in val.items()})


if __name__ == '__main__':
    main()
