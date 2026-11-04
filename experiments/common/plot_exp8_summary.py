#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""2D-vs-3D summary bars of the exp8 4x4 study, E = 16, from experiments/exp8_3d/results.csv only
(every bar from the same model build: both memories, same arbiter). Trials are averaged.
Usage: plot_exp8_summary.py [out.png]"""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parents[1]/'exp8_3d'
S1, S2, SURF, TXT, TXT2 = '#2a78d6', '#eb6834', '#fcfcfb', '#0b0b0b', '#52514e'

# label, 2D points (memory hbm), 3D points (memory mem3d)
CASES = [('A local 1:1', ['anchor/A_E16/t0', 'anchor/A_E16/t1'], ['local/A_E16_L4/t0', 'local/A_E16_L4/t1']),
         ('B remote 1:1, XY', ['anchor/B_E16/t0', 'anchor/B_E16/t1'], ['remote/B_E16_xy/t0', 'remote/B_E16_xy/t1']),
         ('B remote, YX', ['anchor/B_E16_yx/t0'], ['remote/B_E16_yx/t0', 'remote/B_E16_yx/t1']),
         ('B remote + VOQ (shared)', ['anchor/B_E16_voq_shared/t0'], ['hol/B_E16_voq_shared/t0']),
         ('C2 all-to-all, XY', ['anchor/C2_E16/t0', 'anchor/C2_E16/t1'], ['a2a/C2_E16/t0', 'a2a/C2_E16/t1']),
         ('C2, XY mirrored', ['anchor/C2_E16_xy_mirrored/t0'], ['a2a/C2_E16_xy_mirrored/t0']),
         ('C1 all-to-all', [], ['a2a/C1_E16/t0', 'a2a/C1_E16/t1']),
         ('C2 + VOQ (large)', ['anchor/C2_E16_voq_large/t0'], ['hol/C2_E16_voq_large/t0'])]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP/'summary_2d_vs_3d.png'
    rows = {r['point']: r for r in csv.DictReader(open(EXP/'results.csv'))}

    def mean(pts):
        v = [float(rows[p]['agg_gbps']) for p in pts if p in rows]
        return np.mean(v) if v else np.nan

    v2 = [mean(c[1]) for c in CASES]
    v3 = [mean(c[2]) for c in CASES]
    fig, ax = plt.subplots(figsize=(11, 5.2), layout='constrained', facecolor=SURF)
    ax.set_facecolor(SURF)
    x = np.arange(len(CASES)); w = 0.36
    b2 = ax.bar(x - w/2 - 0.01, np.nan_to_num(v2), w, color=S1, label='2D: 16 HBM2E channels on the mesh edges')
    b3 = ax.bar(x + w/2 + 0.01, np.nan_to_num(v3), w, color=S2, label='3D: one HBM2E channel stacked on every cluster')
    for rect, v in list(zip(b2, v2)) + list(zip(b3, v3)):
        if np.isnan(v):
            ax.text(rect.get_x() + rect.get_width()/2, 12, 'n/a', ha='center', va='bottom', fontsize=8, color=TXT2)
        else:
            ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + 12, f'{v:.0f}', ha='center', va='bottom', fontsize=8.5, color=TXT)
    ax.axhline(921, color='#9a9994', lw=1, ls=(0, (4, 3)))
    ax.text(len(CASES) - 0.55, 930, 'HBM peak, 16 channels: 921 GB/s', ha='right', va='bottom', fontsize=8.5, color=TXT2)
    ax.set_xticks(x, [c[0] for c in CASES], rotation=20, ha='right', fontsize=9, color=TXT)
    ax.set_ylabel('Aggregate useful read bandwidth (GB/s)', color=TXT2); ax.set_ylim(0, 1060)
    ax.set_title('Sparse gather, 4 x 4 SoftHier, E = 16 endpoints, K = 1,024 entries per endpoint, exact L32 = 4, '
                 'per-output round-robin router arbiter', fontsize=10, color=TXT, loc='left')
    ax.grid(axis='y', color='#e7e6e2', lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#c9c8c3')
    ax.tick_params(colors=TXT2)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    fig.savefig(out, dpi=160, facecolor=SURF)
    print('wrote', out)


if __name__ == '__main__':
    main()
