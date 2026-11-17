#!/usr/bin/env python3
"""8x8 scaling series: GB/s of rows read over the chip window vs requesters (1, 16, 32, 64) for dataflow A and B
(scoreboard kernel), iid and convoy, from results.csv (points step5/m8sb_*). Missing points are left out.
Slide-sized (8.75 x 4.0 in). Usage: plot_saf_m8_series.py out.png"""
import csv, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
def val(df, qtag, n):
    p = f'step5/m8sb_pf_s9_{df}_single/t0' if n == 1 else f'step5/m8sb_s9_{df}_3d_{qtag}_r{n}/t0'
    r = rows.get(p); return float(r['agg_gbps']) if r and r.get('attn_pass') == 'True' else None
NS = [1, 16, 32, 64]
series = [('A iid', 'a', 'qiid', '#9fc5e8'), ('B iid (scoreboard)', 'b', 'qiid', '#1269B0'),
          ('A convoy', 'a', 'topic', '#f6c9a0'), ('B convoy (scoreboard)', 'b', 'topic', '#F29545')]
fig = plt.figure(figsize=(8.75, 4.0)); ax = fig.add_axes([0.07, 0.2, 0.9, 0.7])
w = 0.2
for i, (label, df, qtag, col) in enumerate(series):
    xs, ys = [], []
    for k, n in enumerate(NS):
        v = val(df, qtag if n > 1 else 'single', n)
        if v is None: continue
        if n == 1 and qtag == 'topic': continue             # the single is one query (the convoy trace): shown once per dataflow
        xs.append(k + (i - 1.5) * w); ys.append(v)
    b = ax.bar(xs, ys, w, color=col, label=label)
    for r in b: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 8, f'{r.get_height():.0f}', ha='center', va='bottom', fontsize=6.5)
ax.set_xticks(range(len(NS))); ax.set_xticklabels(['1 requester (one query)', '16 requesters', '32 requesters', '64 requesters'], fontsize=7.5)
ax.tick_params(axis='y', labelsize=7); ax.set_ylabel('GB/s of rows read over the chip window', fontsize=8)
ax.set_title('8x8, 3D, full attention: A and B (scoreboard kernel) on the same hardware, 64-query traces', fontsize=8.5)
ax.legend(fontsize=7, loc='upper left', frameon=False, ncol=2)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(sys.argv[1], dpi=200); print('wrote', sys.argv[1])
