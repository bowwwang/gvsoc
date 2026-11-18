#!/usr/bin/env python3
"""8x8 scaling series: GB/s of rows read over the chip window vs requesters (1, 16, 32, 64) for dataflow A and B
(scoreboard kernel), iid and convoy, from results.csv. Missing points are left out. Slide-sized (8.75 x 4.0 in).
Usage: plot_saf_m8_series.py out.png [--prefix m8sb|m8bd] [--compare m8sb m8bd]
  --prefix  : one realisation (default m8sb = NoC preload; m8bd = backdoor preload, 2026-11-17)
  --compare : two realisations side by side (first = filled bar, second = hatched bar), e.g. NoC vs backdoor preload"""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
LABEL = {'m8sb': 'NoC preload', 'm8bd': 'backdoor preload'}
def val(prefix, df, qtag, n):
    p = f'step5/{prefix}_pf_s9_{df}_single/t0' if n == 1 else f'step5/{prefix}_s9_{df}_3d_{qtag}_r{n}/t0'
    r = rows.get(p); return float(r['agg_gbps']) if r and r.get('attn_pass') == 'True' else None
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--prefix', default='m8sb'); ap.add_argument('--compare', nargs=2)
a = ap.parse_args()
prefixes = a.compare if a.compare else [a.prefix]
NS = [1, 16, 32, 64]
series = [('A iid', 'a', 'qiid', '#9fc5e8'), ('B iid (scoreboard)', 'b', 'qiid', '#1269B0'),
          ('A convoy', 'a', 'topic', '#f6c9a0'), ('B convoy (scoreboard)', 'b', 'topic', '#F29545')]
fig = plt.figure(figsize=(8.75, 4.0)); ax = fig.add_axes([0.07, 0.2, 0.9, 0.7])
nb = len(series) * len(prefixes); w = 0.8 / nb
for i, (label, df, qtag, col) in enumerate(series):
    for j, prefix in enumerate(prefixes):
        xs, ys = [], []
        for k, n in enumerate(NS):
            if n == 1 and qtag == 'topic': continue          # the single is one query (the convoy trace): shown once per dataflow
            v = val(prefix, df, qtag, n)
            if v is None: continue
            xs.append(k - 0.4 + (i * len(prefixes) + j + 0.5) * w); ys.append(v)
        lab = label if len(prefixes) == 1 else f'{label}, {LABEL.get(prefix, prefix)}'
        b = ax.bar(xs, ys, w, color='white' if j else col, label=lab if xs else '_nolegend_', hatch='////' if j else None, edgecolor=col, linewidth=0.6)
        for r in b: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 8, f'{r.get_height():.0f}', ha='center', va='bottom', fontsize=5.5 if len(prefixes) > 1 else 6.5)
ax.set_xticks(range(len(NS))); ax.set_xticklabels(['1 requester (one query)', '16 requesters', '32 requesters', '64 requesters'], fontsize=7.5)
ax.tick_params(axis='y', labelsize=7); ax.set_ylabel('GB/s of rows read over the chip window', fontsize=8)
t = '8x8, 3D, full attention, A and B (scoreboard kernel) on the same hardware, 64-query traces'
t = ('8x8, 3D, full attention, A and B on the same hardware: two realisations, ' + ' (filled) vs '.join(LABEL.get(p, p) for p in prefixes) + ' (hatched)') if len(prefixes) > 1 else f'{t} ({LABEL.get(prefixes[0], prefixes[0])})'
ax.set_title(t, fontsize=8.5)
ax.legend(fontsize=6.5 if len(prefixes) > 1 else 7, loc='upper left', frameon=False, ncol=2)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(a.out, dpi=200); print('wrote', a.out)
