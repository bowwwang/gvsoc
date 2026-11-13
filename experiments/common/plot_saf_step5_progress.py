#!/usr/bin/env python3
"""Dataflow B progression on the 4x4 3D chip, 16 requesters (GB/s of rows read over the chip window), one bar per
step, A on the same settings as reference lines. Slide-sized (8.75 x 4.0 in, 8 pt fonts) for the PULP deck.
Usage: plot_saf_step5_progress.py out.png "label=iid,convoy" ... --a "iid,convoy"
"""
import sys, argparse
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('bars', nargs='+'); ap.add_argument('--a', default='')
ap.add_argument('--title', default='Dataflow B, 4x4, 3D, 16 requesters: GB/s of rows read over the chip window')
a = ap.parse_args()
labels, iid, conv = [], [], []
for b in a.bars:
    l, v = b.split('='); x, y = v.split(','); labels.append(l); iid.append(float(x)); conv.append(float(y))
fig = plt.figure(figsize=(8.75, 4.0)); ax = fig.add_axes([0.07, 0.22, 0.9, 0.68])
w = 0.38; xs = range(len(labels))
b1 = ax.bar([x - w/2 for x in xs], iid, w, color='#1269B0', label='iid queries')
b2 = ax.bar([x + w/2 for x in xs], conv, w, color='#F29545', label='topic convoy')
for bars in (b1, b2):
    for r in bars: ax.text(r.get_x() + r.get_width()/2, r.get_height() + 4, f'{r.get_height():.0f}', ha='center', va='bottom', fontsize=7)
if a.a:
    ai, ac = [float(v) for v in a.a.split(',')]
    ax.axhline(ai, color='#1269B0', ls='--', lw=1); ax.text(len(labels) - 0.5, ai + 4, f'A iid {ai:.0f}', ha='right', fontsize=7, color='#1269B0')
    ax.axhline(ac, color='#F29545', ls='--', lw=1); ax.text(len(labels) - 0.5, ac + 4, f'A convoy {ac:.0f}', ha='right', fontsize=7, color='#F29545')
ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=7.5); ax.tick_params(axis='y', labelsize=7)
ax.set_ylabel('GB/s', fontsize=8); ax.set_title(a.title, fontsize=8.5); ax.legend(fontsize=7, loc='upper left', frameon=False)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.savefig(a.out, dpi=200); print('wrote', a.out)
