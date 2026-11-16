#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 5 summary: dataflow B (the owner of the rows computes, partials merged at the requester) against
dataflow A (the requester gathers and computes) on the fixed cluster of step 4d. Left: the window of one
query of 8,192 rows with one requester (cycles), split for B into the busiest owner, the partial returns
and the merge. Middle: rows read per second with 16 requesters, A vs B vs the gather-only twin. Right: two
queries per requester, A vs B with one and two queries in flight. Usage: plot_saf_step5.py [out.png]"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
SURF, TXT, TXT2, GREY, GREEN, ORANGE, TEAL, BLUE, PURPLE = '#fcfcfb', '#0b0b0b', '#52514e', '#b9b7b2', '#3a9d5d', '#eb6834', '#1b9e9e', '#2a78d6', '#8e6bbf'
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
def res(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return json.loads(f.read_text())['results'][0]
    return None
def val(p, k='agg_gbps'): return float(rows[p][k]) if p in rows and rows[p][k] not in ('', 'None') else np.nan
M8 = [('iid', 'step5/m8_a_3d_qiid_full/t0', 'step5/m8_b_3d_qiid_full/t0'), ('topic', 'step5/m8_a_3d_topic_full/t0', 'step5/m8_b_3d_topic_full/t0')]
m8 = [grp for grp in M8 if any(p in rows for p in grp[1:])]
npanel = 4 if m8 else 3
fig, ax = plt.subplots(1, npanel, figsize=(19 + (4.5 if m8 else 0), 6.2), layout='constrained', facecolor=SURF, gridspec_kw={'width_ratios': [1, 1.6, 1.1] + ([0.9] if m8 else [])})
# left: one query, one requester
LEFT = [('A, requester\ngathers + computes', 'step4d/a128x8_single_v3/t0'), ('B, owners compute\n(1 requester)', 'step5/b_single/t0'),
        ('B, owners compute\n(2 requesters)', 'step5/b_two/t0')]
present = [l for l in LEFT if l[1] in rows]
x = np.arange(len(present))
for i, (lab, p) in enumerate(present):
    r = res(p); span = float(rows[p]['requester_span_max_ns']) * float(r['clock_hz']) / 1e9 if r else np.nan
    owners = (r or {}).get('attention', {}).get('owners') if r else None
    if owners:
        busy = max(int(o['busy']) for o in owners.values())
        merge = max(int(o['cyc_merge']) for o in owners.values())
        rest = max(span - busy - merge, 0)
        ax[0].bar(i, busy, width=0.55, color=GREEN, label='busiest owner (gather + attention)' if i == 1 else None)
        ax[0].bar(i, rest, bottom=busy, width=0.55, color=GREY, label='query send, list pull, partial return, wait' if i == 1 else None)
        ax[0].bar(i, merge, bottom=busy + rest, width=0.55, color=PURPLE, label='merge at the requester' if i == 1 else None)
    else:
        ax[0].bar(i, span, width=0.55, color=ORANGE, label='requester window' if i == 0 else None)
    ax[0].text(i, span + 800, f'{span:,.0f}', ha='center', fontsize=9, color=TXT)
ax[0].set(title='One query of 8,192 rows: window (cycles)', ylim=(0, 70000)); ax[0].legend(frameon=False, loc='upper right', fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels([l[0] for l in present], fontsize=8)
# middle: 16 requesters, A (step 4d) vs B (step 5) vs the gather-only twin
GROUPS = [('3D iid\nfull', 'step4d/a128x8_3d_qiid_full/t0', 'step5/b_3d_qiid_full/t0', 'step4/3d_qiid_kv_none/t0'),
          ('2D iid\nfull', 'step4d/a128x8_2d_qiid_full/t0', 'step5/b_2d_qiid_full/t0', 'step4/2d_qiid_kv_none/t0'),
          ('3D topic\nfull', 'step4d/a128x8_3d_topic_full/t0', 'step5/b_3d_topic_full/t0', 'step2/3d_striped_rl64_kv/t0'),
          ('2D topic\nfull', 'step4d/a128x8_2d_topic_full/t0', 'step5/b_2d_topic_full/t0', 'step4/2d_topic_kv_none/t0'),
          ('3D iid\nscores', 'step4d/a128x8_3d_qiid_scores/t0', 'step5/b_3d_qiid_scores/t0', 'step2/3d_striped_rl64_qiid/t0'),
          ('2D iid\nscores', 'step4d/a128x8_2d_qiid_scores/t0', 'step5/b_2d_qiid_scores/t0', 'step2/2d_striped_rl64_qiid/t0'),
          ('3D topic\nscores', 'step4d/a128x8_3d_topic_scores/t0', 'step5/b_3d_topic_scores/t0', 'step2/3d_striped_rl64/t0'),
          ('2D topic\nscores', 'step4d/a128x8_2d_topic_scores/t0', 'step5/b_2d_topic_scores/t0', 'step2/2d_striped_rl64/t0')]
g = [grp for grp in GROUPS if grp[1] in rows or grp[2] in rows]
xg = np.arange(len(g)); w = 0.26
series = [('A: requester gathers + computes', ORANGE, [val(grp[1]) for grp in g]),
          ('B: owners compute, requester merges', BLUE, [val(grp[2]) for grp in g]),
          ('gather only (A, no compute)', GREY, [val(grp[3]) for grp in g])]
for k, (lab, col, vals) in enumerate(series):
    off = (k - 1) * w
    ax[1].bar(xg + off, vals, width=w, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[1].text(i + off, v + 4, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
ax[1].set(title='Rows read per second, 16 requesters (full: 1 query each, scores: 2) (GB/s)', ylim=(0, 520))
ax[1].legend(frameon=False, loc='upper right', fontsize=8); ax[1].set_xticks(xg); ax[1].set_xticklabels([grp[0] for grp in g], fontsize=8)
# right: queries in flight
Q2 = [('3D iid full', 'step5/a_3d_qiid_full_q2/t0', 'step5/b_3d_qiid_full_q2_qif1/t0', 'step5/b_3d_qiid_full_q2_qif2/t0'),
      ('3D topic full', 'step5/a_3d_topic_full_q2/t0', 'step5/b_3d_topic_full_q2_qif1/t0', 'step5/b_3d_topic_full_q2_qif2/t0')]
q = [grp for grp in Q2 if any(p in rows for p in grp[1:])]
xq = np.arange(len(q))
qs = [('A, 2 queries per requester', ORANGE, [val(grp[1]) for grp in q]), ('B, 1 query in flight', BLUE, [val(grp[2]) for grp in q]),
      ('B, 2 queries in flight', TEAL, [val(grp[3]) for grp in q])]
for k, (lab, col, vals) in enumerate(qs):
    off = (k - 1) * w
    ax[2].bar(xq + off, vals, width=w, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[2].text(i + off, v + 4, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
ax[2].set(title='Two queries per requester: queries in flight (GB/s)', ylim=(0, 520)); ax[2].legend(frameon=False, loc='upper right', fontsize=8)
ax[2].set_xticks(xq); ax[2].set_xticklabels([grp[0] for grp in q], fontsize=8)
if m8:   # 8x8: 64 clusters and 64 stacked channels, the 32 queries of the trace on 32 requesters
    xm = np.arange(len(m8))
    for k, (lab, col, vals) in enumerate([('A, 8x8', ORANGE, [val(grp[1]) for grp in m8]), ('B, 8x8', BLUE, [val(grp[2]) for grp in m8])]):
        off = (k - 0.5) * 0.3
        ax[3].bar(xm + off, vals, width=0.3, color=col, label=lab)
        for i, v in enumerate(vals):
            if not np.isnan(v): ax[3].text(i + off, v + 6, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
    ax[3].set(title='8x8: 64 clusters, 32 requesters, 3D (GB/s)'); ax[3].legend(frameon=False, loc='upper right', fontsize=8)
    ax[3].set_xticks(xm); ax[3].set_xticklabels([grp[0] + ' full' for grp in m8], fontsize=8)
for a in ax:
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 5: dataflow B (owner computes) vs dataflow A (requester gathers + computes); 4x4, fixed cluster of step 4d, GQA-8 fp16 decode, round-1 traces', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step5_dataflow_b/stage5_bar_4x4-2Dvs3D_both_uniform-convoy_16req.png')
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
