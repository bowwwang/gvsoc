#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 4 summary: the attention arithmetic charged to the dataflow-A gather. Per point: run time of the query
set with compute vs the gather-only round-1 counterpart, the compute cycles per 128-row batch split by engine
(transpose, RedMule, vector), and the share of the measured window spent computing.
Reads experiments/sparse_attention_framework/results/results.csv and the runs' results.json.
Usage: plot_saf_step4.py [out.png]"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
SURF, TXT, TXT2, BLUE, ORANGE, GREY, GREEN = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#eb6834', '#b9b7b2', '#3a9d5d'
# (label, compute point, gather-only round-1 counterpart or None)
PAIRS = [
    ('3D single\nrequester', 'step4/bringup_3d_single_full/t0', 'step4/3d_single_none/t0'),
    ('3D topic\nqueries', 'step4/3d_topic_full/t0', 'step2/3d_striped_rl64_kv/t0'),
    ('3D iid\nqueries', 'step4/3d_qiid_full/t0', 'step4/3d_qiid_kv_none/t0'),
    ('3D topic\nscores only', 'step4/3d_topic_scores/t0', 'step2/3d_striped_rl64/t0'),
    ('3D iid\nscores only', 'step4/3d_qiid_scores/t0', 'step2/3d_striped_rl64_qiid/t0'),
    ('3D topic\n2-slot ring', 'step4/3d_topic_full_ndesc2/t0', 'step2/3d_striped_rl64_kv/t0'),
    ('3D iid\n2 queries', 'step4/3d_qiid_full_q2/t0', 'step4/3d_qiid_kv_none_q2/t0'),
    ('2D topic\nqueries', 'step4/2d_topic_full/t0', 'step4/2d_topic_kv_none/t0'),
    ('2D iid\nqueries', 'step4/2d_qiid_full/t0', 'step4/2d_qiid_kv_none/t0'),
    ('2D topic\nscores only', 'step4/2d_topic_scores/t0', 'step2/2d_striped_rl64/t0'),
    ('2D iid\nscores only', 'step4/2d_qiid_scores/t0', 'step2/2d_striped_rl64_qiid/t0'),
]
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
def attn(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return json.loads(f.read_text())['results'][0].get('attention')
    return None
present = [p for p in PAIRS if p[1] in rows]
x = np.arange(len(present)); labels = [p[0] for p in present]
col = [BLUE if l.startswith('2D') else ORANGE for l in labels]
fig, ax = plt.subplots(2, 2, figsize=(16, 11), layout='constrained', facecolor=SURF); ax = ax.ravel()
# 1. run time with compute vs gather only (us)
t_c = [float(rows[p[1]]['span_ns']) / 1000 for p in present]
t_g = [float(rows[p[2]]['span_ns']) / 1000 if p[2] and p[2] in rows else np.nan for p in present]
ax[0].bar(x - 0.18, t_c, width=0.34, color=col, label='gather + attention')
ax[0].bar(x + 0.18, t_g, width=0.34, color=GREY, label='gather only (round 1)')
for i, (a, b) in enumerate(zip(t_c, t_g)):
    ax[0].text(i - 0.18, a * 1.01, f'{a:.0f}', ha='center', fontsize=8, color=TXT)
    if not np.isnan(b): ax[0].text(i + 0.18, b * 1.01, f'{b:.0f}', ha='center', fontsize=8, color=TXT2)
ax[0].set(title='Run time of the query set (µs)', ylim=(0, np.nanmax(t_c) * 1.25)); ax[0].legend(frameon=False, loc='upper center', ncol=2)
# 2. compute cycles per batch by engine
per = [attn(p[1]) for p in present]
tr = [a['cycles_per_batch']['cyc_transpose'] if a else 0 for a in per]
rm = [a['cycles_per_batch']['cyc_redmule'] if a else 0 for a in per]
ve = [a['cycles_per_batch']['cyc_vector'] if a else 0 for a in per]
ax[1].bar(x, tr, color=GREY, label='transpose engine')
ax[1].bar(x, rm, bottom=tr, color=GREEN, label='RedMule (2 GEMMs)')
ax[1].bar(x, ve, bottom=np.array(tr) + np.array(rm), color=ORANGE, label='Spatz vector phases')
for i, t in enumerate(np.array(tr) + np.array(rm) + np.array(ve)):
    ax[1].text(i, t * 1.01, f'{t:.0f}', ha='center', fontsize=8, color=TXT)
ax[1].axhline(500, color=TXT2, lw=1, ls='--'); ax[1].text(len(present) - 0.5, 520, 'one batch gathered at 64 GB/s = 500 cycles', ha='right', fontsize=8, color=TXT2)
ax[1].set(title='Compute cycles per 128-row batch', ylim=(0, max(np.array(tr) + np.array(rm) + np.array(ve)) * 1.3)); ax[1].legend(frameon=False, loc='upper center', ncol=3)
# 3. compute share of the window and attention-stage throughput
share = [a['compute_share_of_window'] * 100 if a and a['compute_share_of_window'] is not None else 0 for a in per]
thr = [float(rows[p[1]]['agg_gbps']) for p in present]
ax[2].bar(x, share, width=0.5, color=col)
for i, s_ in enumerate(share):
    ax[2].text(i, s_ + 1, f'{s_:.0f}', ha='center', fontsize=8, color=TXT)
ax[2].set(title='Share of the measured window spent in compute (%)', ylim=(0, 110))
# 4. attention-stage throughput (rows read per second) vs the gather-only counterpart
thr_g = [float(rows[p[2]]['agg_gbps']) if p[2] and p[2] in rows else np.nan for p in present]
ax[3].bar(x - 0.18, thr, width=0.34, color=col, label='gather + attention')
ax[3].bar(x + 0.18, thr_g, width=0.34, color=GREY, label='gather only (round 1)')
for i, (a, b) in enumerate(zip(thr, thr_g)):
    ax[3].text(i - 0.18, a + 4, f'{a:.0f}', ha='center', fontsize=8, color=TXT)
    if not np.isnan(b): ax[3].text(i + 0.18, b + 4, f'{b:.0f}', ha='center', fontsize=8, color=TXT2)
ax[3].axhline(16 * 32768 / 2.708e-6 / 1e9, color=TXT2, lw=1, ls='--')
ax[3].text(len(present) - 0.5, 16 * 32768 / 2.708e-6 / 1e9 + 262, '-- 16 requesters x 128 rows per 2,708 cycles\n   = compute bound (194 GB/s)', ha='right', va='top', fontsize=8, color=TXT2)
ax[3].set(title='Rows read per second over the query set (GB/s)', ylim=(0, 500)); ax[3].legend(frameon=False, loc='upper left', ncol=1)
for a in ax:
    a.set_xticks(x); a.set_xticklabels([l.replace('\n', ' ') for l in labels], fontsize=8, rotation=28, ha='right')
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 4: attention arithmetic in the dataflow-A gather kernel (4x4, 8 query heads per KV head, d = 128, fp16; round-1 traces, top-k rows only)', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step4_compute/stage4_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-compute-charged.png')
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
