#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 4c summary: RedMule array shape (32x16 today, 64x16 tall, 64x8 reshaped) with the P.V GEMM in the
O^T = V^T . P^T form (attn v2t). Left: compute cycles per 128-row batch by engine (single requester). Right: rows
read per second with 16 requesters, iid and topic queries, against the P0 kernel and the gather-only twins.
Usage: plot_saf_step4c.py [out.png]"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
SURF, TXT, TXT2, GREY, GREEN, ORANGE, TEAL, BLUE = '#fcfcfb', '#0b0b0b', '#52514e', '#b9b7b2', '#3a9d5d', '#eb6834', '#1b9e9e', '#2a78d6'
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
def attn(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return json.loads(f.read_text())['results'][0].get('attention')
    return None
# (label, single-requester point, iid point, topic point)
VARS = [('v1 kernel\n32x16', 'step4/bringup_3d_single_full/t0', 'step4/3d_qiid_full/t0', 'step4/3d_topic_full/t0'),
        ('P0 kernel\n32x16', 'step4b/bringup_3d_single_full/t0', 'step4b/3d_qiid_full/t0', 'step4b/3d_topic_full/t0'),
        ('O^T form\n32x16', 'step4c/a32x16_single_full/t0', 'step4c/a32x16_3d_qiid_full/t0', None),
        ('O^T form\n64x16 tall', 'step4c/a64x16_single_full/t0', 'step4c/a64x16_3d_qiid_full/t0', 'step4c/a64x16_3d_topic_full/t0'),
        ('O^T form\n64x8 reshaped', 'step4c/a64x8_single_full/t0', 'step4c/a64x8_3d_qiid_full/t0', 'step4c/a64x8_3d_topic_full/t0')]
present = [v for v in VARS if v[1] in rows]
x = np.arange(len(present)); labels = [v[0] for v in present]
fig, ax = plt.subplots(1, 2, figsize=(16, 6), layout='constrained', facecolor=SURF)
per = [attn(v[1]) for v in present]
tr = np.array([a['cycles_per_batch']['cyc_transpose'] if a else 0 for a in per])
rm = np.array([a['cycles_per_batch']['cyc_redmule'] if a else 0 for a in per])
ve = np.array([a['cycles_per_batch']['cyc_vector'] if a else 0 for a in per])
ax[0].bar(x, tr, width=0.55, color=GREY, label='transpose engine (not hidden)')
ax[0].bar(x, rm, bottom=tr, width=0.55, color=GREEN, label='RedMule (2 GEMMs)')
ax[0].bar(x, ve, bottom=tr + rm, width=0.55, color=ORANGE, label='softmax + barriers')
for i, t in enumerate(tr + rm + ve):
    ax[0].text(i, t + 25, f'{t:.0f}', ha='center', fontsize=9, color=TXT)
    ax[0].text(i, tr[i] + rm[i] / 2, f'{rm[i]:.0f}', ha='center', va='center', fontsize=8, color='white')
ax[0].axhline(512, color=TXT2, lw=1, ls='--'); ax[0].text(-0.4, 530, 'link time of one 32 KB batch = 512 cycles', fontsize=8, color=TXT2)
ax[0].set(title='Compute cycles per 128-row batch (single requester)', ylim=(0, 3100)); ax[0].legend(frameon=False, loc='upper right', fontsize=8)
g_iid = [float(rows[v[2]]['agg_gbps']) if v[2] in rows else np.nan for v in present]
g_top = [float(rows[v[3]]['agg_gbps']) if v[3] and v[3] in rows else np.nan for v in present]
ax[1].bar(x - 0.2, g_iid, width=0.38, color=BLUE, label='iid query topics, 16 requesters')
ax[1].bar(x + 0.2, g_top, width=0.38, color=TEAL, label='topic queries (convoy)')
for i, (a, b) in enumerate(zip(g_iid, g_top)):
    if not np.isnan(a): ax[1].text(i - 0.2, a + 4, f'{a:.0f}', ha='center', fontsize=8, color=TXT)
    if not np.isnan(b): ax[1].text(i + 0.2, b + 4, f'{b:.0f}', ha='center', fontsize=8, color=TXT)
for pt, lab in (('step4/3d_qiid_kv_none/t0', 'gather only, iid: '), ('step2/3d_striped_rl64_kv/t0', 'gather only, topic: ')):
    if pt in rows:
        g = float(rows[pt]['agg_gbps']); ax[1].axhline(g, color=TXT2, lw=1, ls=':'); ax[1].text(len(present) - 0.5, g + 4, f'{lab}{g:.0f}', ha='right', fontsize=8, color=TXT2)
ax[1].set(title='Rows read per second over the query set, 3D (GB/s)', ylim=(0, 450)); ax[1].legend(frameon=False, loc='upper left', fontsize=8)
for a in ax:
    a.set_xticks(x); a.set_xticklabels([l.replace('\n', ' ') for l in labels], fontsize=8, rotation=20, ha='right')
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 4c: RedMule array shape with both GEMMs tall (K.Q^T and O^T = V^T.P^T); 4x4, GQA-8 decode, fp16, round-1 traces', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step4c_array_shape/stage4c_bar_4x4-3D_SparseGather_uniform-convoy_16req-array-shapes.png')
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
