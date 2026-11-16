#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 4b summary: the P0 kernel (keys-as-rows Q.K^T, four-core softmax, no transposes) against the step 4 kernel
on the same points. Panels: cycles per 128-row batch by engine (v1 | v2 per point), run time of the query set
(v1, v2, gather-only twin), rows read per second (v1, v2, twin, compute bounds).
Usage: plot_saf_step4b.py [out.png]"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
SURF, TXT, TXT2, BLUE, ORANGE, GREY, GREEN, TEAL = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#eb6834', '#b9b7b2', '#3a9d5d', '#1b9e9e'
# (label, v2 point, v1 point, gather-only twin)
PAIRS = [
    ('3D single\nrequester', 'step4b/bringup_3d_single_full/t0', 'step4/bringup_3d_single_full/t0', 'step4/3d_single_none/t0'),
    ('3D topic\nfull', 'step4b/3d_topic_full/t0', 'step4/3d_topic_full/t0', 'step2/3d_striped_rl64_kv/t0'),
    ('3D iid\nfull', 'step4b/3d_qiid_full/t0', 'step4/3d_qiid_full/t0', 'step4/3d_qiid_kv_none/t0'),
    ('2D topic\nfull', 'step4b/2d_topic_full/t0', 'step4/2d_topic_full/t0', 'step4/2d_topic_kv_none/t0'),
    ('2D iid\nfull', 'step4b/2d_qiid_full/t0', 'step4/2d_qiid_full/t0', 'step4/2d_qiid_kv_none/t0'),
    ('3D topic\nscores', 'step4b/3d_topic_scores/t0', 'step4/3d_topic_scores/t0', 'step2/3d_striped_rl64/t0'),
    ('3D iid\nscores', 'step4b/3d_qiid_scores/t0', 'step4/3d_qiid_scores/t0', 'step2/3d_striped_rl64_qiid/t0'),
    ('2D topic\nscores', 'step4b/2d_topic_scores/t0', 'step4/2d_topic_scores/t0', 'step2/2d_striped_rl64/t0'),
    ('2D iid\nscores', 'step4b/2d_qiid_scores/t0', 'step4/2d_qiid_scores/t0', 'step2/2d_striped_rl64_qiid/t0'),
]
rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
def attn(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return json.loads(f.read_text())['results'][0].get('attention')
    return None
present = [p for p in PAIRS if p[1] in rows and p[2] in rows]
x = np.arange(len(present)); labels = [p[0] for p in present]
fig, ax = plt.subplots(1, 3, figsize=(22, 6.2), layout='constrained', facecolor=SURF)
# 1. cycles per batch by engine, v1 (left bar) and v2 (right bar)
for k, (pt, off) in enumerate(((2, -0.2), (1, 0.2))):
    per = [attn(p[pt]) for p in present]
    tr = np.array([a['cycles_per_batch']['cyc_transpose'] if a else 0 for a in per])
    rm = np.array([a['cycles_per_batch']['cyc_redmule'] if a else 0 for a in per])
    ve = np.array([a['cycles_per_batch']['cyc_vector'] if a else 0 for a in per])
    ax[0].bar(x + off, tr, width=0.38, color=GREY, label='transpose engine' if k == 0 else None)
    ax[0].bar(x + off, rm, bottom=tr, width=0.38, color=GREEN, label='RedMule' if k == 0 else None)
    ax[0].bar(x + off, ve, bottom=tr + rm, width=0.38, color=ORANGE if k == 1 else TEAL, label='softmax (v2: 4 cores)' if k == 1 else 'softmax (v1: 1 core)')
    for i, t in enumerate(tr + rm + ve):
        ax[0].text(i + off, t + 25, f'{t:.0f}', ha='center', fontsize=8, color=TXT)
ax[0].axhline(512, color=TXT2, lw=1, ls='--'); ax[0].text(-0.4, 530, 'link time of one batch (32 KB at 64 B/cycle) = 512', fontsize=8, color=TXT2)
ax[0].set(title='Compute cycles per 128-row batch: v1 (left) vs v2 (right)', ylim=(0, 3300)); ax[0].legend(frameon=False, loc='upper right', ncol=2, fontsize=8)
# 2. run time of the query set
t2 = [float(rows[p[1]]['span_ns']) / 1000 for p in present]
t1 = [float(rows[p[2]]['span_ns']) / 1000 for p in present]
tg = [float(rows[p[3]]['span_ns']) / 1000 if p[3] in rows else np.nan for p in present]
for off, vals, col, lab in ((-0.27, t1, TEAL, 'v1 kernel'), (0, t2, ORANGE, 'v2 kernel (P0)'), (0.27, tg, GREY, 'gather only')):
    ax[1].bar(x + off, vals, width=0.26, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[1].text(i + off, v + 3, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
ax[1].set(title='Run time of the query set (µs)', ylim=(0, max(t1) * 1.2)); ax[1].legend(frameon=False, loc='upper right', ncol=3, fontsize=8)
# 3. throughput
g2 = [float(rows[p[1]]['agg_gbps']) for p in present]
g1 = [float(rows[p[2]]['agg_gbps']) for p in present]
gg = [float(rows[p[3]]['agg_gbps']) if p[3] in rows else np.nan for p in present]
for off, vals, col, lab in ((-0.27, g1, TEAL, 'v1 kernel'), (0, g2, ORANGE, 'v2 kernel (P0)'), (0.27, gg, GREY, 'gather only')):
    ax[2].bar(x + off, vals, width=0.26, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[2].text(i + off, v + 4, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
for cyc, lab in ((2708, 'v1 compute bound 194'), (1974, 'v2 compute bound 266')):
    b = 16 * 32768 / (cyc * 1e-9) / 1e9
    ax[2].axhline(b, color=TXT2, lw=1, ls='--'); ax[2].text(-0.45, b + 5, lab, ha='left', fontsize=8, color=TXT2)
ax[2].set(title='Rows read per second over the query set (GB/s)', ylim=(0, 500)); ax[2].legend(frameon=False, loc='upper left', ncol=1, fontsize=8)
for a in ax:
    a.set_xticks(x); a.set_xticklabels([l.replace('\n', ' ') for l in labels], fontsize=8, rotation=28, ha='right')
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 4b: the P0 kernel (K.Q^T with keys as rows, softmax on four Spatz cores, no transposes) vs the step 4 kernel; 4x4, 8 heads per KV head, fp16, round-1 traces', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step4b_kernel/stage4b_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-kernel-P0.png')
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
