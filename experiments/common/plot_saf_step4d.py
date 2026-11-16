#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 4d summary: the compute-scaled cluster (byte-accounted RedMule model, decode-shaped 128x8 array of
1,024 MAC/cycle, v3 kernel) against the earlier kernels and arrays. Left: compute cycles per 128-row batch by
engine (single requester). Right: rows read per second with 16 requesters (3D and 2D, iid and topic queries)
against the gather-only twins. Usage: plot_saf_step4d.py [out.png]"""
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
def attn(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return json.loads(f.read_text())['results'][0].get('attention')
    return None
SINGLES = [('v1 kernel\n32x16 (row model)', 'step4/bringup_3d_single_full/t0'),
           ('P0 kernel\n32x16 (row model)', 'step4b/bringup_3d_single_full/t0'),
           ('P0 kernel\n32x16 (byte model)', 'step4d/ref32x16_single_v2/t0'),
           ('O^T form\n64x8 (row model)', 'step4c/a64x8_single_full/t0'),
           ('O^T form\n128x8 (byte model)', 'step4d/a128x8_single_v2t/t0'),
           ('v3 kernel\n128x8 (byte model)', 'step4d/a128x8_single_v3/t0')]
present = [s for s in SINGLES if s[1] in rows]
x = np.arange(len(present)); labels = [s[0] for s in present]
fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), layout='constrained', facecolor=SURF)
per = [attn(s[1]) for s in present]
tr = np.array([a['cycles_per_batch']['cyc_transpose'] if a else 0 for a in per])
rm = np.array([a['cycles_per_batch']['cyc_redmule'] if a else 0 for a in per])
ve = np.array([a['cycles_per_batch']['cyc_vector'] if a else 0 for a in per])
ax[0].bar(x, tr, width=0.55, color=GREY, label='transpose engine (exposed)')
ax[0].bar(x, rm, bottom=tr, width=0.55, color=GREEN, label='RedMule (exposed)')
ax[0].bar(x, ve, bottom=tr + rm, width=0.55, color=ORANGE, label='softmax phase (4 Spatz cores + barriers)')
for i, t in enumerate(tr + rm + ve):
    ax[0].text(i, t + 25, f'{t:.0f}', ha='center', fontsize=9, color=TXT)
    ax[0].text(i, tr[i] + rm[i] / 2, f'{rm[i]:.0f}', ha='center', va='center', fontsize=8, color='white')
ax[0].axhline(512, color=TXT2, lw=1, ls='--'); ax[0].text(-0.4, 530, 'link time of one 32 KB batch = 512 cycles', fontsize=8, color=TXT2)
ax[0].set(title='Compute cycles per 128-row batch (single requester)', ylim=(0, 3100)); ax[0].legend(frameon=False, loc='upper right', fontsize=8)
# right: 16-requester points of the final cluster vs earlier kernels and the gather twins
GROUPS = [('3D iid', 'step4/3d_qiid_full/t0', 'step4b/3d_qiid_full/t0', 'step4d/a128x8_3d_qiid_full/t0', 'step4/3d_qiid_kv_none/t0'),
          ('2D iid', 'step4/2d_qiid_full/t0', 'step4b/2d_qiid_full/t0', 'step4d/a128x8_2d_qiid_full/t0', 'step4/2d_qiid_kv_none/t0'),
          ('3D topic', 'step4/3d_topic_full/t0', 'step4b/3d_topic_full/t0', 'step4d/a128x8_3d_topic_full/t0', 'step2/3d_striped_rl64_kv/t0'),
          ('2D topic', 'step4/2d_topic_full/t0', 'step4b/2d_topic_full/t0', 'step4d/a128x8_2d_topic_full/t0', 'step4/2d_topic_kv_none/t0'),
          ('3D iid\nscores', 'step4/3d_qiid_scores/t0', 'step4b/3d_qiid_scores/t0', 'step4d/a128x8_3d_qiid_scores/t0', 'step2/3d_striped_rl64_qiid/t0'),
          ('2D iid\nscores', 'step4/2d_qiid_scores/t0', 'step4b/2d_qiid_scores/t0', 'step4d/a128x8_2d_qiid_scores/t0', 'step2/2d_striped_rl64_qiid/t0')]
g = [grp for grp in GROUPS if grp[3] in rows]
xg = np.arange(len(g))
def val(p): return float(rows[p]['agg_gbps']) if p in rows else np.nan
series = [('v1 kernel, 32x16', TEAL, [val(grp[1]) for grp in g]), ('P0 kernel, 32x16', ORANGE, [val(grp[2]) for grp in g]),
          ('v3 kernel, 128x8 (final cluster)', PURPLE, [val(grp[3]) for grp in g]), ('gather only', GREY, [val(grp[4]) for grp in g])]
w = 0.2
for k, (lab, col, vals) in enumerate(series):
    off = (k - 1.5) * w
    ax[1].bar(xg + off, vals, width=w, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[1].text(i + off, v + 4, f'{v:.0f}', ha='center', fontsize=7, color=TXT)
ax[1].set(title='Rows read per second over the query set, 16 requesters (GB/s)', ylim=(0, 500)); ax[1].legend(frameon=False, loc='upper left', fontsize=8)
ax[1].set_xticks(xg); ax[1].set_xticklabels([grp[0].replace('\n', ' ') for grp in g], fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels([l.replace('\n', ' ') for l in labels], fontsize=8, rotation=20, ha='right')
for a in ax:
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 4d: the compute-scaled cluster (decode-shaped 128x8 RedMule, byte-based TCDM accounting, v3 kernel); 4x4, GQA-8 fp16 decode, round-1 traces', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step4d_final_cluster/stage4d_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-scaled-cluster.png')
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
