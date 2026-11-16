#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 5b summary: eight Spatz cores (one head each) and fp16 bookkeeping on the FPU. Left: the owner's
steady-state batch (cycles) on the 4-Spatz cluster, on it with the hardware conversions only, and on the
8-Spatz cluster, against the channel's 585 cycles per 128-row batch. Right: rows read per second with 16
requesters, dataflow A and B on both clusters. Usage: plot_saf_step5b.py [out.png]"""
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
def owners(point):
    for f in RAWS.glob(f'*/lsa/{point}/results.json'):
        return (json.loads(f.read_text())['results'][0].get('attention') or {}).get('owners')
    return None
import re
def owners_from_log(path):      # SSW_OWNER lines saved from a run that predates the records' phase fields
    out = {}
    for line in Path(path).read_text().splitlines():
        f = {k: v for k, v in re.findall(r'(\w+)=([^\s]+)', line)}
        out[f['cluster']] = f
    return out
def busiest_batch(point):
    own = owners_from_log(point) if str(point).endswith('.log') else owners(point)
    if not own: return None
    bz = max(own.values(), key=lambda o: int(o['busy'])); nb = max(int(bz.get('batches', 0)), 1)
    if 'cyc_sm' not in bz: return None
    gw = max(int(bz['cyc_gw']) - 672 * int(bz['jobs']), 0)          # without the first batch of each job (672 cycles, in the prologue)
    return {'softmax': int(bz['cyc_sm']) / nb, 'back GEMM': int(bz['cyc_back']) / nb, 'front wait': int(bz['cyc_front']) / nb,
            'gather wait': gw / nb, 'rest': (int(bz['busy']) - int(bz['cyc_pro']) - int(bz['cyc_epi'])) / nb
                    - (int(bz['cyc_sm']) + int(bz['cyc_back']) + int(bz['cyc_front']) + gw) / nb}
def val(p): return float(rows[p]['agg_gbps']) if p in rows else np.nan
fig, ax = plt.subplots(1, 2, figsize=(15, 6), layout='constrained', facecolor=SURF, gridspec_kw={'width_ratios': [1, 1.3]})
LEFT = [('4 Spatz,\nsoftware fp16', str(ROOT / 'step5_dataflow_b/phases_4spatz_software_fp16_single.log')), ('4 Spatz,\nFPU fp16', 'step5/hw16_b_single/t0'), ('8 Spatz,\nFPU fp16', 'step5/s8_b_single/t0')]
present = [(lab, busiest_batch(p)) for lab, p in LEFT]
present = [(lab, b) for lab, b in present if b]
x = np.arange(len(present)); bottom = np.zeros(len(present))
for key, col in (('softmax', ORANGE), ('back GEMM', GREEN), ('front wait', TEAL), ('gather wait', PURPLE), ('rest', GREY)):
    v = np.array([max(b[key], 0) for _, b in present])
    ax[0].bar(x, v, bottom=bottom, width=0.55, color=col, label=key)
    for i, (vv, bb) in enumerate(zip(v, bottom)):
        if vv > 60: ax[0].text(i, bb + vv / 2, f'{vv:.0f}', ha='center', va='center', fontsize=8, color='white')
    bottom += v
for i, t in enumerate(bottom): ax[0].text(i, t + 15, f'{t:.0f}', ha='center', fontsize=9, color=TXT)
ax[0].axhline(585, color=TXT2, lw=1, ls='--'); ax[0].text(len(present) - 0.55, 600, "the owner's channel: 128 rows per 585 cycles", fontsize=8, color=TXT2, ha='right')
ax[0].set(title='Busiest owner: cycles per 128-row batch after the first (one requester)', ylim=(0, 1100))
ax[0].set_xticks(x); ax[0].set_xticklabels([l for l, _ in present], fontsize=9); ax[0].legend(frameon=False, fontsize=8, loc='upper right')
GROUPS = [('iid queries', 'step4d/a128x8_3d_qiid_full/t0', 'step5/pq_b_3d_qiid_full/t0', 'step5/hw16_b_3d_qiid_full/t0', 'step5/s8_a_3d_qiid_full/t0', 'step5/s8_b_3d_qiid_full/t0'),
          ('topic convoy', 'step4d/a128x8_3d_topic_full/t0', 'step5/pq_b_3d_topic_full/t0', 'step5/hw16_b_3d_topic_full/t0', 'step5/s8_a_3d_topic_full/t0', 'step5/s8_b_3d_topic_full/t0')]
xg = np.arange(len(GROUPS)); w = 0.16
series = [('A, 4 Spatz', ORANGE, 1), ('B, 4 Spatz, software fp16', BLUE, 2), ('B, 4 Spatz, FPU fp16', TEAL, 3), ('A, 8 Spatz', '#f0a080', 4), ('B, 8 Spatz, FPU fp16', PURPLE, 5)]
for k, (lab, col, idx) in enumerate(series):
    vals = [val(g[idx]) for g in GROUPS]; off = (k - 2) * w
    ax[1].bar(xg + off, vals, width=w, color=col, label=lab)
    for i, v in enumerate(vals):
        if not np.isnan(v): ax[1].text(i + off, v + 4, f'{v:.0f}', ha='center', fontsize=7.5, color=TXT)
ax[1].set(title='Rows read per second, 16 requesters, 4x4, 3D, full attention (GB/s)', ylim=(0, 450)); ax[1].legend(frameon=False, fontsize=8, loc='upper right')
ax[1].set_xticks(xg); ax[1].set_xticklabels([g[0] for g in GROUPS], fontsize=9)
for a in ax:
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Step 5b: dataflow B pushed to its channel bound (one Spatz core per head, fp16 bookkeeping on the FPU); dataflow A unchanged', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step5_dataflow_b/stage5b_bar_4x4-3D_both_uniform-convoy_16req-eight-cores.png')
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
