#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 3 summary chart of the sparse-attention framework: aggregate read throughput, the busiest owner's share
of requests and of waiting time, and the request latency to the busiest owner vs the others, per variant.
Reads experiments/sparse_attention_framework/results/results.csv and step3_measure/latency_<run>.json.
Usage: plot_saf_step3.py [out.png]"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
SURF, TXT, TXT2, BLUE, ORANGE, GREY = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#eb6834', '#b9b7b2'
# (label, results.csv point, latency json stem)
VARIANTS = [   # round 1: top-k rows only (sink + window outside the benchmark), except the 'window at owner' reference
    ('3D baseline\n(topic queries)', 'step2/3d_striped_rl64/t0', '3d_striped_rl64'),
    ('3D seed 2', 'step3/3d_striped_rl64_seed2/t0', '3d_striped_rl64_seed2'),
    ('3D iid query\ntopics', 'step2/3d_striped_rl64_qiid/t0', '3d_striped_rl64_qiid'),
    ('3D iid key\ntopics', 'step2/3d_striped_rl1/t0', '3d_striped_rl1'),
    ('3D chunked', 'step2/3d_chunked_rl64/t0', '3d_chunked_rl64'),
    ('3D\nstaggered', 'step3/3d_order_staggered/t0', '3d_order_staggered'),
    ('3D 4 q /\nrequester', 'step3/3d_four_per_requester/t0', '3d_four_per_requester'),
    ('3D window\nat owner (ref.)', 'step3/3d_window_owner/t0', '3d_window_owner'),
    ('2D\nbaseline', 'step2/2d_striped_rl64/t0', '2d_striped_rl64'),
    ('2D iid query\ntopics', 'step2/2d_striped_rl64_qiid/t0', '2d_striped_rl64_qiid'),
    ('2D iid key\ntopics', 'step2/2d_striped_rl1/t0', '2d_striped_rl1'),
]

rows = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
LATENCY_FILES = {
    "2d_single_requester": "stage3_latency_4x4-2D_SparseGather_single_striped.json",
    "2d_striped_rl1": "stage3_latency_4x4-2D_SparseGather_iidkeys_striped.json",
    "2d_striped_rl64": "stage3_latency_4x4-2D_SparseGather_convoy_striped.json",
    "2d_striped_rl64_qiid": "stage3_latency_4x4-2D_SparseGather_uniform_striped.json",
    "3d_chunked_rl64": "stage3_latency_4x4-3D_SparseGather_convoy_chunked.json",
    "3d_four_per_requester": "stage3_latency_4x4-3D_SparseGather_convoy_striped-4queries-per-requester.json",
    "3d_order_staggered": "stage3_latency_4x4-3D_SparseGather_convoy_striped-staggered-start.json",
    "3d_single_requester": "stage3_latency_4x4-3D_SparseGather_single_striped.json",
    "3d_striped_rl1": "stage3_latency_4x4-3D_SparseGather_iidkeys_striped.json",
    "3d_striped_rl64": "stage3_latency_4x4-3D_SparseGather_convoy_striped.json",
    "3d_striped_rl64_kv": "stage3_latency_4x4-3D_SparseGather_convoy_striped-kv-rows.json",
    "3d_striped_rl64_qiid": "stage3_latency_4x4-3D_SparseGather_uniform_striped.json",
    "3d_striped_rl64_seed2": "stage3_latency_4x4-3D_SparseGather_convoy_striped-seed2.json",
    "3d_window_owner": "stage3_latency_4x4-3D_SparseGather_convoy_striped-window-at-owner.json"
}
lat = {}
for _, _, stem in VARIANTS:
    f = ROOT / 'step3_measure' / LATENCY_FILES.get(stem, f'latency_{stem}.json')   # files renamed to the NAMING.md convention on 2026-11-16
    if f.exists():
        lat[stem] = json.loads(f.read_text())
present = [v for v in VARIANTS if v[1] in rows]
labels = [v[0] for v in present]
x = np.arange(len(present))
col = [BLUE if v[0].startswith('2D') else ORANGE for v in present]

fig, ax = plt.subplots(1, 3, figsize=(20, 5.8), layout='constrained', facecolor=SURF)
agg = [float(rows[v[1]]['agg_gbps']) for v in present]
bound = [float(rows[v[1]]['static_bound_gbps']) for v in present]
ax[0].bar(x, agg, color=col, width=0.6)
ax[0].scatter(x, bound, marker='_', s=600, color=TXT, label='static link bound', zorder=3)
for i, a in enumerate(agg):
    ax[0].text(i, a + 8, f'{a:.0f}', ha='center', fontsize=9, color=TXT)
ax[0].set(title='Aggregate DRAM read throughput (GB/s)', ylim=(0, max(bound) * 1.2)); ax[0].legend(frameon=False, loc='upper center')

hs = [lat[v[2]]['hot_share_bursts'] * 100 if v[2] in lat else np.nan for v in present]
hl = [lat[v[2]]['hot_share_latency_sum'] * 100 if v[2] in lat else np.nan for v in present]
ax[1].bar(x - 0.18, hs, width=0.34, color=GREY, label='share of requests')
ax[1].bar(x + 0.18, hl, width=0.34, color=col, label='share of waiting time')
for i, (a, b) in enumerate(zip(hs, hl)):
    if not np.isnan(a):
        ax[1].text(i - 0.18, a + 1, f'{a:.0f}', ha='center', fontsize=8, color=TXT2)
        ax[1].text(i + 0.18, b + 1, f'{b:.0f}', ha='center', fontsize=8, color=TXT)
ax[1].set(title="Busiest owner channel: share of requests vs of waiting time (%)", ylim=(0, np.nanmax(hl) * 1.3))
ax[1].legend(frameon=False, ncol=2, loc='upper center')

hm = [lat[v[2]]['hot_lat_mean'] / 1000 if v[2] in lat else np.nan for v in present]
om = [lat[v[2]]['others_lat_mean'] / 1000 if v[2] in lat else np.nan for v in present]
ax[2].bar(x - 0.18, hm, width=0.34, color=col, label='to the busiest owner')
ax[2].bar(x + 0.18, om, width=0.34, color=GREY, label='to the other owners')
for i, (a, b) in enumerate(zip(hm, om)):
    if not np.isnan(a):
        ax[2].text(i - 0.18, a + 0.1, f'{a:.1f}', ha='center', fontsize=8, color=TXT)
        ax[2].text(i + 0.18, b + 0.1, f'{b:.1f}', ha='center', fontsize=8, color=TXT2)
ax[2].set(title='Mean request latency (µs)', ylim=(0, np.nanmax(hm) * 1.3)); ax[2].legend(frameon=False, ncol=2, loc='upper center')
for a in ax:
    a.set_xticks(x); a.set_xticklabels([l.replace('\n', ' ') for l in labels], fontsize=8, rotation=28, ha='right')
    a.set_facecolor(SURF); a.grid(axis='y', color='#e7e6e2'); a.set_axisbelow(True)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
fig.suptitle('Round 1 (top-k rows only): 4x4, 1 M-token traces, 32 queries over 16 requesters, lists sorted by position; busiest owner = channel with the most requests', fontsize=11, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step3_measure/stage3_bar_4x4-2Dvs3D_SparseGather_all_summary.png')
fig.savefig(out, dpi=140, facecolor=SURF); print('wrote', out)
