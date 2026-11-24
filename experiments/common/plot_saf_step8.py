#!/usr/bin/env python3
"""Step 8, lever 1: rate over the chip window vs the striping block (tokens kept together on one channel), one line per
selection shape, dataflow B with the kept step-7 stack on the 4x4 at 16 requesters; below, the per-channel load skew of
the run (busiest channel's rows / mean) and the DRAM row activations per row read (the locality cost of finer striping).
The 512-token point is the step-7 take-first run of the same shape. Slide-sized (8.75 x 4.0 in).
Usage: plot_saf_step8.py out.png [--mesh 4x4] [--print]
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
SHAPES = [('lsa-convoy', 'convoy (real trace, queries share topics)', '#A8322C'), ('lsa-iid', 'uniform (real iid trace)', '#168638'),
          ('share0.25_owners16_peak2.4', 'synthetic base (hot share 0.25)', '#9fc5e8'), ('share0.25_owners16_peak6', 'synthetic query peak 6', '#F29545')]
BLOCKS = [512, 128, 64, 16, 4]


def saf_of(point):
    hits = list(RAWS.glob(f'*/lsa/{point}/saf.json'))
    return json.load(open(hits[0])) if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--mesh', default='4x4'); ap.add_argument('--print', action='store_true')
    a = ap.parse_args()
    res = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
    rows = []
    for tag, label, col in SHAPES:
        for b in BLOCKS:
            p = f'step7/{a.mesh}_B_{tag}_seed1_r16_take-first/t0' if (b == 512 and tag != 'lsa-convoy') else f'step8/{a.mesh}_B_{tag}_seed1_r16_stripe{b}/t0'
            r = res.get(p)
            if not r or r.get('attn_pass') != 'True':
                continue
            d = saf_of(p)
            skew = util = float('nan')
            if d:
                k = np.array([e['K_e'] for e in d['endpoints']], dtype=float); skew = k.max() / k.mean()
                peaks = [e['gbps'] * 100 / e['bus_util_pct'] for e in d['endpoints'] if e.get('bus_util_pct', 0) > 0]
                util = 100 * d['agg_gbps'] / (float(np.median(peaks)) * len(d['endpoints']))
            rows.append((tag, label, col, b, float(r['agg_gbps']), float(r['span_ns']) / 1000, skew, util, float(r.get('act_per_entry') or 'nan'), float(r.get('mesh_bytes_per_useful_byte') or 'nan')))
    if a.print:
        print(f"{'shape':26s} {'block':>5s} {'GB/s':>7s} {'window':>7s} {'skew':>5s} {'chip util':>9s} {'act/row':>8s} {'mesh B/B':>8s}")
        for tag, label, col, b, g, w, skew, util, act, mesh in rows:
            print(f'{label:26s} {b:5d} {g:7.1f} {w:6.1f}us {skew:5.2f} {util:8.0f} % {act:8.3f} {mesh:8.2f}')
    fig = plt.figure(figsize=(8.75, 4.0))
    ax = fig.add_axes([0.08, 0.42, 0.9, 0.5]); ax2 = fig.add_axes([0.08, 0.12, 0.9, 0.22], sharex=ax)
    xs = {b: i for i, b in enumerate(BLOCKS)}
    for tag, label, col in SHAPES:
        pts = [(xs[b], g, skew, act) for t2, _, _, b, g, w, skew, util, act, mesh in rows if t2 == tag]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=col, ms=5, label=label)
        for x, g, skew, act in pts:
            ax.annotate(f'{g:.0f}', (x, g), textcoords='offset points', xytext=(8 if tag == 'lsa-convoy' else -8 if tag.startswith('share0.25_owners16_peak6') else 0, 5), ha='center', fontsize=6.5, color=col)
        ax2.plot([p[0] for p in pts], [p[2] for p in pts], '-o', color=col, ms=4)
    ax.set_ylabel('GB/s of rows read over the chip window', fontsize=7.5); ax.tick_params(labelsize=7); plt.setp(ax.get_xticklabels(), visible=False)
    ax.legend(fontsize=7, frameon=False, loc='lower right'); ax.set_title(f'{a.mesh}, 3D memory-on-logic, dataflow B with the step-7 stack, 16 requesters: striping granularity', fontsize=8.5)
    ax2.set_ylabel('busiest channel /\nmean (rows)', fontsize=7); ax2.tick_params(labelsize=7); ax2.axhline(1.0, color='#e7e6e2', lw=1)
    ax2.set_xticks(list(xs.values())); ax2.set_xticklabels([f'{b} tokens' for b in BLOCKS]); ax2.set_xlabel('tokens kept together on one channel (striping block)', fontsize=7.5)
    for x in (ax, ax2):
        x.spines['top'].set_visible(False); x.spines['right'].set_visible(False)
    fig.savefig(a.out, dpi=200); print('wrote', a.out, len(rows), 'points')


if __name__ == '__main__':
    main()
