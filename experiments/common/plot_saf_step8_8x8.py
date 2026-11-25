#!/usr/bin/env python3
"""Step 8 on the 8x8: rate over the chip window vs the striping block (tokens kept together on one channel) at 16, 32 and
64 requesters, dataflow B with the five step-7 changes, the real uniform (iid) and convoy lists; below, the busiest channel's
bandwidth used as a percentage of its available (the balance the striping buys). Slide-sized (8.75 x 4.0 in).
Usage: plot_saf_step8_8x8.py out.png [--print]
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
LISTS = [('lsa-iid', 'uniform (real iid trace)'), ('lsa-convoy', 'convoy (real trace, queries share topics)')]
REQS = [(64, '#1269B0'), (32, '#F29545'), (16, '#168638')]
BLOCKS = [512, 64, 16]


def busiest(point):
    hits = list(RAWS.glob(f'*/lsa/{point}/saf.json'))
    if not hits:
        return float('nan')
    d = json.load(open(hits[0])); span = d['span_ns']; bpr = d['agg_gbps'] * span / d['K_total']
    peaks = [e['gbps'] * 100 / e['bus_util_pct'] for e in d['endpoints'] if e.get('bus_util_pct', 0) > 0]; peak = float(np.median(peaks))
    k = np.array([e['K_e'] for e in d['endpoints']], float)
    return 100 * (k * bpr / span).max() / peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--print', action='store_true')
    a = ap.parse_args()
    res = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
    fig = plt.figure(figsize=(8.75, 4.0))
    xs = {b: i for i, b in enumerate(BLOCKS)}
    for col_i, (tag, label) in enumerate(LISTS):
        ax = fig.add_axes([0.08 + 0.48 * col_i, 0.42, 0.40, 0.46]); ax2 = fig.add_axes([0.08 + 0.48 * col_i, 0.12, 0.40, 0.22], sharex=ax)
        for nreq, col in REQS:
            pts = []
            for b in BLOCKS:
                p = f'step8/8x8_B_{tag}_seed1_r{nreq}_stripe{b}/t0'; r = res.get(p)
                if not r or r.get('attn_pass') != 'True':
                    continue
                pts.append((xs[b], float(r['agg_gbps']), busiest(p)))
                if a.print:
                    print(f'{label[:8]} r{nreq} block {b}: {float(r["agg_gbps"]):.1f} GB/s, busiest channel {pts[-1][2]:.0f} %')
            ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=col, ms=5, label=f'{nreq} requesters')
            for x, g, _ in pts:
                others = [float(res[f'step8/8x8_B_{tag}_seed1_r{n2}_stripe{BLOCKS[x]}/t0']['agg_gbps']) for n2, _c in REQS if n2 != nreq and f'step8/8x8_B_{tag}_seed1_r{n2}_stripe{BLOCKS[x]}/t0' in res]
                below = any(0 < o - g < 90 for o in others)                       # a close label above: put this one below the point
                ax.annotate(f'{g:.0f}', (x, g), textcoords='offset points', xytext=(0, -11 if below else 6), ha='center', fontsize=6.5, color=col)
            ax2.plot([p[0] for p in pts], [p[2] for p in pts], '-o', color=col, ms=4)
        ax.set_ylim(500, 1550); ax.set_title(label, fontsize=8); ax.tick_params(labelsize=7); plt.setp(ax.get_xticklabels(), visible=False)
        if col_i == 0:
            ax.set_ylabel('GB/s of rows read over the chip window', fontsize=7.5); ax2.set_ylabel('busiest channel,\n% of its bandwidth', fontsize=7)
        ax.legend(fontsize=7, frameon=False, loc='lower left' if col_i == 0 else 'upper left')
        ax2.set_ylim(0, 100); ax2.tick_params(labelsize=7)
        ax2.set_xticks(list(xs.values())); ax2.set_xticklabels([f'{b} tokens' for b in BLOCKS]); ax2.set_xlabel('tokens kept together on one channel (striping block)', fontsize=7.5)
        for x in (ax, ax2):
            x.spines['top'].set_visible(False); x.spines['right'].set_visible(False)
    fig.suptitle('8x8, 3D memory-on-logic, dataflow B with the five step-7 changes: striping block at 16 / 32 / 64 requesters', fontsize=8.5)
    fig.savefig(a.out, dpi=200); print('wrote', a.out)


if __name__ == '__main__':
    main()
