#!/usr/bin/env python3
"""Striping-granularity chart (step 9, 2026-12-03): aggregate DRAM rate and activations per gathered entry against the striping
block, one line per (list, kernel): the kept kernel and the pair gather, uniform and convoy. Reads the harness's saf.json
records; the offline skew per block is printed under the x axis.
Usage: plot_saf_stripe_pair.py --mesh 8 --out chart.png "kept=VARIANT/8x8_B_{list}_seed1_r64_baseline_stripe{b}/t0" "pair gather=VARIANT/..._pair-gather_stripe{b}/t0"
"""
import argparse, json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_saf_stripe_pair import RAWS, TRACES, LISTS, LISTS4, skew

COLORS = {('uniform', 0): '#1f5fa8', ('uniform', 1): '#7fb2e5', ('convoy', 0): '#b3541e', ('convoy', 1): '#e8a877'}
STYLE = {0: '-', 1: '--'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', type=int, default=8); ap.add_argument('--requesters', type=int, default=64)
    ap.add_argument('--blocks', type=int, nargs='+', default=[16, 8, 4, 2, 1]); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='')
    ap.add_argument('sets', nargs='+')
    a = ap.parse_args()
    lists = LISTS if a.mesh == 8 else LISTS4
    sets = [(s.split('=', 1)[0], s.split('=', 1)[1]) for s in a.sets]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for tag, (lname, trace) in lists.items():
        for si, (lab, pat) in enumerate(sets):
            xs, ys, acts = [], [], []
            for b in a.blocks:
                f = RAWS / pat.format(list=tag, b=b) / 'saf.json'
                if not f.exists(): continue
                r = json.loads(f.read_text()); xs.append(b); ys.append(r['agg_gbps']); acts.append(r.get('act_per_entry', float('nan')))
            if not xs: continue
            c = COLORS[(lname, si % 2)]; ls = STYLE[si % 2]
            ax1.plot(xs, ys, ls, color=c, marker='o', ms=5, lw=2, label=f'{lname}, {lab}')
            ax2.plot(xs, acts, ls, color=c, marker='o', ms=5, lw=2, label=f'{lname}, {lab}')
            dx = 9 if lname == 'convoy' else -9                 # the two lists' labels side by side where the rates coincide
            for x, y in zip(xs, ys): ax1.annotate(f'{y:.0f}', (x, y), textcoords='offset points', xytext=(dx, 6 if si % 2 == 0 else -12), ha='center', fontsize=7, color='#333')
    sk = {lname: [skew(TRACES / trace, a.mesh * a.mesh, a.requesters, b) for b in a.blocks] for tag, (lname, trace) in lists.items()}
    for ax, yl in ((ax1, 'aggregate DRAM rate over the window (GB/s)'), (ax2, 'DRAM row activations per gathered entry')):
        ax.set_xscale('log', base=2); ax.set_xticks(a.blocks)
        ax.set_xticklabels([f'{b}\nS {sk["uniform"][i]:.2f} / {sk["convoy"][i]:.2f}' for i, b in enumerate(a.blocks)], fontsize=8)
        ax.set_xlabel('striping block (tokens per channel block); offline skew S uniform / convoy', fontsize=9)
        ax.set_ylabel(yl, fontsize=9); ax.grid(True, color='#e6e6e6', lw=0.6); ax.invert_xaxis()
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax1.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
    ax1.legend(fontsize=8, frameon=False, loc='lower left')
    fig.suptitle(a.title, fontsize=10)
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print('wrote', a.out)


if __name__ == '__main__':
    main()
