#!/usr/bin/env python3
"""Step 8 sensitivity of the per-channel load balance to the striping block, on synthetic batches with one parameter
(synthetic_positions.py, agreed 2026-11-25): the popularity exponent s of the groups of neighbouring positions that the
queries of a batch share (s = 0: independent queries; larger s: a few groups attract every query). Group widths follow
the real uniform trace's histogram; the candidate pool scales with the batch (15k groups for 16 queries, 30k for 64) so
that s = 0 matches the real uniform trace. Left column: load skew (busiest channel's rows over the mean, 1.0 = even) vs
the striping block, one line per s, band = min..max over seeds, the real traces as black marks (uniform filled, convoy
hollow). Right column: the measurable face of s, the distinct fraction of the batch (distinct entries / selected entries),
with the two real traces as dashed lines. Top row 4x4 (16 channels, batch of 16), bottom row 8x8 (64, 64). Evaluated
offline from the lists (minutes), no simulation. Slide-sized. Usage: plot_saf_step8_sensitivity.py out.png [--seeds 3]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'soft_hier_sdk/implementation/scripts/sparse_attention_framework'))
from synthetic_positions import make_batch, evaluate, groups_of, sharing   # noqa: E402
TRACES = ROOT / 'soft_hier_sdk/implementation/build/traces/lsa'
BLOCKS = [512, 128, 64, 16, 4]
MESHES = [('4x4: 16 channels, batch of 16 queries', 16, 15000), ('8x8: 64 channels, batch of 64 queries', 64, 30000)]
S_VALUES = [0.0, 0.6, 1.1, 1.6, 2.2]
COLS = ['#1269B0', '#168638', '#F29545', '#910569', '#A8322C']


def real(channels):
    out = {}
    for name, tdir in (('uniform', TRACES / 'T1024k_rl64_qrl1_s1_q64'), ('convoy', TRACES / 'T1024k_rl64_s1_q64')):
        m = json.loads((tdir / 'manifest.json').read_text()); sel, lengths = np.load(tdir / 'selected.npy'), np.load(tdir / 'lengths.npy')
        context, window, sink = m['world']['context'], m['lsa']['window'], m['lsa']['sink']
        rows = []
        for t in range(channels):
            pos = sel[t, :int(lengths[t])]; pos = pos[pos >= 0].astype(np.int64); position = context + t
            rows.append(pos[~((pos >= position + 1 - window) | (pos < sink))])
        ys = []
        for b in BLOCKS:
            tot = np.zeros(channels)
            for pos in rows: tot += np.bincount((pos // b) % channels, minlength=channels)
            ys.append(tot.max() / tot.mean())
        allpos = np.concatenate(rows); _, cnt = np.unique(allpos, return_counts=True)
        out[name] = (ys, len(cnt) / len(allpos))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--context', type=int, default=1048576)
    a = ap.parse_args()
    w, fill = groups_of(TRACES / 'T1024k_rl64_qrl1_s1_q64'); hist = np.bincount(w)[1:].astype(float); hist /= hist.sum()
    fig, axes = plt.subplots(2, 2, figsize=(8.75, 4.0), gridspec_kw={'width_ratios': [1.6, 1]})
    xs = list(range(len(BLOCKS)))
    for r, (mesh_label, ch, pool) in enumerate(MESHES):
        ax, ax2 = axes[r]
        rr = real(ch)
        distinct = {}
        for s, col in zip(S_VALUES, COLS):
            ys = np.zeros((a.seeds, len(BLOCKS))); ds = []
            for k in range(a.seeds):
                sel = make_batch(np.random.default_rng(100 + k), ch, a.context, 4096, s, pool, 64, hist, fill)
                ys[k] = [evaluate(sel, ch, b)[0] for b in BLOCKS]; ds.append(sharing(sel)[0])
            ax.plot(xs, ys.mean(0), '-o', color=col, ms=3, lw=1.2, label=f'popularity s = {s}')
            ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.12, linewidth=0)
            distinct[s] = (np.mean(ds), np.min(ds), np.max(ds))
        for name, mfc in (('uniform', 'black'), ('convoy', 'white')):
            ax.plot(xs, rr[name][0], 'o', color='black', mfc=mfc, ms=4, zorder=5, label=f'real trace, {name}')
        ax.axhline(1.0, color='#e7e6e2', lw=1); ax.tick_params(labelsize=6.5)
        ax.set_ylabel(f'{mesh_label}\nload skew (busiest / mean)', fontsize=6.5)
        ax.set_xticks(xs); ax.set_xticklabels([str(b) for b in BLOCKS]); ax.legend(fontsize=5.5, frameon=False, loc='upper right')
        if r == 1: ax.set_xlabel('striping block (tokens)', fontsize=7)
        sv = list(distinct); ax2.plot(sv, [distinct[s][0] for s in sv], '-o', color='#52514e', ms=3, lw=1.2)
        ax2.fill_between(sv, [distinct[s][1] for s in sv], [distinct[s][2] for s in sv], color='#52514e', alpha=0.12, linewidth=0)
        for name, ls in (('uniform', '--'), ('convoy', ':')):
            ax2.axhline(rr[name][1], color='black', ls=ls, lw=1); ax2.text(sv[-1], rr[name][1] + 0.02, f'real {name}', ha='right', fontsize=6, color='black')
        ax2.set_ylim(0, 1.05); ax2.tick_params(labelsize=6.5); ax2.set_ylabel('distinct entries /\nselected entries', fontsize=6.5)
        if r == 1: ax2.set_xlabel('popularity exponent s', fontsize=7)
        for x in (ax, ax2): x.spines['top'].set_visible(False); x.spines['right'].set_visible(False)
    fig.suptitle('Striping sensitivity on one-parameter synthetic batches (real group widths; band = min..max over seeds)', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(a.out, dpi=200); print('wrote', a.out)


if __name__ == '__main__':
    main()
