#!/usr/bin/env python3
"""Step 8 sensitivity of the per-channel load balance to the striping block, on synthetic selection lists built in position
space (synthetic_positions.py): three panels per mesh, x = striping block, y = load skew (busiest channel's rows / mean over
the batch; 1.0 = perfectly even). Panel 1: independent queries, one line per area width (how many neighbouring positions a
query picks in one place). Panel 2: half of every query's areas come from a pool of shared areas (shared topics), one line
per pool size. Panel 3: 16 shared areas, one line per the share of a query taken from them. Top row 4x4 (16 channels, batch of 16 queries), bottom row 8x8
(64 channels, 64 queries); the real traces as black marks (uniform = filled, convoy = hollow). Evaluated offline from
the lists (seconds), no simulation. Slide-sized (8.75 x 4.0 in). Usage: plot_saf_step8_sensitivity.py out.png [--seeds 3]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'soft_hier_sdk/implementation/scripts/sparse_attention_framework'))
from synthetic_positions import make_lists, evaluate, areas_of   # noqa: E402
TRACES = ROOT / 'soft_hier_sdk/implementation/build/traces/lsa'
BLOCKS = [512, 128, 64, 16, 4]
MESHES = [('4x4: 16 channels, batch of 16 queries', 16), ('8x8: 64 channels, batch of 64 queries', 64)]
COLS = ['#1269B0', '#168638', '#F29545', '#910569', '#A8322C']


def real_marks(ax, xs, channels):
    for name, tdir, mfc in (('uniform', TRACES / 'T1024k_rl64_qrl1_s1_q64', 'black'), ('convoy', TRACES / 'T1024k_rl64_s1_q64', 'white')):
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
        ax.plot(xs, ys, 'o', color='black', mfc=mfc, ms=4, zorder=5, label=f'real trace, {name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--context', type=int, default=1048576)
    a = ap.parse_args()
    panels = [('independent queries: area width', [(f'{w} positions', dict(area_width=w)) for w in (16, 64, 256, 1024)]),
              ('half of each query from shared areas: pool size', [(f'{h} shared areas', dict(area_width=64, hot_share=0.5, hot_areas=h)) for h in (4, 16, 64, 256)]),
              ('16 shared areas: share of a query from them', [(f'share {p}', dict(area_width=64, hot_share=p, hot_areas=16)) for p in (0.0, 0.25, 0.5, 0.75)])]
    fig, axes = plt.subplots(2, 3, figsize=(8.75, 4.0), sharex=True)
    xs = list(range(len(BLOCKS)))
    for r, (mesh_label, ch) in enumerate(MESHES):
        for c, (title, lines) in enumerate(panels):
            ax = axes[r][c]
            for (label, kw), col in zip(lines, COLS):
                ys = np.zeros((a.seeds, len(BLOCKS)))
                for s in range(a.seeds):
                    sel = make_lists(np.random.default_rng(100 + s), ch, a.context, 4096, **kw)
                    ys[s] = [evaluate(sel, ch, b)[0] for b in BLOCKS]
                ax.plot(xs, ys.mean(0), '-o', color=col, ms=3, lw=1.2, label=label)
                ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.12, linewidth=0)
            if c == 0:
                real_marks(ax, xs, ch)
            ax.axhline(1.0, color='#e7e6e2', lw=1); ax.tick_params(labelsize=6.5)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            if r == 0: ax.set_title(title, fontsize=7.5)
            if c == 0: ax.set_ylabel(f'{mesh_label}\nload skew (busiest / mean)', fontsize=6.5)
            if r == 1: ax.set_xticks(xs); ax.set_xticklabels([str(b) for b in BLOCKS]); ax.set_xlabel('striping block (tokens)', fontsize=7)
            ax.legend(fontsize=5.5, frameon=False, loc='upper right')
    fig.suptitle('Striping sensitivity on synthetic position-space lists (4096 tokens per query; band = min..max over seeds)', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(a.out, dpi=200); print('wrote', a.out)


if __name__ == '__main__':
    main()
