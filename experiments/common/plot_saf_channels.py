#!/usr/bin/env python3
"""Per-channel load maps of sparse-attention runs (step 5f, 2026-11-13): one cell per cluster's stacked 3D channel on the
mesh, two metrics per point.
  rate    = rows served by the channel x bytes per row / the chip window (GB/s, averaged over the whole window), fixed
            colour scale 0..64 GB/s like every link-load map of this project;
  active  = (last data - first data of the channel) / the chip window: how long the channel had work.
The cell text is the rate and the rows (k). Cluster id = y * N + x (model convention: cluster_{id}, x fastest).
Usage: plot_saf_channels.py --mesh 4 --out map.png "A iid=path/saf.json" "B iid=path/saf.json" ...
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

VMAX_RATE = 64.0            # GB/s, the fixed scale of all load maps in this project

def load(path):
    d = json.load(open(path))
    span = d['span_ns']; bpr = d['agg_gbps'] * span / d['K_total']          # bytes per row entry, as the analyzer accounts them
    n = max(e['node'] for e in d['endpoints']) + 1
    rate = np.zeros(n); rows = np.zeros(n); active = np.zeros(n)
    for e in d['endpoints']:
        rate[e['node']] = e['K_e'] * bpr / span
        rows[e['node']] = e['K_e']
        active[e['node']] = max(0.0, (e['done_ns'] - e['first_data_ns']) / span) if e['K_e'] else 0.0
    return dict(rate=rate, rows=rows, active=active, agg=d['agg_gbps'], span_us=span / 1000, n=n, bpr=bpr,
                req=d.get('requester_clusters') or len(d.get('requesters', [])))

def grid(v, N):
    g = np.full((N, N), np.nan)
    for i, x in enumerate(v):
        if i < N * N: g[i // N, i % N] = x
    return g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='')
    ap.add_argument('panels', nargs='+', help='label=path/to/saf.json')
    a = ap.parse_args(); N = a.mesh
    panels = [(p.split('=', 1)[0], load(p.split('=', 1)[1])) for p in a.panels]
    P = len(panels); cell = 0.62 if N > 4 else 1.0
    fig, axes = plt.subplots(2, P, figsize=(max(3.6, N * cell + 1.2) * P, 2 * (N * cell + 1.4)), squeeze=False)
    for j, (label, d) in enumerate(panels):
        for i, (metric, vmax, cmap, fmt) in enumerate((('rate', VMAX_RATE, 'Blues', '{:.1f}'), ('active', 1.0, 'Oranges', '{:.2f}'))):
            ax = axes[i][j]; g = grid(d[metric], N)
            im = ax.imshow(g, cmap=cmap, vmin=0, vmax=vmax, origin='lower')
            for idx in range(N * N):
                y, x = idx // N, idx % N; v = g[y, x]
                if np.isnan(v): continue
                col = 'white' if v > 0.55 * vmax else 'black'
                txt = fmt.format(v) + (f'\n{d["rows"][idx] / 1000:.1f}k' if i == 0 else '')
                ax.text(x, y, txt, ha='center', va='center', fontsize=7 if N > 4 else 9, color=col)
                ax.text(x - 0.46, y + 0.42, str(idx), ha='left', va='top', fontsize=5 if N > 4 else 7, color=col, alpha=0.8)
            ax.set_xticks(range(N)); ax.set_yticks(range(N)); ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f'{label}: {d["agg"]:.0f} GB/s, window {d["span_us"]:.0f} us\n'
                             f'rate per channel over the window (max {d["rate"].max():.1f}, mean {d["rate"].mean():.1f} GB/s)', fontsize=9)
            else:
                ax.set_title(f'active fraction of the window (max {d["active"].max():.2f}, mean {d["active"].mean():.2f})', fontsize=9)
            if j == 0: ax.set_ylabel('y (cluster id = y*N + x)', fontsize=8)
            if i == 1: ax.set_xlabel('x', fontsize=8)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
            cb.set_label('GB/s (0..64 fixed)' if i == 0 else 'fraction of the window', fontsize=7)
    fig.suptitle((a.title + '\n' if a.title else '') + f'{N}x{N} mesh, one cell per cluster\'s stacked channel; top: rows x bytes / chip window; '
                 f'bottom: span of the channel\'s own activity / chip window; text: GB/s and rows (k)', fontsize=10)
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print('wrote', a.out)

if __name__ == '__main__':
    main()
