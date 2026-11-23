"""Per-channel load maps of sparse-attention runs (step 5f, 2026-11-13; the user's rule of 2026-11-13: report used/available
bandwidth per channel as a heatmap): one cell per cluster's stacked 3D channel on the mesh, two rows per point.
  top    used/available over the chip window: rows served x bytes per row / the window, divided by the channel's peak
         (the analyzer's `bus_util_pct`, peak = gbps * 100 / bus_util_pct, 57.6 GB/s per stacked channel);
  bottom used/available over the channel's own active span (first to last data of the channel): saturated or not while busy.
Both on the fixed 0..1 scale. The cell text is the used GB/s over the window and the rows (k).
Cluster id = y * N + x (model convention: cluster_{id}, x fastest).
Usage: plot_saf_channels.py --mesh 4 --out map.png "A iid=path/saf.json" "B iid=path/saf.json" ...
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    d = json.load(open(path))
    span = d['span_ns']; bpr = d['agg_gbps'] * span / d['K_total']          # bytes per row entry, as the analyzer accounts them
    n = max(e['node'] for e in d['endpoints']) + 1
    peaks = [e['gbps'] * 100 / e['bus_util_pct'] for e in d['endpoints'] if e.get('bus_util_pct', 0) > 0]
    peak = float(np.median(peaks)) if peaks else float('nan')             # available bandwidth of one channel (GB/s)
    rate = np.zeros(n); rows = np.zeros(n); active = np.zeros(n); util = np.zeros(n); util_act = np.zeros(n)
    for e in d['endpoints']:
        used = e['K_e'] * bpr / span
        rate[e['node']] = used
        rows[e['node']] = e['K_e']
        act = max(0.0, (e['done_ns'] - e['first_data_ns']) / span) if e['K_e'] else 0.0
        active[e['node']] = act
        util[e['node']] = used / peak
        util_act[e['node']] = used / peak / act if act > 0 else 0.0
    return dict(rate=rate, rows=rows, active=active, util=util, util_act=util_act, peak=peak, agg=d['agg_gbps'],
                span_us=span / 1000, n=n, bpr=bpr, req=d.get('requester_clusters') or len(d.get('requesters', [])))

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
        for i, (metric, vmax, cmap, fmt) in enumerate((('util', 100.0, 'Blues', '{:.0f} %'), ('util_act', 100.0, 'Oranges', '{:.0f} %'))):
            ax = axes[i][j]; g = grid(d[metric] * 100, N)                  # percentages (user, 2026-11-23)
            im = ax.imshow(g, cmap=cmap, vmin=0, vmax=vmax, origin='lower')
            for idx in range(N * N):
                y, x = idx // N, idx % N; v = g[y, x]
                if np.isnan(v): continue
                col = 'white' if v > 0.55 * vmax else 'black'
                txt = fmt.format(v) + (f'\n{d["rate"][idx]:.1f} GB/s\n{d["rows"][idx] / 1000:.1f}k rows' if i == 0 else f'\nactive {d["active"][idx] * 100:.0f} %\nof window')
                ax.text(x, y, txt, ha='center', va='center', fontsize=7 if N > 4 else 9, color=col)
                ax.text(x - 0.46, y + 0.42, str(idx), ha='left', va='top', fontsize=5 if N > 4 else 7, color=col, alpha=0.8)
            ax.set_xticks(range(N)); ax.set_yticks(range(N)); ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f'{label}: {d["agg"]:.0f} GB/s, window {d["span_us"]:.0f} us\n'
                             f'bandwidth used over the whole window: max {d["util"].max() * 100:.0f} %, mean {d["util"].mean() * 100:.0f} %', fontsize=9)
            else:
                ax.set_title(f'bandwidth used while the channel is active: max {d["util_act"].max() * 100:.0f} %, mean {d["util_act"][d["active"] > 0].mean() * 100:.0f} %', fontsize=9)
            if j == 0: ax.set_ylabel('y (cluster id = y*N + x)', fontsize=8)
            if i == 1: ax.set_xlabel('x', fontsize=8)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
            cb.set_label('bandwidth used / available (%), fixed 0..100', fontsize=7)
    peak = panels[0][1]['peak']
    import textwrap
    width = max(60, 52 * P)                                            # wrap the title to the figure width (two panels are narrow)
    sub = (f'{N}x{N} mesh, one cell per cluster\'s stacked channel; available = {peak:.1f} GB/s per channel. '
           f'Top: bandwidth used as a percentage of the available, averaged over the whole chip window (text: %, used GB/s, rows read). '
           f'Bottom: the same percentage averaged only over the channel\'s active span, from its first to its last access '
           f'(text: %, and that active span as a percentage of the window).')
    fig.suptitle((textwrap.fill(a.title, width) + '\n' if a.title else '') + textwrap.fill(sub, width), fontsize=10)
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print('wrote', a.out)

if __name__ == '__main__':
    main()
