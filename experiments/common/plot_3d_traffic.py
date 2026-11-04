#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Side-by-side read-data return-network maps, 2D (edge HBM) vs 3D (stacked channels), from results.json
of the exp8 runs. One shared colour scale (link GB/s). Usage: plot_3d_traffic.py <out.png> <label>=<run dir> ..."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch

SURF, TXT, TXT2 = '#fcfcfb', '#0b0b0b', '#52514e'


def draw(ax, run, title, scale, nx=4, ny=4):
    res = json.load(open(run/'results.json'))
    m, r = res['workload'], res['results'][0]
    layout, rt = m['hbm_node_layout'], r['runtime_ns']
    norm, cmap = Normalize(0, scale), plt.get_cmap('YlOrRd')
    for y in range(1, ny+1):
        for x in range(1, nx+1):
            if x < nx: ax.plot([x, x+1], [y, y], color='#e1e5e8', zorder=0)
            if y < ny: ax.plot([x, x], [y, y+1], color='#e1e5e8', zorder=0)
            cid = (y-1)*nx+x-1
            ax.scatter(x, y, s=230, color='#fde9c9' if m['users'][cid]['count'] else '#e5edf3', edgecolor='#60788c', zorder=3)
            ax.text(x, y, f'C{cid}', ha='center', va='center', fontsize=7, zorder=4, color=TXT)
    for node in layout:
        x, y = node['position']
        if node.get('cluster') is not None:
            ax.scatter(x+.48, y-.48, s=60, marker='s', color='#d9eee8', edgecolor='#16867c', zorder=3)
        else:
            ax.scatter(x, y, s=250, marker='s', color='#d9eee8', edgecolor='#16867c', zorder=3)
            ax.text(x, y, node['label'], ha='center', va='center', fontsize=7, zorder=4, color=TXT)
    hot = 0
    for e in r['noc_return_edges']:
        x, y = e['from']; dx, dy = e['to']
        rate = e['bytes']/rt; hot = max(hot, rate)
        ox, oy = (-(dy-y)*.065, (dx-x)*.065)
        ax.add_patch(FancyArrowPatch((x+ox, y+oy), (dx+ox, dy+oy), arrowstyle='-|>', mutation_scale=9,
                     linewidth=1+3*rate/scale, color=cmap(norm(rate)), shrinkA=11, shrinkB=11))
    # Stacked channels: the face-to-face link from the channel into its owner tile carries every byte
    # the channel serves (loopback for the owner, the first hop of a remote read); it has no mesh hop,
    # so it is drawn here from the data matrix (payload by cluster and endpoint).
    f2f = 0
    matrix = r['cluster_hbm_bytes']
    for node in layout:
        if node.get('cluster') is None:
            continue
        rate = sum(row[node['id']] for row in matrix)/rt; f2f = max(f2f, rate)
        x, y = node['position']
        ax.add_patch(FancyArrowPatch((x+.48, y-.48), (x, y), arrowstyle='-|>', mutation_scale=9,
                     linewidth=1+3*rate/scale, color=cmap(norm(rate)), shrinkA=5, shrinkB=10, zorder=2))
    stat = f"hottest mesh link {hot:.0f} GB/s" + (f"\nface-to-face link {f2f:.0f} GB/s per channel" if f2f else '')
    ax.set(xlim=(-.7, nx+1.7), ylim=(-.7, ny+1.7), aspect='equal', xticks=[], yticks=[])
    ax.set_title(f"{title}\n{r['effective_gbps']:.0f} GB/s · {stat}", fontsize=9, color=TXT)
    for s in ax.spines.values(): s.set_visible(False)
    return norm, cmap


def main():
    out, items = Path(sys.argv[1]), [a.split('=', 1) for a in sys.argv[2:]]
    title = ('Where the gather payload travels: read-data return network, 2D (top: HBM on the edges, injection links from the nodes)\n'
             'vs 3D (bottom: one stacked channel per cluster, green tag; its face-to-face link into the owner tile carries every byte it serves)')
    if items and items[0][0] == '--title':      # optional: --title=<text> as the first item
        title = items.pop(0)[1].replace('\\n', '\n')
    scale = 64.0                                 # fixed colour scale: one 512-bit link at 1 GHz (user rule 2026-11-04)
    cols = len(items)//2
    fig, axes = plt.subplots(2, cols, figsize=(3.9*cols, 8.2), layout='constrained', facecolor=SURF)
    for ax, (label, run) in zip(axes.flat, items):
        ax.set_facecolor(SURF)
        norm, cmap = draw(ax, Path(run), label, scale)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(), shrink=.6, label='read-data link load (GB/s; mesh link capacity 64)')
    fig.suptitle(title, fontsize=10, color=TXT)
    fig.savefig(out, dpi=150, facecolor=SURF)
    print('wrote', out)


if __name__ == '__main__':
    main()
