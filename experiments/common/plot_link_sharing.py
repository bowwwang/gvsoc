#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Link-sharing map for one-cluster-per-channel organizations (Experiment 3, E = 16).

Draws the 4 x 4 cluster mesh with the 16 HBM channels on the edges (same layout as the report's
noc_hw_gather.png: C0 bottom-left, C12 top-left), once for the read-request network
(cluster -> channel) and once for the read-data return network (channel -> cluster).
Each pair (reader cluster, channel) has its own colour on the cluster and the channel.
Each of the 48 directed cluster-to-cluster links is coloured by how many pairs' XY paths use it:
grey 0, green 1, yellow 2, red 3 (or more). Clusters drawn with a thick outline finished late
(> 1.2 x the fastest pair, from requesters.csv).
Usage: plot_link_sharing.py <org: A|B> <round> <point> <out.png>
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noc_cdg_check as C   # noqa: E402

EXP = Path(__file__).resolve().parents[1]
PAIRS = [(0, 0), (15, 11), (3, 15), (12, 4), (4, 1), (13, 5), (11, 10), (2, 14), (8, 2), (14, 6), (7, 9),
         (1, 13), (5, 12), (6, 8), (9, 3), (10, 7)]
LAB = [f'{e}{i}' for e in 'WNES' for i in range(4)]
SHARE_COL = {0: '#d5d9de', 1: '#2e9d57', 2: '#e8b800', 3: '#d23a2f'}


def cpos(c):
    return (c % 4 + 1, c // 4 + 1)


def hpos(n):
    e, i = divmod(n, 4)
    return [(0, i + 1), (i + 1, 5), (5, i + 1), (i + 1, 0)][e]


def pairs_for(org):
    shift = {'A': 0, 'B': 8}[org]
    return [(PAIRS[(k + shift) % 16][0], n) for k, (_, n) in enumerate(PAIRS)]   # (reader cluster, channel)


def link_loads(pairs, network):
    load = defaultdict(list)
    for c, n in pairs:
        src, dst = (cpos(c), hpos(n)) if network == 'req' else (hpos(n), cpos(c))
        for a, b in C.path(src, dst, 0):
            if b != 'eject' and a in C.ROUTERS and b in C.ROUTERS:
                load[(a, b)].append(c)
    return load


def draw(ax, pairs, network, slow, title):
    load = link_loads(pairs, network)
    cmap = plt.get_cmap('tab20')
    colour = {c: cmap(k % 20) for k, (c, _) in enumerate(sorted(pairs))}
    chan_col = {n: colour[c] for c, n in pairs}
    # links: both directions of every neighbouring router pair, offset to the right of travel
    for a in sorted(C.ROUTERS):
        for b in sorted(C.ROUTERS):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
                continue
            k = min(len(load.get((a, b), [])), 3)
            dx, dy = b[0] - a[0], b[1] - a[1]
            ox, oy = dy * 0.09, -dx * 0.09          # offset to the right of the travel direction
            ax.add_patch(FancyArrowPatch((a[0] + dx * .2 + ox, a[1] + dy * .2 + oy),
                                         (b[0] - dx * .2 + ox, b[1] - dy * .2 + oy),
                                         arrowstyle='-|>', mutation_scale=11, lw=3.2 if k else 1.6,
                                         color=SHARE_COL[k], zorder=2))
    # channel <-> edge-router attachment (not one of the 48 links)
    for n in range(16):
        h = hpos(n)
        r = next(q for q in ((h[0] + 1, h[1]), (h[0] - 1, h[1]), (h[0], h[1] + 1), (h[0], h[1] - 1)) if q in C.ROUTERS)
        ax.plot([h[0], r[0]], [h[1], r[1]], color='#b8bec6', lw=1, ls=':', zorder=1)
    for c, n in pairs:
        x, y = cpos(c)
        ax.add_patch(Circle((x, y), 0.2, facecolor=colour[c], edgecolor='k', lw=3.0 if c in slow else 0.8, zorder=3))
        ax.text(x, y, f'C{c}', ha='center', va='center', fontsize=8, zorder=4,
                color='k', fontweight='bold' if c in slow else 'normal')
    for n in range(16):
        x, y = hpos(n)
        ax.add_patch(Rectangle((x - .23, y - .15), .46, .3, facecolor=chan_col[n], edgecolor='k', lw=.8, zorder=3))
        ax.text(x, y, LAB[n], ha='center', va='center', fontsize=8, zorder=4)
    ax.set(xlim=(-.5, 5.5), ylim=(-.5, 5.5), aspect='equal', title=title)
    ax.axis('off')
    return load


def main():
    org, rnd, point, out = sys.argv[1:5]
    pairs = pairs_for(org)
    dur = {}
    with (EXP/'exp3_requester_org/requesters.csv').open() as f:
        for r in csv.DictReader(f):
            if r['round'] == rnd and r['point'] == point:
                dur[int(r['cluster'])] = float(r['dur_ns'])
    fast = min(dur.values()) if dur else 0
    slow = {c for c, d in dur.items() if d > 1.2 * fast}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.6), layout='constrained')
    stats = []
    for ax, nw, t in zip(axes, ('req', 'rsp'), ('Read-request network (cluster → channel)', 'Read-data return network (channel → cluster)')):
        load = draw(ax, pairs, nw, slow, t)
        cnt = defaultdict(int)
        for a in C.ROUTERS:
            for b in C.ROUTERS:
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                    cnt[min(len(load.get((a, b), [])), 3)] += 1
        stats.append(cnt)
    handles = [plt.Line2D([], [], color=SHARE_COL[k], lw=4, label=lab) for k, lab in
               ((0, 'no pair'), (1, '1 pair'), (2, '2 pairs'), (3, '3 pairs'))]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor='w', markeredgecolor='k', markeredgewidth=3,
                              markersize=12, label='pair finished late (> 1.2 × fastest)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False)
    name = {'A': 'A local 1:1', 'B': 'B remote 1:1 (reader = pair + 8)'}[org]
    summ = '   '.join(f"{nw}: {' / '.join(str(s[k]) for k in range(4))} links with 0 / 1 / 2 / 3 pairs"
                      for nw, s in zip(('request', 'return'), stats))
    fig.suptitle(f'{name}, E = 16, XY routing — 48 directed cluster-to-cluster links per network\n{summ}', fontsize=11)
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=150)
    print('wrote', out, summ)


if __name__ == '__main__':
    main()
