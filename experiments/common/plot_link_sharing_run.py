#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pair-coloured link-sharing maps for one-cluster-per-channel organizations, 2D (edge HBM) or 3D
(stacked channels), from the results.json of a sparse-sweep run (same drawing as Experiment 3's
plot_link_sharing.py, but layout- and routing-agnostic: the pairs come from the payload matrix and the
per-link pair counts from the measured request / return edge lists, so YX or mirrored routings and the
mem3d layout need no path model).

One row per run, two panels: read-request network (cluster -> channel) and read-data return network
(channel -> cluster). Each (reader cluster, channel) pair has its own colour on the cluster circle and
on the channel square (2D: squares on the edges; 3D: small squares at the tile corner, dotted
attachment to the owner tile). Directed cluster-to-cluster links are coloured by how many pairs use
them: grey 0, green 1, yellow 2, red 3 or more. Clusters with a thick outline finished late (> 1.2 x
the fastest). Usage: plot_link_sharing_run.py <out.png> <label>=<run dir> ...
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle

SHARE_COL = {0: '#d5d9de', 1: '#2e9d57', 2: '#e8b800', 3: '#d23a2f'}
SURF, TXT = '#fcfcfb', '#0b0b0b'


def load_run(run):
    res = json.load(open(Path(run)/'results.json'))
    m, r = res['workload'], res['results'][0]
    n = m['architecture']['num_cluster_x']
    k = m['users'][0]['count']                       # entries (256 B requests) per pair
    layout = {nd['id']: nd for nd in m['hbm_node_layout']}
    pairs = [(c, i) for c, row in enumerate(r['cluster_hbm_bytes']) for i, b in enumerate(row) if b]
    routers = {(x, y) for x in range(1, n + 1) for y in range(1, n + 1)}
    req, rsp = defaultdict(int), defaultdict(int)
    for e in r['noc_edges']:
        a, b = tuple(e['from']), tuple(e['to'])
        if a in routers and b in routers:
            req[(a, b)] += e['requests']
    for e in r['noc_return_edges']:
        a, b = tuple(e['from']), tuple(e['to'])
        if a in routers and b in routers:
            rsp[(a, b)] += e['bytes']
    nreq = {l: round(v / k) for l, v in req.items()}
    nrsp = {l: round(v / (k * 256)) for l, v in rsp.items()}
    cyc = {c['cluster']: c['cycles'] for c in r['clusters'] if c['count']}
    fast = min(cyc.values())
    slow = {c for c, d in cyc.items() if d > 1.2 * fast}
    return dict(n=n, layout=layout, pairs=pairs, nreq=nreq, nrsp=nrsp, slow=slow, routers=routers,
                gbps=r['effective_gbps'], memory=m.get('memory', 'hbm'), runtime=r['runtime_ns'])


def draw(ax, d, loads, title):
    n, layout, pairs = d['n'], d['layout'], d['pairs']
    cmap = plt.get_cmap('tab20')
    colour = {c: cmap(k % 20) for k, (c, _) in enumerate(sorted(pairs))}
    chan_col = {i: colour[c] for c, i in pairs}
    cnt = defaultdict(int)
    for a in sorted(d['routers']):
        for b in sorted(d['routers']):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
                continue
            k = min(loads.get((a, b), 0), 3)
            cnt[k] += 1
            dx, dy = b[0] - a[0], b[1] - a[1]
            ox, oy = dy * 0.09, -dx * 0.09
            ax.add_patch(FancyArrowPatch((a[0] + dx * .2 + ox, a[1] + dy * .2 + oy),
                                         (b[0] - dx * .2 + ox, b[1] - dy * .2 + oy),
                                         arrowstyle='-|>', mutation_scale=11, lw=3.2 if k else 1.6,
                                         color=SHARE_COL[k], zorder=2))
    for i, nd in layout.items():
        x, y = nd['position']
        if nd.get('cluster') is not None:                       # stacked channel on its tile
            ax.plot([x + .48, x], [y - .48, y], color='#b8bec6', lw=1, ls=':', zorder=1)
            ax.add_patch(Rectangle((x + .36, y - .6), .24, .24, facecolor=chan_col.get(i, '#eeeeee'),
                                   edgecolor='k', lw=.8, zorder=3))
        else:                                                    # edge channel, attached to the border router
            r = next(q for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if q in d['routers'])
            ax.plot([x, r[0]], [y, r[1]], color='#b8bec6', lw=1, ls=':', zorder=1)
            ax.add_patch(Rectangle((x - .23, y - .15), .46, .3, facecolor=chan_col.get(i, '#eeeeee'),
                                   edgecolor='k', lw=.8, zorder=3))
            ax.text(x, y, nd['label'], ha='center', va='center', fontsize=8, zorder=4)
    for c, _ in pairs:
        x, y = c % n + 1, c // n + 1
        late = c in d['slow']
        ax.add_patch(Circle((x, y), 0.2, facecolor=colour[c], edgecolor='k', lw=3.0 if late else 0.8, zorder=3))
        ax.text(x, y, f'C{c}', ha='center', va='center', fontsize=8, zorder=4, color='k',
                fontweight='bold' if late else 'normal')
    ax.set(xlim=(-.5, n + 1.5), ylim=(-.5, n + 1.5), aspect='equal')
    ax.set_title(f"{title}\n{' / '.join(str(cnt[k]) for k in range(4))} links with 0 / 1 / 2 / 3+ pairs",
                 fontsize=9.5, color=TXT)
    ax.axis('off')


def main():
    out, items = Path(sys.argv[1]), [a.split('=', 1) for a in sys.argv[2:]]
    fig, axes = plt.subplots(len(items), 2, figsize=(13, 6.3 * len(items)), layout='constrained',
                             facecolor=SURF, squeeze=False)
    for (label, run), row in zip(items, axes):
        d = load_run(run)
        head = f"{label} · {d['gbps']:.0f} GB/s"
        draw(row[0], d, d['nreq'], f'{head}\nread-request network (cluster → channel)')
        draw(row[1], d, d['nrsp'], f'{head}\nread-data return network (channel → cluster)')
    handles = [plt.Line2D([], [], color=SHARE_COL[k], lw=4, label=lab) for k, lab in
               ((0, 'no pair'), (1, '1 pair'), (2, '2 pairs'), (3, '3+ pairs'))]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor='w', markeredgecolor='k', markeredgewidth=3,
                              markersize=12, label='pair finished late (> 1.2 × fastest)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False)
    fig.suptitle('Cluster–channel pairs and how many pairs share each directed mesh link (measured routes)',
                 fontsize=11, color=TXT)
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, dpi=150, facecolor=SURF)
    print('wrote', out)


if __name__ == '__main__':
    main()
