#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C2 all-to-all as a sequence of 16 one-cluster-per-channel steps (E = 16).

C2's schedule: in step s, cluster of pair i reads the channel of pair (i + s) mod 16 (one 64-entry
block). Step 0 = local 1:1 (A), step 8 = remote 1:1 (B). For every step this draws the read-data
return network with links coloured by how many pairs use them (grey 0, green 1, yellow 2, red 3+),
for XY and YX routing, and estimates the step time if all pairs moved in lock-step:
a link shared by k pairs gives each pair 64/k GB/s, a channel delivers at most 52 GB/s.
Usage: plot_c2_steps.py <out_dir>
"""
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noc_cdg_check as C            # noqa: E402
import plot_link_sharing as L        # noqa: E402

BLOCK_KIB = 16                         # 64 entries x 256 B per pair and step
CHAN_GBPS, LINK_GBPS = 52.0, 64.0


def step_pairs(s):
    return [(L.PAIRS[(k - s) % 16][0], n) for k, (_, n) in enumerate(L.PAIRS)]


def loads(pairs, order):
    load = defaultdict(list)
    for c, n in pairs:
        for a, b in C.path(L.hpos(n), L.cpos(c), order):
            if b != 'eject' and a in C.ROUTERS and b in C.ROUTERS:
                load[(a, b)].append(c)
    return load


def step_time_ns(pairs, order):
    ld = loads(pairs, order)
    t = 0.0
    for c, n in pairs:
        k = max([len(ld[(a, b)]) for a, b in C.path(L.hpos(n), L.cpos(c), order) if (a, b) in ld] or [1])
        rate = min(CHAN_GBPS, LINK_GBPS / k)
        t = max(t, BLOCK_KIB * 1024 / rate)
    return t


def small(ax, pairs, order, title):
    ld = loads(pairs, order)
    for a in sorted(C.ROUTERS):
        for b in sorted(C.ROUTERS):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
                continue
            k = min(len(ld.get((a, b), [])), 3)
            dx, dy = b[0] - a[0], b[1] - a[1]
            ox, oy = dy * 0.1, -dx * 0.1
            ax.add_patch(FancyArrowPatch((a[0] + dx * .22 + ox, a[1] + dy * .22 + oy), (b[0] - dx * .22 + ox, b[1] - dy * .22 + oy),
                                         arrowstyle='-|>', mutation_scale=6, lw=2.2 if k else 1.0, color=L.SHARE_COL[k]))
    for r in C.ROUTERS:
        ax.add_patch(Circle(r, 0.14, facecolor='#f4f6f8', edgecolor='#556171', lw=.6))
    for n in range(16):
        x, y = L.hpos(n)
        ax.add_patch(Rectangle((x - .15, y - .1), .3, .2, facecolor='#e6ebef', edgecolor='#556171', lw=.5))
    kmax = max((len(v) for v in ld.values()), default=1)
    ax.set_title(title + f'   max {kmax}', fontsize=9, color=L.SHARE_COL[min(kmax, 3)] if kmax > 1 else '#2e9d57')
    ax.set(xlim=(-.4, 5.4), ylim=(-.4, 5.4), aspect='equal'); ax.axis('off')
    return kmax


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for order, name in ((0, 'XY'), (1, 'YX')):
        fig, axes = plt.subplots(4, 4, figsize=(13, 13.5), layout='constrained')
        for s, ax in enumerate(axes.flat):
            p = step_pairs(s)
            tag = ' (= A local)' if s == 0 else ' (= B remote)' if s == 8 else ''
            k = small(ax, p, order, f'step {s}{tag}')
            rows.append((name, s, k, step_time_ns(p, order)))
        handles = [plt.Line2D([], [], color=L.SHARE_COL[k], lw=4, label=lab) for k, lab in
                   ((0, 'no pair'), (1, '1 pair'), (2, '2 pairs'), (3, '3+ pairs'))]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
        fig.suptitle(f'C2 all-to-all = 16 one-cluster-per-channel steps, read-data return network, {name} routing\n'
                     'step s: cluster of pair i reads the channel of pair i + s; "max" = most pairs on one link', fontsize=12)
        fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
        fig.savefig(out/f'c2_steps_{name.lower()}.png', dpi=130); plt.close(fig)
    # summary
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout='constrained')
    for order, name, col in ((0, 'XY', '#2e86ab'), (1, 'YX', '#e67e22')):
        r = [x for x in rows if x[0] == name]
        axes[0].plot([x[1] for x in r], [x[2] for x in r], 'o-', color=col, label=name)
        axes[1].plot([x[1] for x in r], [x[3] for x in r], 'o-', color=col, label=f'{name}: total {sum(x[3] for x in r)/1000:.2f} µs')
    axes[0].set(xlabel='step s (shift between reader and channel)', ylabel='most pairs on one link', yticks=[1, 2, 3, 4], title='Worst link per step')
    axes[1].axhline(BLOCK_KIB * 1024 / CHAN_GBPS, color='#16867c', ls=':', label='no sharing (channel-limited)')
    axes[1].set(xlabel='step s', ylabel='ns', title='Lock-step estimate of each step\'s time (slowest pair)')
    for a in axes:
        a.set_xticks(range(16)); a.grid(alpha=.25); a.legend()
    fig.savefig(out/'c2_steps_summary.png', dpi=140); plt.close(fig)
    total = 16 * 16 * BLOCK_KIB * 1024
    for name in ('XY', 'YX'):
        r = [x for x in rows if x[0] == name]
        print(name, 'max per step', [x[2] for x in r], 'lock-step BW estimate %.0f GB/s' % (total / sum(x[3] for x in r)))


if __name__ == '__main__':
    main()
