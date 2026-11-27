#!/usr/bin/env python3
"""Step 8: where the owner-pairs loss sits and the three ways out, as a schematic (user's request 2026-11-27 13:05).
Top row, one owner pair (tile 0 with channel 0, tile 1 with channel 1), the two response streams drawn from the channel to the
engine that asked: today (both streams enter a cluster through the tile's one inbound lane, router local output -> network
interface -> engine, one 512-bit beat per cycle), proposal 1 (a direct local port: the tile's own channel reaches the cluster
without the router, the lane carries the partner's stream only), proposal 2 (a second inbound lane: the router's local output
and the interface deliver two beats per cycle, each stream on its own lane and engine). Bottom: the software way (the channel
order with the two members in step) and why it drifts; numbers from the 4x4 and 8x8 measurements. Slide-sized.
Usage: plot_saf_step8_port_schematic.py out.png
"""
import sys
import textwrap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

C0, C1, RED, GREEN, GREY, INK, BOX = '#1269B0', '#F29545', '#A8322C', '#168638', '#8f8e8a', '#2b2a28', '#eeede9'
E0, E1 = '#7fa6c9', '#9ac47a'


def box(ax, x, y, w, h, text, fc=BOX, fs=6, ec=GREY, lw=0.8, ls='-', bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color, fontweight='bold' if bold else 'normal', linespacing=1.1)


def arrow(ax, a, b, color, lw=1.6, rad=0.0, ls='-', ms=9, z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}', zorder=z, shrinkA=0, shrinkB=0))


def tile(ax, x0, name, chan, engines):
    """One tile: channel on top, router, network interface, the cluster with its engine box(es). Returns key points."""
    ax.add_patch(Rectangle((x0, 0.2), 4.6, 7.3, fc='none', ec=GREY, lw=0.6, ls=(0, (2, 2))))
    ax.text(x0 + 0.15, 0.3, name, fontsize=5.5, color=GREY, va='bottom')
    cx = x0 + 2.3
    box(ax, cx - 1.4, 8.4, 2.8, 1.2, f'{chan}\n3D DRAM on the tile\n57.6 GB/s', fs=5.2)
    box(ax, cx - 0.8, 5.9, 1.6, 1.0, 'router', fs=6)
    box(ax, cx - 1.0, 4.0, 2.0, 0.9, 'network interface', fs=5.6)
    box(ax, x0 + 0.3, 0.7, 4.0, 2.6, '', fc='#f7f6f3')
    ax.text(x0 + 2.3, 0.95, 'cluster: local memory (TCDM)', ha='center', fontsize=5.2, color=INK)
    pts = {'cx': cx}
    if engines == 1:
        box(ax, cx - 1.0, 1.9, 2.0, 0.9, 'gather engine\n(one 512-bit data port)', fs=5.2, fc='white')
        pts['eng'] = [(cx, 2.8)]
    else:
        box(ax, x0 + 0.5, 1.9, 1.75, 0.9, engines[0], fs=5.0, fc='white')
        box(ax, x0 + 2.35, 1.9, 1.75, 0.9, engines[1], fs=5.0, fc='white')
        pts['eng'] = [(x0 + 1.375, 2.8), (x0 + 3.225, 2.8)]
    return pts


TITLES = {'today': 'Today, owner pairs: one inbound lane per tile',
          'local': 'Proposal 1: a direct local port',
          'lanes': 'Proposal 2: a second inbound lane'}
NOTES = {'today': 'Each engine asks both channels (its own and the partner\'s). The two response streams meet at the tile\'s inbound lane: '
                  'the router\'s local output, the network interface and the engine\'s data port, one 512-bit beat per cycle. The mesh links are at 30 %.',
         'local': 'The tile\'s own channel reaches the cluster without the router, natural in a memory-on-logic stack where the channel sits on '
                  'the cluster; the lane carries the partner\'s stream only. Cost: one 512-bit port per tile. The two streams must land on two engines.',
         'lanes': 'The router\'s local output and the interface deliver two beats per cycle, each stream on its own lane and engine. Cost: a sixth '
                  'router port and a second interface lane on 64 tiles, instead of 256 mesh links at twice the width.'}


def panel(ax, mode):
    ax.set_xlim(0, 10); ax.set_ylim(-2.4, 10); ax.axis('off')
    eng = 1 if mode == 'today' else ('engine A\nown channel', 'engine B\npartner\'s')
    t0 = tile(ax, 0.2, 'tile 0', 'channel 0', eng); t1 = tile(ax, 5.2, 'tile 1', 'channel 1', eng)
    c0, c1 = t0['cx'], t1['cx']
    arrow(ax, (c0 + 0.8, 6.55), (c1 - 0.8, 6.55), C0, lw=1.4)      # channel 0's stream to tile 1
    arrow(ax, (c1 - 0.8, 6.25), (c0 + 0.8, 6.25), C1, lw=1.4)      # channel 1's stream to tile 0
    ax.text(5.0, 6.95, 'mesh link 512-bit: 64 GB/s, carries <= 21', ha='center', fontsize=4.8, color=GREY)
    if mode == 'local':
        for cx, pts, col in ((c0, t0, C0), (c1, t1, C1)):
            arrow(ax, (cx - 1.1, 8.4), (cx - 1.5, 7.0), col, lw=1.4); arrow(ax, (cx - 1.5, 7.0), (cx - 1.5, 4.6), col, lw=1.4)
            arrow(ax, (cx - 1.5, 4.6), (pts['eng'][0][0], 2.8), col, lw=1.8)
            arrow(ax, (cx + 0.5, 8.4), (cx + 0.5, 6.9), col, lw=1.4)
        ax.text(c0 - 1.65, 5.6, 'direct\nlocal\nport', ha='right', fontsize=5, color=C0, va='center')
        ax.text(c0 + 0.65, 7.65, 'to the partner', fontsize=4.8, color=C0, va='center')
    else:
        arrow(ax, (c0 - 0.3, 8.4), (c0 - 0.3, 6.9), C0, lw=1.4); arrow(ax, (c1 + 0.3, 8.4), (c1 + 0.3, 6.9), C1, lw=1.4)
    for cx, pts, own, other in ((c0, t0, C0, C1), (c1, t1, C1, C0)):
        if mode == 'today':
            arrow(ax, (cx - 0.3, 5.9), (cx - 0.3, 4.9), own, lw=1.4); arrow(ax, (cx + 0.3, 5.9), (cx + 0.3, 4.9), other, lw=1.4)
            ax.add_patch(Rectangle((cx - 0.22, 2.85), 0.44, 1.1, fc=GREY, ec='none', alpha=0.35))
            arrow(ax, (cx - 0.11, 4.0), (cx - 0.11, 2.85), own, lw=1.6); arrow(ax, (cx + 0.11, 4.0), (cx + 0.11, 2.85), other, lw=1.6)
            ax.add_patch(Rectangle((cx - 0.5, 2.75), 1.0, 1.35, fc='none', ec=RED, lw=1.4))
            if cx == c0:
                ax.text(cx + 0.6, 3.5, 'one lane, 64 B/cycle:\ntwo 57.6 GB/s bursts,\none waits', fontsize=5.0, color=RED, va='center')
            else:
                ax.text(cx + 0.6, 3.5, 'the same\nhere', fontsize=5.0, color=RED, va='center')
        elif mode == 'local':
            arrow(ax, (cx, 5.9), (cx, 4.9), other, lw=1.4)
            arrow(ax, (cx, 4.0), (pts['eng'][1][0], 2.8), other, lw=1.6)
            if cx == c0:
                ax.text(cx + 1.1, 3.6, 'the lane carries\none stream', fontsize=5.0, color=GREEN, va='center')
        else:
            arrow(ax, (cx - 0.3, 5.9), (cx - 0.3, 4.9), own, lw=1.4); arrow(ax, (cx + 0.3, 5.9), (cx + 0.3, 4.9), other, lw=1.4)
            arrow(ax, (cx - 0.5, 4.0), (pts['eng'][0][0], 2.8), own, lw=1.6); arrow(ax, (cx + 0.5, 4.0), (pts['eng'][1][0], 2.8), other, lw=1.6)
            if cx == c0:
                ax.text(cx + 1.15, 3.6, 'two lanes,\ntwo beats per cycle', fontsize=5.0, color=GREEN, va='center')
    ax.text(0.1, 9.95, TITLES[mode], fontsize=6.8, color=INK, va='bottom', fontweight='bold')
    ax.text(0.1, -0.1, textwrap.fill(NOTES[mode], 72), fontsize=5.0, color=INK, va='top', linespacing=1.2)


def software(ax):
    """The channel order inside a pair: in step, each channel serves one engine at a time; drifted, both serve the same engine."""
    ax.set_xlim(0, 9.6); ax.set_ylim(-0.2, 4.1); ax.axis('off')
    ax.text(0.05, 4.0, 'The software way: the channel order inside a pair, and why it drifts', fontsize=6.8, color=INK, va='bottom', fontweight='bold')
    ax.text(0.05, 3.72, 'member 0 reads its own channel first and then the partner\'s, member 1 the other way round', fontsize=5.2, color=INK, va='bottom')
    X = 1.35
    for name, y in (('channel 0 serves', 2.4), ('channel 1 serves', 1.4)):
        ax.text(X - 0.1, y + 0.3, name, ha='right', va='center', fontsize=5.4, color=INK)
    def block(x0, x1, y, eng):
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.6, fc=E0 if eng == 0 else E1, ec='white', lw=0.6))
        ax.text((x0 + x1) / 2, y + 0.3, f'engine {eng}', ha='center', va='center', fontsize=5, color=INK)
    for k in range(4):                                             # in step
        block(X + k, X + k + 1, 2.4, k % 2); block(X + k, X + k + 1, 1.4, (k + 1) % 2)
    D = X + 4.4
    for k in range(4):                                             # drifted: channel 1 late by 0.45 us
        block(D + k, D + k + 1, 2.4, k % 2)
        x0 = D + 0.45 + k; block(x0, min(x0 + 1, D + 4), 1.4, (k + 1) % 2)
    for k in range(4):
        x0, x1 = D + k + 0.45, D + k + 1.0
        ax.add_patch(Rectangle((x0, 1.4), x1 - x0, 1.6, fc='none', ec=RED, lw=1.0, hatch='////', alpha=0.9))
    ax.text(X, 3.35, 'in step: each engine receives one stream at a time,\nboth channels at full rate', fontsize=5.2, color=GREEN, va='center')
    ax.text(D, 3.35, 'drifted (unequal jobs): both channels serve\none engine; its lane saturates, the other waits', fontsize=5.2, color=RED, va='center')
    ax.text(X + 4.2, 1.05, 'time (jobs of about 1 us)', ha='center', fontsize=5.0, color=GREY)
    ax.text(0.05, 0.75, textwrap.fill('Measured. 4x4, 16 requesters: the data\'s way back 232 -> 42 ns (the collisions are gone), but the two engines of a pair '
                                      'are on the same channel 29 % of the time on the uniform list and 10 % on the convoy list: uniform 607 -> 561 GB/s, convoy '
                                      '558 -> 618 (the no-groups level). 8x8, 64 requesters, 32 jobs per member: the phase is lost (same channel 46-48 % of the '
                                      'time, chance level), uniform 1842 -> 1745, convoy 1471 -> 1528. Needs a per-job coordination of the pair, or one of the two ports above.', 150),
            fontsize=5.0, color=INK, va='top', linespacing=1.2)


def numbers(ax):
    ax.axis('off')
    txt = ('Why one lane is not enough\n'
           'A descriptor is 96 rows x 256 B = 24 KiB. At the channel\'s\n'
           '57.6 GB/s one burst lasts 427 ns; two overlapping bursts need\n'
           '768 ns through a 64 GB/s lane, so the second waits up to\n'
           '~380 ns. Measured on the 4x4: the data\'s way back 39 -> 232 ns\n'
           'per row (p90 449), local and remote rows alike.\n\n'
           'Upper bound (the whole NoC at 1024 bits, too expensive to build):\n'
           '4x4 pairs 607 -> 740 GB/s; 8x8 pairs 1842 -> 2381 (uniform),\n'
           '1471 -> 1797 (convoy); channels 80 % / 76 % used while active.\n'
           'A tile that takes two streams is what that probe measured.')
    ax.text(0.0, 0.9, txt, fontsize=5.2, color=INK, va='top', ha='left', linespacing=1.3, transform=ax.transAxes)


def main():
    out = sys.argv[1]
    fig = plt.figure(figsize=(8.75, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0], left=0.01, right=0.995, top=0.945, bottom=0.01, hspace=0.12, wspace=0.05)
    for i, mode in enumerate(('today', 'local', 'lanes')):
        panel(fig.add_subplot(gs[0, i]), mode)
    software(fig.add_subplot(gs[1, 0:2])); numbers(fig.add_subplot(gs[1, 2]))
    fig.suptitle('Owner pairs: where the loss sits (the tile\'s inbound lane) and the three ways out', fontsize=8, color=INK, x=0.01, ha='left', y=0.995)
    fig.savefig(out, dpi=220); print('wrote', out)


if __name__ == '__main__':
    main()
