#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Schematic of the two flows through router (1,1) in the 2D local 1:1 run (W0 -> C0 ejected locally,
S0 -> C5 transiting east then north), and the router crossbar that switches them without conflict."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

SURF, TXT, TXT2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#c9c8c3'
RED, BLUE, AQUA, GREY = '#e34948', '#2a78d6', '#1baf7a', '#b9b8b3'


def box(ax, x, y, w, h, text, fc='#ffffff', ec='#60788c', fs=8.5, lw=1.0, r=0.08, color=TXT, zorder=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=zorder))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, color=color, zorder=zorder+1)


def arrow(ax, p, q, color, lw=2.2, ls='-', mut=12, z=5, shrink=0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=mut, lw=lw, color=color, ls=ls,
                                 shrinkA=shrink, shrinkB=shrink, zorder=z))


def tile(ax, x, y, label, rlabel):
    """One mesh tile: cluster + NI on top of the router; returns router centre and NI attach point."""
    box(ax, x, y, 3.0, 2.6, '', fc='#f4f6f8', ec=GRID, r=0.15, zorder=1)
    box(ax, x + 0.25, y + 1.55, 1.5, 0.85, label, fc='#fde9c9', ec='#60788c', fs=10)
    box(ax, x + 1.95, y + 1.55, 0.8, 0.85, 'NI', fc='#e5edf3', ec='#60788c', fs=9)
    box(ax, x + 1.95, y + 0.25, 0.8, 0.85, rlabel, fc='#ffffff', ec='#0b0b0b', fs=9, lw=1.4)
    ax.plot([x + 1.75, x + 1.95], [y + 1.975, y + 1.975], color='#60788c', lw=1, zorder=2)        # cluster <-> NI
    ax.plot([x + 2.35, x + 2.35], [y + 1.1, y + 1.55], color='#60788c', lw=1, zorder=2)           # NI <-> router (local port)
    return (x + 2.35, y + 0.675), (x + 2.35, y + 1.1)


def mesh_panel(ax):
    ax.set(xlim=(-3.4, 8.2), ylim=(-3.2, 7.4), aspect='equal', xticks=[], yticks=[])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_facecolor(SURF)
    R, L = {}, {}
    for (gx, gy), lab in {(0, 0): ('C0', 'R(1,1)'), (1, 0): ('C1', 'R(2,1)'), (0, 1): ('C4', 'R(1,2)'), (1, 1): ('C5', 'R(2,2)')}.items():
        R[gx, gy], L[gx, gy] = tile(ax, gx * 4.2, gy * 3.9, *lab)
    # inter-router links: three physical networks drawn as a bundle (wide = thick, req/rsp = thin)
    def bundle(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        for off, lw, c in ((-0.14, 1.0, GRID), (0.0, 2.6, '#9fb0bd'), (0.14, 1.0, GRID)):
            ox, oy = (-dy * off / max(abs(dx) + abs(dy), 1e-9), dx * off / max(abs(dx) + abs(dy), 1e-9))
            ax.plot([p[0] + ox, q[0] + ox], [p[1] + oy, q[1] + oy], color=c, lw=lw, zorder=2, solid_capstyle='butt')
    bundle((R[0, 0][0] + 0.4, R[0, 0][1]), (R[1, 0][0] - 0.4, R[1, 0][1]))
    bundle((R[0, 1][0] + 0.4, R[0, 1][1]), (R[1, 1][0] - 0.4, R[1, 1][1]))
    bundle((R[0, 0][0], R[0, 0][1] + 0.43), (R[0, 1][0], R[0, 1][1] - 0.43 - 1.85))
    bundle((R[1, 0][0], R[1, 0][1] + 0.43), (R[1, 1][0], R[1, 1][1] - 0.43 - 1.85))
    # border endpoints W0 (west port of R(1,1)) and S0 (south port of R(1,1)): NI + HBM channel
    box(ax, -3.1, R[0, 0][1] - 0.425, 1.1, 0.85, 'W0', fc='#d9eee8', ec=AQUA, fs=10)
    box(ax, -1.85, R[0, 0][1] - 0.425, 0.8, 0.85, 'NI', fc='#e5edf3', ec='#60788c', fs=9)
    bundle((-1.05, R[0, 0][1]), (R[0, 0][0] - 0.4, R[0, 0][1]))
    box(ax, R[0, 0][0] - 0.55, -2.95, 1.1, 0.85, 'S0', fc='#d9eee8', ec=AQUA, fs=10)
    box(ax, R[0, 0][0] - 0.4, -1.7, 0.8, 0.85, 'NI', fc='#e5edf3', ec='#60788c', fs=9)
    bundle((R[0, 0][0], -0.85), (R[0, 0][0], R[0, 0][1] - 0.43))
    # flows on the wide (read-data) network
    r0, r1, r5 = R[0, 0], R[1, 0], R[1, 1]
    arrow(ax, (-1.05, r0[1] + 0.3), (r0[0] - 0.45, r0[1] + 0.3), RED)                    # W0 -> R(1,1) west port
    arrow(ax, (r0[0] - 0.1, r0[1] + 0.43), (r0[0] - 0.1, L[0, 0][1] + 0.45), RED)          # eject: local port -> NI -> C0
    ax.text(-3.3, r0[1] + 1.15, 'W0 → C0  51.98 GB/s\nR(1,1): West in → Local out\n(ejected to the NI of C0)', fontsize=8, color=RED, ha='left', va='bottom')
    arrow(ax, (r0[0] + 0.3, -0.85), (r0[0] + 0.3, r0[1] - 0.45), BLUE)                     # S0 -> R(1,1) south port
    arrow(ax, (r0[0] + 0.45, r0[1] - 0.1), (r1[0] - 0.45, r1[1] - 0.1), BLUE)              # R(1,1) east -> R(2,1)
    arrow(ax, (r1[0] + 0.3, r1[1] + 0.43), (r5[0] + 0.3, r5[1] - 0.45 - 1.85), BLUE)       # R(2,1) north -> R(2,2)
    arrow(ax, (r5[0] - 0.1, r5[1] + 0.43), (r5[0] - 0.1, L[1, 1][1] + 0.45), BLUE)          # eject at R(2,2) -> C5
    ax.text(r0[0] + 0.75, -2.3, 'S0 → C5  51.98 GB/s\nR(1,1): South in → East out (transit)\nR(2,1): West in → North out\nR(2,2): South in → Local out', fontsize=8, color=BLUE, ha='left', va='center')
    # request network (narrow), dashed, opposite direction
    arrow(ax, (r0[0] - 0.1, L[0, 0][1] + 0.45), (r0[0] - 0.1, r0[1] + 0.45), GREY, lw=1.2, ls='--', mut=9)
    arrow(ax, (r0[0] - 0.45, r0[1] - 0.3), (-1.05, r0[1] - 0.3), GREY, lw=1.2, ls='--', mut=9)
    ax.text(-3.3, r0[1] - 1.05, 'requests C0 → W0 (narrow req network, dashed)', fontsize=7.5, color=TXT2, ha='left')
    ax.set_title('Mesh corner around C0, read-data return network: the pairs C0–W0 (one hop) and\n'
                 'C5–S0 (three hops) share router R(1,1) but not a port pair', fontsize=9.5, color=TXT, loc='left', pad=14)


def router_panel(ax):
    ax.set(xlim=(-2.6, 10.5), ylim=(-4.6, 8.2), aspect='equal', xticks=[], yticks=[])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_facecolor(SURF)
    ports = ['N', 'E', 'S', 'W', 'L']
    ys = {p: 6.4 - i * 1.3 for i, p in enumerate(ports)}
    # inputs: link, input FIFO (depth 2), route select
    for p in ports:
        y = ys[p]
        ax.text(-1.35, y, f'{p} in', ha='right', va='center', fontsize=8.5, color=TXT)
        box(ax, 0.0, y - 0.35, 1.3, 0.7, 'FIFO ×2', fc='#ffffff', ec='#60788c', fs=7.5)
        box(ax, 1.55, y - 0.35, 1.55, 0.7, 'route\nselect', fc='#ffffff', ec='#60788c', fs=7)
        ax.plot([3.1, 3.6], [y, y], color='#60788c', lw=1, zorder=2)
    # crossbar: inputs (rows) x outputs (columns)
    xs = {p: 4.0 + i * 1.2 for i, p in enumerate(ports)}
    for p in ports:
        ax.plot([3.6, 8.9], [ys[p], ys[p]], color=GRID, lw=1, zorder=1)
        ax.plot([xs[p], xs[p]], [ys['L'] - 0.6, ys['N'] + 0.3], color=GRID, lw=1, zorder=1)
        ax.text(xs[p], ys['N'] + 0.55, f'{p} out', ha='center', va='bottom', fontsize=8.5, color=TXT)
        box(ax, xs[p] - 0.45, ys['L'] - 1.45, 0.9, 0.7, 'RR\narb', fc='#ffffff', ec='#60788c', fs=7)
        ax.text(xs[p], ys['L'] - 1.65, 'out FIFO\n(RTL: optional)', ha='center', va='top', fontsize=6.5, color=TXT2)
        for q in ports:
            ax.add_patch(Circle((xs[p], ys[q]), 0.09, color=GRID, zorder=2))
    # the two active connections: W in -> L out (red), S in -> E out (blue)
    for pin, pout, c in (('W', 'L', RED), ('S', 'E', BLUE)):
        y, x = ys[pin], xs[pout]
        arrow(ax, (-1.2, y), (0.0, y), c, lw=2.6, mut=11, z=4)              # incoming link
        ax.plot([3.1, x], [y, y], color=c, lw=2.6, zorder=4)                 # route select -> crosspoint
        ax.plot([x, x], [y, ys['L'] - 0.75], color=c, lw=2.6, zorder=4)
        ax.add_patch(Circle((x, y), 0.17, color=c, zorder=5))
        arrow(ax, (x, ys['L'] - 1.45), (x, ys['L'] - 2.05), c, lw=2.2, mut=11, z=5)
    ax.text(xs['L'], ys['L'] - 2.35, 'to NI → C0', ha='center', va='top', fontsize=8, color=RED)
    ax.text(xs['E'], ys['L'] - 2.35, 'to R(2,1)', ha='center', va='top', fontsize=8, color=BLUE)
    # RTL caveat marker on the S -> E crosspoint
    ax.add_patch(Circle((xs['E'], ys['S']), 0.3, fill=False, ec='#eda100', lw=1.6, ls=(0, (2, 2)), zorder=6))
    ax.annotate('RTL caveat: floo_router with XYRouteOpt = 1 ties this South-in → East-out crosspoint off\n'
                '(no Y→X turn). The model attaches S0 to the South port of R(1,1); the RTL-equivalent\n'
                'needs XYRouteOpt = 0, or S0 on a local/eject port of R(1,1) (see the Exp 5 note).',
                xy=(xs['E'] + 0.3, ys['S'] + 0.1), xytext=(3.6, -3.1), fontsize=7.2, color='#8a6100',
                arrowprops=dict(arrowstyle='->', color='#eda100', lw=1, connectionstyle='arc3,rad=-0.25'), ha='left', va='top')
    ax.set_title('Router R(1,1), one physical network (wide): input FIFO + route select per port, crossbar,\n'
                 'round-robin arbiter per output. W-in→L-out and S-in→E-out are disjoint (input, output) pairs:\n'
                 'different FIFOs, different arbiters, switched in the same cycle: no head-of-line, no sharing',
                 fontsize=9.5, color=TXT, loc='left', pad=14)


def main():
    out = sys.argv[1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16.5, 8.6), layout='constrained', facecolor=SURF, gridspec_kw={'width_ratios': [1.0, 1.05]})
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))
    mesh_panel(a1); router_panel(a2)
    fig.text(0.01, 0.985, 'How router (1,1) forwards W0 → C0 and S0 → C5 at the same time (2D local 1:1, FlooNoC XY routing, 512-bit wide network, one flit = 64 B)',
             fontsize=11, color=TXT, ha='left', va='top')
    for ext in ('png', 'svg'):
        fig.savefig(out.replace('.png', f'.{ext}'), dpi=150, facecolor=SURF)
    print('wrote', out)


if __name__ == '__main__':
    main()
