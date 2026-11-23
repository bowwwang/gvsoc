#!/usr/bin/env python3
"""Per-link NoC load maps of sparse-attention runs, side by side, on the fixed 0..64 GB/s scale (one 512-bit mesh link at
1 GHz; the user's rule of 2026-11-04: the same scale on every panel and every plot). One panel per run: the 4x4 (or 8x8)
mesh, every directed router-to-router link drawn as an arrow coloured and widened by its data load averaged over the chip
window, data = read-data returns plus writes (the analyzer's `noc_return_edges` + `noc_write_edges` of results.json; the
request flits are not counted). Channel reads that stay inside the owner's cluster (dataflow B) never enter the mesh and
therefore do not appear: they are in the channel heatmap (plot_saf_channels.py). Orange clusters are requesters.
Usage: plot_saf_linkmap.py out.png "A uniform=<run dir>" "B uniform=<run dir>" ... [--scale 64] [--title TEXT]
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch

TXT, TXT2 = '#0b0b0b', '#52514e'


def link_loads(run):
    res = json.load(open(Path(run) / 'results.json'))
    m, r = res['workload'], res['results'][0]
    t = r['runtime_ns']
    load = {}
    for key in ('noc_return_edges', 'noc_write_edges'):
        for e in r.get(key, []):
            k = (tuple(e['from']), tuple(e['to']))
            load[k] = load.get(k, 0.0) + e['bytes'] / t
    total = sum(e['bytes'] for key in ('noc_return_edges', 'noc_write_edges') for e in r.get(key, []))
    return m, r, load, total


def draw(ax, run, label, scale):
    m, r, load, total = link_loads(run)
    nx = m['arch']['num_cluster_x'] if 'arch' in m else int(round(len(m['users']) ** 0.5))
    ny = len(m['users']) // nx
    norm, cmap = Normalize(0, scale), plt.get_cmap('YlOrRd')
    for y in range(1, ny + 1):
        for x in range(1, nx + 1):
            if x < nx: ax.plot([x, x + 1], [y, y], color='#e1e5e8', zorder=0)
            if y < ny: ax.plot([x, x], [y, y + 1], color='#e1e5e8', zorder=0)
            cid = (y - 1) * nx + x - 1
            ax.scatter(x, y, s=260, color='#fde9c9' if m['users'][cid]['count'] else '#e5edf3', edgecolor='#60788c', zorder=3)
            ax.text(x, y, f'C{cid}', ha='center', va='center', fontsize=7, zorder=4, color=TXT)
    for ((x, y), (dx, dy)), rate in load.items():
        ox, oy = (0.07 if dy > y else -0.07 if dy < y else 0), (0.07 if dx < x else -0.07 if dx > x else 0)   # the two directions side by side
        ax.add_patch(FancyArrowPatch((x + ox, y + oy), (dx + ox, dy + oy), arrowstyle='-|>', mutation_scale=9,
                     linewidth=1 + 3 * min(rate, scale) / scale, color=cmap(norm(rate)), shrinkA=11, shrinkB=11, zorder=2))
    busiest = max(load.values()) if load else 0.0
    ax.set_xlim(0.4, nx + 0.6); ax.set_ylim(0.4, ny + 0.6); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(label, fontsize=10, color=TXT)
    ax.text(0.5, -0.01, f"window {r['runtime_ns'] / 1000:.1f} us, {r.get('effective_gbps', 0):.0f} GB/s of rows read\n"
            f"busiest link {busiest:.1f} GB/s\n{total / 2**20:.0f} MiB over the mesh, {r.get('mesh_bytes_per_useful_byte', 0):.2f} B per useful B",
            transform=ax.transAxes, ha='center', va='top', fontsize=7, color=TXT2)
    return norm, cmap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('runs', nargs='+', help='"label=run dir"')
    ap.add_argument('--scale', type=float, default=64.0); ap.add_argument('--title', default=None)
    a = ap.parse_args()
    n = len(a.runs)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n + 1.0, 4.3), squeeze=False)
    for ax, spec in zip(axes[0], a.runs):
        label, run = spec.split('=', 1)
        norm, cmap = draw(ax, run, label, a.scale)
    fig.subplots_adjust(left=0.02, right=0.86, top=0.82, bottom=0.2, wspace=0.08)
    cax = fig.add_axes([0.885, 0.22, 0.018, 0.56])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(f'GB/s per link over the chip window (capacity {a.scale:.0f})', fontsize=7.5); cb.ax.tick_params(labelsize=7)
    fig.suptitle(a.title or 'NoC link load, data flits (read-data returns + writes) per directed mesh link', fontsize=9.5, color=TXT, y=0.95)
    fig.savefig(a.out, dpi=200); print('wrote', a.out)


if __name__ == '__main__':
    main()
