#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mesh scaling plots (Experiment 7) from experiments/exp7_mesh_scaling/results.csv.

scaling_bandwidth.png: aggregate bandwidth vs mesh size (measured, mean of trials) for local 1:1,
A2A-C and A2A-all, with the analytical predictions of scale_predict.py (local = 52 GB/s x channels,
XY link limits, lock-step rotating A2A-C) and the HBM peak.
scaling_share.png: measured bandwidth as a share of the HBM peak (57.6 GB/s x channels);
scaling_share_a2a_all.png: the same for A2A-all only.
Lines: FIFO-router configs (m4, m8, m16); hollow markers: ideal VOQ at 8 x 8 (m8_voq1). Missing points are skipped.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST = Path(__file__).resolve().parents[1]/'exp7_mesh_scaling'
MESHES = (4, 8, 16)
CFG = {4: 'm4', 8: 'm8', 16: 'm16'}
ORGS = [('A', 'local 1:1', 'tab:green'), ('C2', 'A2A-C (paired clusters)', 'tab:red'),
        ('CA', 'A2A-all (all clusters)', 'tab:blue')]
# scale_predict.py (XY, model border rule), GB/s
PRED = {'local': {4: 832, 8: 1664, 16: 3328}, 'link_C2': {4: 683, 8: 780, 16: 840},
        'link_CA': {4: 683, 8: 819, 16: 910}, 'lock_C2': {4: 388, 8: 442, 16: 475}}
PEAK = {n: 57.6 * 4 * n for n in MESHES}


def load():
    acc = defaultdict(list)
    with (DEST/'results.csv').open() as fh:
        for r in csv.DictReader(fh):
            if r['config'] == CFG.get(int(r['mesh'])):
                acc[(r['org'], int(r['mesh']))].append(float(r['agg_gbps']))
            elif r['config'] == 'm8_voq1':
                acc[(r['org'], 'voq')].append(float(r['agg_gbps']))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def main():
    m = load()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(MESHES, [PEAK[n] for n in MESHES], color='gray', lw=1, label='HBM peak (57.6 GB/s × channels)')
    ax.plot(MESHES, [PRED['local'][n] for n in MESHES], '--', color='tab:green', lw=1, label='local prediction (52 GB/s × channels)')
    ax.plot(MESHES, [PRED['link_CA'][n] for n in MESHES], '--', color='tab:blue', lw=1, label='link limit A2A-all (ideal router)')
    ax.plot(MESHES, [PRED['link_C2'][n] for n in MESHES], '--', color='tab:red', lw=1, label='link limit A2A-C (ideal router)')
    ax.plot(MESHES, [PRED['lock_C2'][n] for n in MESHES], ':', color='tab:red', lw=1, label='A2A-C lock-step per-step model')
    for org, lab, col in ORGS:
        xs = [n for n in MESHES if (org, n) in m]
        ax.plot(xs, [m[(org, n)] for n in xs], 'o-', color=col, lw=2, ms=7, label=f'measured {lab}')
        for n in xs:
            ax.annotate(f'{m[(org, n)]:.0f}', (n, m[(org, n)]), textcoords='offset points', xytext=(6, 6 if org == 'CA' else -12), fontsize=8, color=col)
    for org, lab, col in ORGS:
        if (org, 'voq') in m:
            ax.plot([8], [m[(org, 'voq')]], 'o', mfc='none', mec=col, mew=1.5, ms=9)
            ax.annotate(f"{m[(org, 'voq')]:.0f} (ideal VOQ)", (8, m[(org, 'voq')]), textcoords='offset points', xytext=(8, 2), fontsize=7, color=col)
    ax.set_xscale('log', base=2); ax.set_yscale('log', base=2)
    ax.set_xticks(MESHES); ax.set_xticklabels([f'{n}×{n}\n{n*n} clusters\n{4*n} channels' for n in MESHES])
    ax.set_yticks([256, 512, 1024, 2048, 4096]); ax.set_yticklabels(['256', '512', '1024', '2048', '4096'])
    ax.set_ylabel('aggregate HBM read bandwidth (GB/s)')
    ax.set_title('Mesh scaling, L32 = 4, fixed work per channel (FlooNoC v2, XY)')
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout(); fig.savefig(DEST/'scaling_bandwidth.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.26
    for i, (org, lab, col) in enumerate(ORGS):
        xs = [j for j, n in enumerate(MESHES) if (org, n) in m]
        ys = [100 * m[(org, MESHES[j])] / PEAK[MESHES[j]] for j in xs]
        ax.bar([j + (i - 1) * w for j in xs], ys, w, color=col, label=lab)
        for j, y in zip(xs, ys):
            ax.text(j + (i - 1) * w, y + 1, f'{y:.0f}%', ha='center', fontsize=8)
    ax.set_xticks(range(len(MESHES))); ax.set_xticklabels([f'{n}×{n}' for n in MESHES])
    ax.set_ylabel('share of HBM peak (%)'); ax.set_ylim(0, 125)
    ax.set_title('HBM bandwidth utilization vs mesh size'); ax.legend(fontsize=8, loc='upper right'); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(DEST/'scaling_share.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    xs = [j for j, n in enumerate(MESHES) if ('CA', n) in m]
    ys = [100 * m[('CA', MESHES[j])] / PEAK[MESHES[j]] for j in xs]
    ax.bar(xs, ys, 0.5, color='tab:blue')
    for j, y in zip(xs, ys):
        ax.text(j, y + 1, f"{y:.0f}%\n({m[('CA', MESHES[j])]:.0f} GB/s)", ha='center', fontsize=8)
    ax.set_xticks(range(len(MESHES))); ax.set_xticklabels([f'{n}×{n}\n{n*n} clusters, {4*n} ch' for n in MESHES])
    ax.set_ylabel('share of HBM peak (%)'); ax.set_ylim(0, 50)
    ax.set_title('A2A-all: HBM bandwidth utilization vs mesh size'); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(DEST/'scaling_share_a2a_all.png', dpi=150); plt.close(fig)
    print('wrote', DEST/'scaling_bandwidth.png', DEST/'scaling_share.png', DEST/'scaling_share_a2a_all.png')


if __name__ == '__main__':
    main()
