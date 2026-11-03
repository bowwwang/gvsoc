#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two command-bus bound for sparse gathers on one HBM2 channel (one endpoint).

Per 8 KiB region r holding n_r useful 256 B entries (all on one endpoint):
  column bus: 8 reads per entry, 1 tCK each          -> 8 * n_r cycles
  row bus:    8 row opens per new region, each ACT (2 tCK) + PRE (1 tCK) -> 24 cycles
The buses work in parallel, so a region needs at least max(8 * n_r, 24) cycles and
  bound = 256 B * K / (tCK * sum_r max(8 * n_r, 24)),  tCK = 0.556 ns (HBM2E-3600).
With every region holding exactly L32 entries this is 256 B / (tCK * max(8, 24 / L32)).
Source of the bus costs: DRAMSys CheckerHBM2.cpp (one row bus per channel, shared by both
pseudo-channels) and MemSpecHBM2.cpp (ACT = 2 cycles).

Usage: bus_model.py OUT_PNG OUT_CSV RESULTS_JSON... (single-endpoint runs; HW gather results)
"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

TCK_NS = 0.556


def region_counts(addr_idx):
    """addr_idx = physical address / 256 for the entries of ONE endpoint."""
    return np.array(list(Counter(np.asarray(addr_idx, dtype=np.int64) // 32).values()))


def bound_gbps(addr_idx):
    n = region_counts(addr_idx)
    return len(addr_idx) * 256 / (TCK_NS * float(np.sum(np.maximum(8 * n, 24))))


def main(out_png, out_csv, files):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for f in files:
        r = json.loads(Path(f).read_text())
        w = r['workload']['users'][0]['address_indices']
        res = next(x for x in r['results'] if x['variant'] == 'hw-gather')
        n = region_counts(w)
        rows.append({'run': str(f), 'L32': len(w)/len(n), 'measured_gbps': res['effective_gbps'],
                     'bound_gbps': bound_gbps(w), 'mean_L32_bound_gbps': len(w)*256/(TCK_NS*max(8*len(w), 24*len(n)))})
        rows[-1]['ratio'] = rows[-1]['measured_gbps'] / rows[-1]['bound_gbps']
    with open(out_csv, 'w', newline='') as s:
        wr = csv.DictWriter(s, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    exp = ['exp1' if '/locality/' in x['run'] else '2A' for x in rows]
    for tag, colr in (('exp1', '#2e86ab'), ('2A', '#16867c')):
        sel = [x for x, t in zip(rows, exp) if t == tag]
        ax[0].scatter([x['bound_gbps'] for x in sel], [x['measured_gbps'] for x in sel], s=24, color=colr, label=tag)
        ax[1].scatter([x['L32'] for x in sel], [x['ratio'] for x in sel], s=24, color=colr, label=tag)
    lim = [0, 60]
    ax[0].plot(lim, lim, 'k:', lw=1, label='measured = bound')
    ax[0].plot(lim, [0.9*v for v in lim], color='#888', ls='--', lw=1, label='90% of bound')
    ax[0].set(xlim=lim, ylim=lim, xlabel='Two-bus bound from the trace (GB/s)', ylabel='Measured (GB/s)',
              title='Measured vs per-region two-bus bound (every single-endpoint trace)')
    ax[1].set(xscale='log', xlabel='L32 of the trace', ylabel='measured / bound', ylim=(0.7, 1.05),
              title='Fraction of the bound reached')
    ax[1].set_xticks([1, 2, 4, 8, 16, 32], ['1', '2', '4', '8', '16', '32'])
    for a in ax:
        a.grid(alpha=.25); a.legend()
    fig.savefig(out_png, dpi=150)
    print(f'BUS_MODEL runs={len(rows)} ratio min {min(x["ratio"] for x in rows):.3f} max {max(x["ratio"] for x in rows):.3f}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
