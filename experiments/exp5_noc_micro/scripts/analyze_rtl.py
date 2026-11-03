#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 5: analyse RTL micro-benchmark runs (rtl_runs/in<I>_out<O>/<case>.log: `cycle sink src`).

Same windows and metrics as analyze_gvsoc.py: single-sink cases measure sink E from 100 cycles after
the first transfer (after the ready pattern for p2*/p5) to cycle 5900 (sources are valid until 6000);
mixed-destination cases (h*) report the per-sink rate over [300, 5900).
"""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
WARM, END = 200, 5900
PAT_LEN = {'p2a': 12, 'p2c': 200, 'p5': 200}


def analyse(f, cfg):
    case = f.stem
    a = np.loadtxt(f, dtype=np.int64, ndmin=2)
    cyc, sink, src = a[:, 0], a[:, 1], a[:, 2]
    if case.startswith('h'):
        start, n = 300, END - 300
        names = {0: 'E', **{1 + j: f'N{j}' for j in range(8)}}
        rates = {names[s]: float(((sink == s) & (cyc >= start) & (cyc < END)).sum() / n) for s in sorted(set(sink.tolist()))}
        return {'config': cfg, 'case': case, 'R_mean': round(sum(rates.values()), 4), 'R_min16': '', 'R_p5_16': '',
                'per': ' '.join(f'{k}:{v:.3f}' for k, v in rates.items()), 'pattern48': ''}
    e = sink == 0
    start = int(cyc[e].min()) + 100
    if case in PAT_LEN:
        start = WARM + PAT_LEN[case] + 50
    if case == 'p2b':
        start = WARM + 64
    n = END - start
    sel = e & (cyc >= start) & (cyc < END)
    per = np.bincount(cyc[sel] - start, minlength=n)[:n]
    win = np.convolve(per, np.ones(16, int), 'valid') / 16
    shares = {int(s): float(((src == s) & sel).sum() / n) for s in sorted(set(src[e].tolist()))}
    return {'config': cfg, 'case': case, 'R_mean': round(per.sum() / n, 4), 'R_min16': round(float(win.min()), 4),
            'R_p5_16': round(float(np.percentile(win, 5)), 4),
            'per': ' '.join(f'{k}:{v:.3f}' for k, v in shares.items()), 'pattern48': ''.join(map(str, per[:48]))}


def main():
    rows = []
    for d in sorted((HERE/'rtl_runs').iterdir()):
        for f in sorted(d.glob('*.log')):
            if not f.name.endswith('.vsim.log'):
                rows.append(analyse(f, d.name))
    with (HERE/'results_rtl.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['config']:10} {r['case']:6} R={r['R_mean']:.3f} min16={r['R_min16']} p5={r['R_p5_16']} [{r['per']}] {r['pattern48']}")


if __name__ == '__main__':
    sys.exit(main())
