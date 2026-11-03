#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 5: analyse GVSoC micro-benchmark runs.

Input per run (gvsoc_tb/build/work/<case>_q<Q>_r<R>/): sink.log (`cycle src_id` per flit transfer on
the last router's output = arrival at the sink) and cycle_*router_<i>.txt (router FSM state per cycle,
see floonoc_router_v2.hpp). Output: results.csv (one row per run) and diagnostics.md (per run: rate,
sliding-window statistics, per-source share, a 48-cycle transfer pattern, and the classification of
every missing transfer on the last router's output in the measurement window).

Measurement window: from 100 cycles after the first arrival (or after the sink ready pattern ends,
for p2*/p5) to the earliest last-arrival over all sources (all sources still offering traffic).
Missing-transfer classes (last router, output east):
  no_valid      no input of the last router had a flit at its head (incl. the 1-cycle link delay)
  ready_low     an input wanted the output but the output was stalled (downstream FIFO full)
  lock          wormhole lock by another input
  other         an input head existed but did not request this output / not attempted
"""
import csv
from pathlib import Path
import re
import sys

import numpy as np

TB = Path(__file__).resolve().parents[1]/'gvsoc_tb'
OUT = Path(__file__).resolve().parents[1]
WARM, PAT_LEN = 200, {'p2a': 12, 'p2b': 0, 'p2c': 200, 'p5': 200}


def load_trace(f):
    t = {}
    for line in f.open():
        c, ins, outs = line.split()
        t.setdefault(int(c), (ins, outs))     # first FSM run of the cycle
    return t


def analyse(w):
    m = re.match(r'(.+)_q(\d+)_r([\d.]+)(?:_m(\d))?$', w.name)
    case, q, rate = m[1], int(m[2]), float(m[3])
    mode = int(m[4] or 0)
    a = np.loadtxt(w/'sink.log', dtype=np.int64, ndmin=2)
    if not len(a):
        return None
    cyc, src = a[:, 0], a[:, 1]
    srcs = sorted(set(src.tolist()))
    start = int(cyc.min()) + 100
    if case in PAT_LEN and PAT_LEN[case]:
        start = WARM + PAT_LEN[case] + 50              # recovery after the stall pattern
    if case == 'p2b':
        start = WARM + 64
    end = int(min(cyc[src == s].max() for s in srcs))
    sel = (cyc >= start) & (cyc < end)
    n = end - start
    per = np.bincount(cyc[sel] - start, minlength=n)[:n]
    r_mean = per.sum() / n if n > 0 else float('nan')
    win = np.convolve(per, np.ones(16, int), 'valid') / 16 if n >= 16 else np.array([np.nan])
    share = {s: float(((src == s) & sel).sum() / n) for s in srcs}
    pattern = ''.join(str(min(int(x), 9)) for x in per[:48])
    # classify idle cycles of the last router's east output
    routers = sorted(w.glob('cycle*router_*.txt'), key=lambda f: int(re.search(r'router_(\d+)', f.name)[1]))
    cls = {'no_valid': 0, 'ready_low': 0, 'lock': 0, 'other': 0}
    if routers:
        tr = load_trace(routers[-1])
        for i in np.nonzero(per == 0)[0]:
            c = start + int(i) - 1          # the router forwards one cycle before the sink logs (link push)
            ins, outs = tr.get(c, ('.....', '-----'))
            if set(ins) == {'.'}:
                cls['no_valid'] += 1
            elif 'D' in ins:
                cls['ready_low'] += 1
            elif 'L' in ins:
                cls['lock'] += 1
            else:
                cls['other'] += 1
    return {'case': case, 'queue': q, 'rate': rate, 'mode': mode, 'sources': len(srcs), 'window_cycles': n,
            'R_mean': round(r_mean, 4), 'R_min16': round(float(np.min(win)), 4),
            'R_p5_16': round(float(np.percentile(win, 5)), 4),
            'per_source': ' '.join(f'{s}:{share[s]:.3f}' for s in srcs), 'pattern48': pattern,
            'idle_cycles': int((per == 0).sum()), **{f'idle_{k}': v for k, v in cls.items()}}


def analyse_hol(w, start=300, end=5950):
    """Mixed-destination cases: per-sink rate and idle-cycle classes per router output."""
    m = re.match(r'(.+)_q(\d+)_r([\d.]+)(?:_m(\d))?$', w.name)
    case, q, rate = m[1], int(m[2]), float(m[3])
    mode = int(m[4] or 0)
    n = end - start
    rates = {}
    for f in sorted(w.glob('sink_*.log')):
        a = np.loadtxt(f, dtype=np.int64, ndmin=2)
        c = a[:, 0] if len(a) else np.zeros(0, int)
        rates[f.stem[5:]] = float(((c >= start) & (c < end)).sum() / n)
    hol = {}
    for f in sorted(w.glob('cycle*router_*.txt')):
        r = int(re.search(r'router_(\d+)', f.name)[1])
        tr = load_trace(f)
        for o, name in ((0, 'E' if r == max(int(re.search(r'router_(\d+)', g.name)[1]) for g in w.glob('cycle*router_*.txt')) else f'R{r+1}'), (2, f'N{r}')):
            cnt = {'busy': 0, 'no_valid': 0, 'hol': 0, 'ready_low': 0, 'other': 0}
            for c in range(start, end):
                ins, outs = tr.get(c, ('.....', '-----'))
                if str(o) in ins:
                    cnt['busy'] += 1
                elif outs[o] == 'S':
                    cnt['ready_low'] += 1
                elif any(ch in 'TD' for ch in ins):
                    cnt['hol'] += 1
                elif set(ins) <= {'.'} | set('01234'):
                    cnt['no_valid'] += 1
                else:
                    cnt['other'] += 1
            hol[f'R{r}->{name}'] = cnt
    return {'case': case, 'queue': q, 'rate': rate, 'mode': mode, 'sources': None, 'window_cycles': n,
            'R_mean': round(sum(rates.values()), 4), 'R_min16': None, 'R_p5_16': None,
            'per_source': ' '.join(f'{k}:{v:.3f}' for k, v in rates.items()), 'pattern48': '',
            'idle_cycles': None, 'idle_no_valid': None, 'idle_ready_low': None, 'idle_lock': None, 'idle_other': None,
            'outputs': '; '.join(f"{k} busy {v['busy']/n:.2f} hol {v['hol']/n:.2f} no_valid {v['no_valid']/n:.2f} ready_low {v['ready_low']/n:.2f}"
                                 for k, v in hol.items())}


def main():
    works = sorted(p for p in (TB/'build/work').iterdir() if p.is_dir())
    rows = [r for w in works if (w/'sink.log').exists() for r in [analyse(w)] if r]
    rows += [analyse_hol(w) for w in works if (w/'sink_E.log').exists()]
    for r in rows:
        r.setdefault('outputs', '')
    with (OUT/'results_gvsoc.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        if r['outputs']:
            print(f"{r['case']:7} q={r['queue']} r={r['rate']:<4} m={r['mode']} delivered total={r['R_mean']:.3f} per sink [{r['per_source']}]\n        {r['outputs']}")
            continue
        print(f"{r['case']:7} q={r['queue']} r={r['rate']:<4} m={r['mode']} R={r['R_mean']:.3f} min16={r['R_min16']:.3f} "
              f"p5_16={r['R_p5_16']:.3f} share[{r['per_source']}] idle={r['idle_cycles']} "
              f"(no_valid {r['idle_no_valid']}, ready_low {r['idle_ready_low']}, lock {r['idle_lock']}, other {r['idle_other']}) "
              f"{r['pattern48']}")


if __name__ == '__main__':
    sys.exit(main())
