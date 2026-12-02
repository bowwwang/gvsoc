#!/usr/bin/env python3
"""How a cluster's gather engine spends its time, from the engine's slot trace (SLOT_ISSUE id/addr/cycle, ROB_ARRIVE id/cycle):
the issue intervals between consecutive rows (median, p90, the share of the engine's active span lost in gaps longer than a
threshold), the rows in flight over time (mean while the engine is active), the round trip per row, and the resulting
throughput (rows in flight / round trip) against the measured one. Run before clean_saf_byproducts.sh removes the raw log.
Usage: engine_issue_profile.py <t0 dir> --clusters 2,1,0,36 [--gap 100]"""
import argparse, re, statistics as st
from collections import defaultdict
from pathlib import Path
EV = re.compile(r'/chip/cluster_(\d+)/idma/axi_read/trace\s*\] (SLOT_ISSUE|ROB_ARRIVE) id=(\d+)(?: addr=(0x[0-9a-f]+))?.* cycle=(\d+)')
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--clusters', default='0'); ap.add_argument('--gap', type=float, default=100.0); a = ap.parse_args()
want = set(int(c) for c in a.clusters.split(','))
log = next(p for p in (Path(a.run) / 'hw-gather' / 'run').glob('*.log') if p.stat().st_size > 1000000)
issue = defaultdict(list); arrive = defaultdict(list); pend = {}
with log.open(errors='ignore') as f:
    for line in f:
        if 'axi_read' not in line: continue
        g = EV.search(line)
        if not g: continue
        c = int(g.group(1))
        if c not in want: continue
        kind, i, cyc = g.group(2), int(g.group(3)), int(g.group(5))
        if kind == 'SLOT_ISSUE': issue[c].append(cyc); pend[(c, i)] = cyc
        elif (c, i) in pend: arrive[c].append((pend.pop((c, i)), cyc))
print(f'{"cluster":>7} {"rows":>6} {"active span":>11} {"issue interval med/p90":>22} {"gaps>{:.0f}ns: n, share".format(a.gap):>22} {"in flight (mean)":>16} {"round trip med":>14} {"GB/s active":>11} {"GB/s from Little":>16}')
for c in sorted(want):
    ts = sorted(issue[c]); rt = [b - x for x, b in arrive[c]]
    if len(ts) < 2: print(c, 'no rows'); continue
    span = ts[-1] - ts[0]
    iv = [ts[k + 1] - ts[k] for k in range(len(ts) - 1)]
    gaps = [v for v in iv if v > a.gap]
    # rows in flight over time: sweep issues (+1) and arrivals (-1)
    ev = sorted([(x, 1) for x, _ in arrive[c]] + [(b, -1) for _, b in arrive[c]])
    n = 0; last = ev[0][0]; area = 0.0
    for t, d in ev:
        area += n * (t - last); last = t; n += d
    infl = area / span
    gbps = len(ts) * 256 / span
    print(f'{c:>7} {len(ts):>6} {span/1000:>9.1f} us {st.median(iv):>8.0f} / {sorted(iv)[int(0.9*len(iv))]:<9.0f} {len(gaps):>6}, {sum(gaps)/span:>6.1%} {infl:>16.1f} {st.median(rt):>11.0f} ns {gbps:>11.1f} {infl * 256 / st.median(rt):>16.1f}')
