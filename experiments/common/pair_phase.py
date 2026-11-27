#!/usr/bin/env python3
"""For every owner pair, the fraction of 1-us bins in which both engines read the same channel (phase drift of the channel order).
Per engine the channel of each issued row comes from the slot trace (SLOT_ISSUE addr); a bin's channel for an engine is the
majority channel of its rows in that bin (bins with < 8 rows ignored). Usage: pair_phase.py <t0 dir> [--bin 1000]"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path
EV = re.compile(r'/chip/cluster_(\d+)/idma/axi_read/trace\s*\] SLOT_ISSUE id=\d+ addr=(0x[0-9a-f]+).* cycle=(\d+)')
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--bin', type=int, default=1000); a = ap.parse_args()
t0 = Path(a.run); arch = json.loads((t0 / 'results.json').read_text())['workload']['architecture']
base, space, nx = arch['mem3d_addr_base'], arch['mem3d_node_space'], arch['num_cluster_x']
log = next(p for p in (t0 / 'hw-gather' / 'run').glob('*.log') if p.stat().st_size > 1000000)
cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))      # cluster -> bin -> [rows ch even, rows ch odd]
with log.open(errors='ignore') as f:
    for line in f:
        if 'SLOT_ISSUE' not in line: continue
        g = EV.search(line)
        if not g: continue
        c, ad, cyc = int(g.group(1)), int(g.group(2), 16), int(g.group(3))
        if ad < base: continue
        ch = (ad - base) // space
        cnt[c][cyc // a.bin][ch % 2] += 1
same = diff = idle1 = 0; per_pair = {}
for c0 in range(0, max(cnt) + 1, 2):
    c1 = c0 + 1; s = d = i1 = 0
    for b in set(cnt[c0]) | set(cnt[c1]):
        r0, r1 = cnt[c0].get(b, [0, 0]), cnt[c1].get(b, [0, 0])
        if sum(r0) < 8 or sum(r1) < 8: i1 += 1; continue
        if (r0[0] > r0[1]) == (r1[0] > r1[1]): s += 1
        else: d += 1
    per_pair[c0] = (s, d, i1); same += s; diff += d; idle1 += i1
tot = same + diff
print(f'bins of {a.bin} ns with both engines busy: {tot}; both on the same channel {same} ({100*same/max(tot,1):.0f} %), on different channels {diff} ({100*diff/max(tot,1):.0f} %); one engine idle or nearly {idle1}')
for c0, (s, d, i1) in sorted(per_pair.items()): print(f'  pair {c0},{c0+1}: same {s} different {d} one-idle {i1}')
