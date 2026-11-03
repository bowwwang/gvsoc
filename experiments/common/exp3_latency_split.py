#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 3: split each row's latency into three stages, from the run's trace.

  wait      SLOT_ISSUE (DMA sends the burst)      -> NOC_V2_INJECT rsp=0 (request enters the NoC)
            = time spent waiting for the NoC network interface (NI) to accept the request
  req+HBM   request enters the NoC                -> NOC_V2_INJECT rsp=1 (endpoint starts the response)
            = request transit + DRAM queue + DRAM service
  return    endpoint starts the response          -> ROB_ARRIVE (whole row back at the DMA)
            = response transit on the wide NoC

Also: rows inside the NoC per requester (Little's law over req+HBM+return). The NI admits at most
`noc_outstanding` (64) read bursts per requester. Each gathered address is unique within a run,
so the address identifies the row. Output: experiments/exp3_requester_org/latency_split.csv.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp3_sweep as S   # noqa: E402

ISS = re.compile(r'cluster_(\d+)/idma/axi_read/trace\s*\] SLOT_ISSUE id=(\d+) addr=0x([0-9a-f]+) cycle=(\d+)')
ARR = re.compile(r'cluster_(\d+)/idma/axi_read/trace\s*\] ROB_ARRIVE id=(\d+) .*cycle=(\d+)')
INJ = re.compile(r'^(\d+)000: .*NOC_V2_INJECT .* addr=0x([0-9a-f]+) .* rsp=(\d)')


def split(job):
    rnd, name = job
    run = S.RAW3/rnd/'3'/name
    cur, t = {}, defaultdict(dict)
    with (run/'hw-gather/run/simulation.log').open(errors='replace') as f:
        for line in f:
            m = ISS.search(line)
            if m:
                cur[(m[1], m[2])] = m[3]; t[m[3]]['i'] = int(m[4]); continue
            m = ARR.search(line)
            if m:
                a = cur.get((m[1], m[2]))
                if a:
                    t[a]['a'] = int(m[3])
                continue
            if 'NOC_V2_INJECT' in line:
                m = INJ.search(line)
                if m:
                    t[m[2]].setdefault('q' if m[3] == '0' else 'r', int(m[1]))
    v = np.array([(x['q']-x['i'], x['r']-x['q'], x['a']-x['r']) for x in t.values() if len(x) == 4], float)
    r = json.loads((run/'results.json').read_text())['results'][0]
    act = [c for c in r['clusters'] if c['count']]
    busy = sum(c['roi_end_ns']-c['roi_begin_ns'] for c in act)
    return {'round': rnd, 'point': name, 'rows': len(v),
            'wait_ns': v[:, 0].mean(), 'req_hbm_ns': v[:, 1].mean(), 'req_hbm_p95_ns': np.percentile(v[:, 1], 95),
            'return_ns': v[:, 2].mean(), 'return_p95_ns': np.percentile(v[:, 2], 95),
            'rows_in_noc_per_req': (v[:, 1]+v[:, 2]).sum()/busy}


def main():
    jobs = [(rnd, p['name']) for rnd in S.ARCHS for p in S.points()
            if (S.RAW3/rnd/'3'/p['name']/'exp3.json').exists() and p['trial'] == 0]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(split, jobs))
    with (S.DEST/'latency_split.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows({k: (round(x, 1) if isinstance(x, float) else x) for k, x in r.items()} for r in rows)
    for r in rows:
        print(f"{r['round']:8} {r['point']:10} wait={r['wait_ns']:6.0f} req+HBM={r['req_hbm_ns']:5.0f} "
              f"return={r['return_ns']:5.0f} (p95 {r['return_p95_ns']:5.0f}) rows_in_NoC/req={r['rows_in_noc_per_req']:5.1f}")


if __name__ == '__main__':
    main()
