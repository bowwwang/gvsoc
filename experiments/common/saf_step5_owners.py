#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 5: owner-side breakdown of the dataflow B runs (and the windows of the dataflow A twins).
For every B point: chip window, rows/s, busiest owner (rows, busy cycles, cycles per row), per-job overhead
(busy per job vs 1,100 cycles per 128-row batch), merge / send / pull cycles, and the cluster-to-cluster
traffic (query broadcast + partial returns as write bytes, list pulls as read bytes, summed over mesh links).
Usage: saf_step5_owners.py [points...]"""
import json, sys
from pathlib import Path
RAWS = Path(__file__).resolve().parents[2] / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
def res(point):
    for f in sorted(RAWS.glob(f'*/lsa/{point}/results.json')):
        return json.loads(f.read_text())['results'][0]
    return None
pts = sys.argv[1:] or sorted({str(f.relative_to(RAWS).parts[2:]) and '/'.join(f.relative_to(RAWS).parts[2:-1]) for f in RAWS.glob('*/lsa/step5/*/t0/results.json')})
print(f"{'point':34s} {'win_cyc':>8s} {'GB/s':>6s} {'owners':>6s} {'busiest rows':>12s} {'busy':>8s} {'cyc/row':>7s} {'busy/job':>8s} {'rows/job':>8s} {'merge':>6s} {'send':>5s} {'pull/job':>8s} {'write_MB':>8s} {'c2c_rd_MB':>9s}")
for p in pts:
    r = res(p)
    if r is None:
        continue
    own = (r.get('attention') or {}).get('owners') or {}
    if not own:
        print(f"{p:34s} {r['runtime_ns']*r['clock_hz']/1e9:8.0f} {r['effective_gbps']:6.1f}  (dataflow A)")
        continue
    busiest = max(own.values(), key=lambda o: int(o['busy']))
    jobs = sum(int(o['jobs']) for o in own.values()); rows = sum(int(o['rows']) for o in own.values()); busy = sum(int(o['busy']) for o in own.values())
    merge = max(int(o['cyc_merge']) for o in own.values()); send = max(int(o['cyc_send']) for o in own.values())
    pull = sum(int(o['cyc_pull']) for o in own.values()) / max(jobs, 1)
    print(f"{p:34s} {r['runtime_ns']*r['clock_hz']/1e9:8.0f} {r['effective_gbps']:6.1f} {len(own):6d} {int(busiest['rows']):12d} {int(busiest['busy']):8d} "
          f"{int(busiest['busy'])/max(int(busiest['rows']),1):7.1f} {busy/max(jobs,1):8.0f} {rows/max(jobs,1):8.0f} {merge:6d} {send:5d} {pull:8.0f} "
          f"{(r.get('write_bytes') or 0)/1e6:8.2f} {(r.get('c2c_data_bytes') or 0)/1e6:9.2f}")
