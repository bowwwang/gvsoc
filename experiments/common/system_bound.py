#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""System bound for multi-endpoint gathers: every endpoint e has its own two-bus bound (see
bus_model.py) from the regions it holds; the gather ends when the slowest endpoint ends:
    system bound = K_total * 256 B / max_e (K_e * 256 B / bound_e)
Usage: system_bound.py OUT_CSV POINT_DIR...   (each POINT_DIR has workload.json + results.json)"""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bus_model import bound_gbps


def main(out_csv, dirs):
    rows = []
    for d in map(Path, dirs):
        w = json.loads((d/'workload.json').read_text()); arch = w['architecture']
        res = json.loads((d/'results.json').read_text())['results'][0]
        per = {}
        for u in w['users']:
            for a in u['address_indices']:
                per.setdefault((a*256 - arch['hbm_start_base']) // arch['hbm_node_addr_space'], []).append(a)
        t = max(len(v)*256/bound_gbps(v) for v in per.values())
        sysb = sum(len(v) for v in per.values())*256/t
        rows.append({'point': '/'.join(d.parts[-2:]), 'measured_gbps': round(res['effective_gbps'], 2),
                     'system_bound_gbps': round(sysb, 2), 'ratio': round(res['effective_gbps']/sysb, 4)})
    with open(out_csv, 'w', newline='') as s:
        wr = csv.DictWriter(s, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    own = [r['ratio'] for r in rows if 'owner' in r['point']]
    print(f'SYSTEM_BOUND runs={len(rows)} owner ratio {min(own):.3f}-{max(own):.3f}' if own else f'SYSTEM_BOUND runs={len(rows)}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
