#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 3 driver: requester organization, in-order vs out-of-order DMA retirement.

The HBM side is fixed (every endpoint: K_e = 1024 entries, exactly 4 per touched 8 KiB region).
Only who requests which entries changes (org A/B/C1/C2/D, see scripts/sparse_sweep/exp2.py).
Each round uses its own arch file and therefore its own hardware model build:
  inorder  config/arch/sparse_sweep_hbm16_noc512.py      (SoftHier default: reorder buffer)
  ooo      config/arch/sparse_sweep_hbm16_noc512_ooo.py  (idma_ooo_retire = 1)
A round rebuilds the model first (step.sh hw), then builds the points serially and runs them in
a parallel pool. Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp3/<round>/<point>/.
Finished points (exp3.json present) are skipped. `collect` merges both rounds into
experiments/exp3_requester_org/.
"""
import argparse
from collections import defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_sweep as X   # noqa: E402  (shared build / run / per-endpoint metrics)

ARCHS = {'inorder': X.IMPL/'config/arch/sparse_sweep_hbm16_noc512.py',
         'ooo': X.IMPL/'config/arch/sparse_sweep_hbm16_noc512_ooo.py',
         # follow-up check (E = 16, trial 0 only): out-of-order + NoC NI outstanding bursts 64 -> 256
         'ni256': X.IMPL/'config/arch/sparse_sweep_hbm16_noc512_ooo_ni256.py'}
RAW3 = X.IMPL/'build/sparse_sweep/exp3'
DEST = X.EXP/'exp3_requester_org'
ORGS = ('A', 'B', 'C1', 'C2', 'D')
ORG_LABEL = {'A': 'A local 1:1', 'B': 'B remote 1:1', 'C1': 'C1 all-to-all, interleaved',
             'C2': 'C2 all-to-all, grouped', 'D': 'D single requester (C5)'}
ORG_COL = {'A': '#16867c', 'B': '#2e86ab', 'C1': '#c0392b', 'C2': '#e67e22', 'D': '#7f8c8d'}
ISO_L4 = 52.09   # 2B isolated C0-W0 bandwidth at exact L32 = 4 (GB/s)
SLOTS = 256      # AXI backend burst slots per DMA
EV = re.compile(r'/chip/cluster_(\d+)/idma/axi_read/trace\s*\] (SLOT_ISSUE|ROB_ARRIVE|ROB_RELEASE|SLOT_FREE) id=(\d+).* cycle=(\d+)')


def points():
    out = []
    for org in ORGS:
        for e in ((4, 16) if org == 'D' else (4, 8, 16)):
            for t in range(1 if org == 'D' else 2):
                out.append(dict(name=f'{org}_E{e}/t{t}', exp='3', org=org, l32=4, C=1, E=e, K=1024, trial=t,
                                gran='region', assign=org, extra=f'        self.org = "{org}"\n'))
    return out


def requester_metrics(out, clusters):
    """Per-requester DMA statistics from the SLOT_/ROB_ trace lines (1 cycle = 1 ns)."""
    ev = defaultdict(lambda: defaultdict(dict))   # cluster -> slot id -> open burst
    bursts = defaultdict(list)                    # cluster -> [(issue, arrive, release, free)]
    with (out/'hw-gather/run/simulation.log').open(errors='replace') as f:
        for line in f:
            if 'axi_read/trace' not in line:
                continue
            m = EV.search(line)
            if not m:
                continue
            c, kind, sid, cyc = int(m[1]), m[2], int(m[3]), int(m[4])
            b = ev[c][sid]
            if kind == 'SLOT_ISSUE':
                b.clear(); b['i'] = cyc
            elif kind == 'ROB_ARRIVE':
                b['a'] = cyc
            elif kind == 'ROB_RELEASE':
                b['r'] = cyc
            elif 'i' in b:
                bursts[c].append((b['i'], b.get('a', cyc), b.get('r', b.get('a', cyc)), cyc)); b.clear()
    per = []
    for c in clusters:
        bs = np.array(bursts.get(c['cluster'], []), dtype=float)
        if not len(bs):
            continue
        dur = c['roi_end_ns'] - c['roi_begin_ns']
        lat, hold, life = bs[:, 1]-bs[:, 0], bs[:, 2]-bs[:, 1], bs[:, 3]-bs[:, 0]
        # occupancy sweep: +1 at issue, -1 at free
        t = np.concatenate([bs[:, 0], bs[:, 3]]); d = np.concatenate([np.ones(len(bs)), -np.ones(len(bs))])
        o = np.lexsort((d, t)); t, occ = t[o], np.cumsum(d[o])
        full = float(np.sum(np.diff(t)[occ[:-1] >= SLOTS])) / dur
        per.append({'cluster': c['cluster'], 'bursts': len(bs), 'dur_ns': dur,
                    'lat_mean': float(lat.mean()), 'lat_p50': float(np.median(lat)), 'lat_p95': float(np.percentile(lat, 95)),
                    'lat_max': float(lat.max()), 'lat_p99': float(np.percentile(lat, 99)), 'lat_all': lat.astype(int).tolist(),
                    'hold_mean': float(hold.mean()), 'hold_p95': float(np.percentile(hold, 95)),
                    'in_flight_mean': float(lat.sum()/dur),          # Little's law: rows between issue and arrival
                    'slots_mean': float(life.sum()/dur), 'slots_max': int(occ.max()), 'slots_full_frac': full,
                    'lat_hist': np.histogram(lat, bins=np.arange(0, 3001, 25))[0].tolist()})
    return per


def queue_depth(out, nodes, begin, end):
    """Mean DRAMSys controller queue depth per endpoint (sum over the 64 bank buffers, ROI windows)."""
    res = {}
    for n in nodes:
        db = sqlite3.connect(next((out/'hw-gather/run').glob(f'DRAMSysRecordable{n}_*_ch0.tdb')).resolve().as_uri()+'?mode=ro', uri=True)
        try:
            rows = db.execute('SELECT Time, SUM(AverageBufferDepth) FROM BufferDepth WHERE Time > ? AND Time <= ? GROUP BY Time',
                              (begin*1e-9, end*1e-9)).fetchall()
        finally:
            db.close()
        res[n] = float(np.mean([r[1] for r in rows])) if rows else 0.0
    return res


def metrics(p, out):
    rec = X.metrics(p, out)
    res = json.loads((out/'results.json').read_text())
    r = res['results'][0]
    active = [c for c in r['clusters'] if c['count']]
    begin, end = min(c['roi_begin_ns'] for c in active), max(c['roi_end_ns'] for c in active)
    span = end - begin
    q = queue_depth(out, [x.get('recording', x['node']) for x in rec['endpoints']], begin, end)
    for x in rec['endpoints']:
        x['queue_depth'] = q[x.get('recording', x['node'])]
    req = requester_metrics(out, active)
    ret = r['noc_return_edges']; reqe = r['noc_edges']
    tot = sum(e['bytes'] for e in ret)
    rec.update({'org': p['org'], 'requesters': req,
                'hot_return_link_gbps': max(e['bytes'] for e in ret)/span if ret else 0,
                'hot_request_link_reqs': max(e['requests'] for e in reqe) if reqe else 0,
                'mesh_hops_per_byte': tot / r['read_bytes'],
                'queue_depth_mean': float(np.mean(list(q.values()))),
                'in_flight_total': sum(x['in_flight_mean'] for x in req),
                'lat_mean': float(np.average([x['lat_mean'] for x in req], weights=[x['bursts'] for x in req])),
                'hold_mean': float(np.average([x['hold_mean'] for x in req], weights=[x['bursts'] for x in req])),
                'slots_max': max(x['slots_max'] for x in req),
                'slots_full_frac_max': max(x['slots_full_frac'] for x in req)})
    return rec


def run_round(rnd, args):
    env = dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2')
    X.ARCH, X.RAW = ARCHS[rnd], RAW3/rnd
    pts = points()
    if args.only:
        pts = [p for p in pts if any(s in p['name'] for s in args.only)]
    if not args.skip_hw:
        hw = RAW3/rnd/'_hw'; hw.mkdir(parents=True, exist_ok=True)
        with (hw/'hw.log').open('w') as log:
            subprocess.run(['bash', str(X.STEP), 'hw'], env=dict(env, SSW_OUTPUT=str(hw), SSW_ARCH=str(X.ARCH), SSW_KERNEL='x'),
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f'HW_BUILT {rnd}', flush=True)
    built = []
    for i, p in enumerate(pts):
        if (X.RAW/'3'/p['name']/'exp3.json').exists():
            continue
        o = X.RAW/'3'/p['name']
        if (o/'exp2.json').exists():
            (o/'exp2.json').unlink()
        out = X.build(p, env, args.N)
        built.append((p, out))
        print(f'BUILT {rnd} {p["name"]} ({i+1}/{len(pts)})', flush=True)

    def work(item):
        p, out = item
        X.run_and_report(out, env)
        rec = metrics(p, out)
        rec['round'] = rnd
        (out/'exp3.json').write_text(json.dumps(rec)+'\n')
        print(f"DONE {rnd} {p['name']} agg={rec['agg_gbps']:.1f}GB/s inflight={rec['in_flight_total']:.0f} "
              f"lat={rec['lat_mean']:.0f}ns hold={rec['hold_mean']:.0f}ns q={rec['queue_depth_mean']:.1f}", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for f in [pool.submit(work, it) for it in built]:
            f.result()
    print(f'ROUND_DONE {rnd}', flush=True)


def load():
    recs = []
    for rnd in ARCHS:
        for p in points():
            f = RAW3/rnd/'3'/p['name']/'exp3.json'
            if f.exists():
                recs.append(json.loads(f.read_text()))
    return recs


def collect():
    recs = load()
    DEST.mkdir(parents=True, exist_ok=True)
    base = {(r['E'], r['trial']): r['agg_gbps'] for r in recs if r['org'] == 'A' and r['round'] == 'inorder'}
    rows, eprows, rqrows = [], [], []
    for r in recs:
        eps, rq = r['endpoints'], r['requesters']
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
            'round': r['round'], 'point': r['point'], 'org': r['org'], 'E': r['E'], 'trial': r['trial'],
            'requesters': len(rq), 'K_total': r['K_total'], 'span_ns': r['span_ns'], 'agg_gbps': r['agg_gbps'],
            'eta_org_vs_A_inorder': r['agg_gbps']/base[(r['E'], r['trial'] if (r['E'], r['trial']) in base else 0)],
            'req_rate_sum_gbps': sum(x['bursts']*256/x['dur_ns'] for x in rq),   # each requester's own rate, summed
            'req_dur_min_ns': min(x['dur_ns'] for x in rq), 'req_dur_max_ns': max(x['dur_ns'] for x in rq),
            'bound_gbps': r['E']*ISO_L4, 'L32_e_min': min(x['L32_e'] for x in eps), 'L32_e_max': max(x['L32_e'] for x in eps),
            'act_per_entry': r['act_per_entry'], 'per_endpoint_gbps_min': min(x['gbps'] for x in eps),
            'per_endpoint_gbps_max': max(x['gbps'] for x in eps), 'bus_util_pct_mean': float(np.mean([x['bus_util_pct'] for x in eps])),
            'queue_depth_mean': r['queue_depth_mean'], 'rows_in_flight_total': r['in_flight_total'],
            'rows_in_flight_per_req': r['in_flight_total']/len(rq), 'lat_mean_ns': r['lat_mean'],
            'lat_p95_ns_max': max(x['lat_p95'] for x in rq), 'rob_hold_mean_ns': r['hold_mean'],
            'slots_max': r['slots_max'], 'slots_full_frac_max': r['slots_full_frac_max'],
            'hot_return_link_gbps': r['hot_return_link_gbps'],
            'hot_return_link_busy_frac': r['hot_return_link_gbps']/64,   # 512-bit link = 64 GB/s
            'mesh_hops_per_byte': r['mesh_hops_per_byte'],
            'issuer_spread_ns': r['issuer_spread_ns'], 'sim_wall_s': r['sim_wall_s']}.items()})
        for x in eps:
            eprows.append({'round': r['round'], 'point': r['point'], **{k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in x.items() if k in ('node', 'label', 'K_e', 'L32_e', 'act_per_entry', 'gbps', 'bus_util_pct', 'queue_depth')}})
        for x in rq:
            rqrows.append({'round': r['round'], 'point': r['point'], **{k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in x.items() if k not in ('lat_hist', 'lat_all')}})
        pd = DEST/'points'/r['round']/r['point']
        pd.mkdir(parents=True, exist_ok=True)
        for png in ('noc_hw_gather.png', 'hbm_nodes.png'):
            src = RAW3/r['round']/'3'/r['point']/png
            if src.exists():
                shutil.copy2(src, pd/png)
    for name, rr in (('results.csv', rows), ('endpoints.csv', eprows), ('requesters.csv', rqrows)):
        with (DEST/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    plots(recs)
    print(f'COLLECTED {len(recs)} runs -> {DEST}', flush=True)


def stat(recs, key, **sel):
    v = [r[key] for r in recs if all(r[k] == x for k, x in sel.items())]
    return (np.mean(v), np.min(v), np.max(v)) if v else (np.nan, np.nan, np.nan)


def plots(recs):
    Es, rounds = (4, 8, 16), ('inorder', 'ooo')
    rlab = {'inorder': 'in-order retirement (baseline)', 'ooo': 'out-of-order retirement'}
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout='constrained', sharey=True)
    x = np.arange(len(Es))
    for a, rnd in zip(axes, rounds):
        for i, org in enumerate(ORGS):
            s = [stat(recs, 'agg_gbps', org=org, E=e, round=rnd) for e in Es]
            a.bar(x + (i-2)*.17, [v[0] for v in s], .17, yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]],
                  capsize=2, color=ORG_COL[org], label=ORG_LABEL[org])
        for j, e in enumerate(Es):
            a.plot([j-.45, j+.45], [e*ISO_L4]*2, 'k:', lw=1)
        a.set_xticks(x, [f'E = {e}' for e in Es]); a.grid(axis='y', alpha=.25)
        a.set_title(rlab[rnd])
    axes[0].set_ylabel('Aggregate useful bandwidth (GB/s)'); axes[0].legend(fontsize=8)
    fig.suptitle('Requester organization, same HBM load (K_e = 1024, L32 = 4 on every endpoint); dotted: E × 52.1 GB/s')
    fig.savefig(DEST/'bw_by_org.png', dpi=150); plt.close(fig)

    keys = (('agg_gbps', 'Aggregate bandwidth (GB/s)'), ('in_flight_total', 'Rows in flight, all requesters (mean)'),
            ('lat_mean', 'Mean row latency, issue to arrival (ns)'), ('hold_mean', 'Mean reorder-buffer hold (ns)'),
            ('queue_depth_mean', 'Mean DRAM controller queue depth'), ('hot_return_link_gbps', 'Hottest return link (GB/s)'))
    for e in Es:
        fig, axes = plt.subplots(2, 3, figsize=(17, 8), layout='constrained')
        orgs = [o for o in ORGS if any(r['org'] == o and r['E'] == e for r in recs)]
        x = np.arange(len(orgs))
        for a, (k, lab) in zip(axes.flat, keys):
            for i, rnd in enumerate(rounds):
                s = [stat(recs, k, org=o, E=e, round=rnd) for o in orgs]
                a.bar(x + (i-.5)*.38, [v[0] for v in s], .38, color=[ORG_COL[o] for o in orgs], alpha=1 if i == 0 else .55,
                      hatch=None if i == 0 else '//', edgecolor='k', lw=.4, label=rlab[rnd])
            a.set_xticks(x, orgs); a.set_title(lab, fontsize=10); a.grid(axis='y', alpha=.25)
        axes[0, 0].legend(fontsize=8)
        axes[1, 2].axhline(64, color='#888', ls=':', lw=1)
        fig.suptitle(f'Requester-side and memory-side diagnostics, E = {e} (solid: in-order, hatched: out-of-order)')
        fig.savefig(DEST/f'diagnostics_E{e}.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), layout='constrained', sharey=True)
    edges = np.arange(0, 3001, 25)
    for a, rnd in zip(axes, rounds):
        for org in ORGS:
            sel = [r for r in recs if r['org'] == org and r['E'] == 16 and r['round'] == rnd and r['trial'] == 0]
            if not sel:
                continue
            h = np.sum([x['lat_hist'] for x in sel[0]['requesters']], axis=0)
            a.plot(edges[1:], np.cumsum(h)/h.sum(), color=ORG_COL[org], label=ORG_LABEL[org])
        a.set(xlabel='Row latency, issue to arrival (ns)', title=f'E = 16, trial 0, {rlab[rnd]}'); a.grid(alpha=.25)
    axes[0].set_ylabel('Fraction of rows (CDF)'); axes[0].legend(fontsize=8)
    fig.savefig(DEST/'latency_cdf_E16.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('round', choices=(*ARCHS, 'collect'))
    ap.add_argument('--N', type=int, default=262144)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--skip-hw', action='store_true', help='do not rebuild the hardware model first')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.round != 'collect':
        run_round(a.round, a)
    collect()


if __name__ == '__main__':
    sys.exit(main())
