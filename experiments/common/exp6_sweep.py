#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 6 driver: idealized head-of-line removal (virtual output queues) and the NoC upper bound.

Same workload and system as Experiments 3/4 (K_e = 1024, exact L32 = 4, 8 KiB striping, in-order DMA,
NI 64, FlooNoC v2 512-bit). Only the router input organisation changes (arch noc_router_mode):
0 FIFO (today), 1 shared-capacity VOQ (an input holds at most 3 flits, as the FIFO), 2 large VOQ
(8 flits per output queue); switch allocation = maximum matching with per-output round robin.
noc_voq_nets: 0 = VOQ on all networks, 1 = wide network only.
Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp4/<config>/3/<point>/ (shared with Exp 4).
Results: experiments/exp6_hol_upper_bound/.
Extra metrics: trace-weighted static bound (busiest link from the run's actual flows and routing,
min with the HBM two-bus bound), eta_static, G_HoL, endpoint idle fraction, latency p50/p95/p99.
"""
import argparse
from collections import defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_sweep as X      # noqa: E402
import exp3_sweep as S      # noqa: E402
import exp4_sweep as F      # noqa: E402
import noc_cdg_check as CDG  # noqa: E402

DEST = X.EXP/'exp6_hol_upper_bound'
LINK_GBPS = 64.0
TCK_NS = 1/1.8                # HBM2E-3600 command clock (two-bus model)

EXP6_CONFIGS = {
    'fifo': {},
    'voq1': {'noc_router_mode': '1'},
    'voq2': {'noc_router_mode': '2'},
    'yx_voq1': {'noc_route_algo': '1', 'noc_router_mode': '1'},
    'xym_voq1': {'noc_route_algo': '2', 'noc_router_mode': '1'},
    'voq1w': {'noc_router_mode': '1', 'noc_voq_nets': '1'},
    'voq2w': {'noc_router_mode': '2', 'noc_voq_nets': '1'},
    'voq2_ni256': {'noc_router_mode': '2', 'noc_outstanding': '256'},
    'fifo_ni256': {'noc_outstanding': '256'},
    'voq1_ni256': {'noc_router_mode': '1', 'noc_outstanding': '256'},
}
F.CONFIGS.update(EXP6_CONFIGS)
RSP_ORDER = {'fifo': 0, 'voq1': 0, 'voq2': 0, 'voq1w': 0, 'voq2w': 0, 'voq2_ni256': 0, 'fifo_ni256': 0, 'voq1_ni256': 0, 'xy': 0,
             'yx': 1, 'yx_voq1': 1, 'xy_mirrored': 1, 'xym_voq1': 1}
BASELINE = {'voq1': 'fifo', 'voq2': 'fifo', 'voq1w': 'fifo', 'voq2w': 'fifo', 'voq2_ni256': 'fifo_ni256', 'voq1_ni256': 'fifo_ni256',
            'yx_voq1': 'yx', 'xym_voq1': 'xy_mirrored'}
LABEL = {'fifo': 'FIFO (today)', 'voq1': 'shared VOQ', 'voq2': 'large VOQ', 'voq1w': 'shared VOQ, wide only',
         'voq2w': 'large VOQ, wide only', 'voq2_ni256': 'large VOQ + NI 256', 'fifo_ni256': 'FIFO + NI 256',
         'voq1_ni256': 'shared VOQ + NI 256', 'yx': 'FIFO, YX',
         'yx_voq1': 'shared VOQ, YX', 'xy_mirrored': 'FIFO, XY-mirrored', 'xym_voq1': 'shared VOQ, XY-mirrored'}


def stage_points(stage):
    pt = F.pt
    if stage == 's1':
        return [(c, pt('C2', t=t)) for c in ('fifo', 'voq1', 'voq2') for t in (0, 1)]
    if stage == 's2':
        return [(c, pt('C2', t=t)) for c in ('yx', 'yx_voq1', 'xy_mirrored', 'xym_voq1') for t in (0, 1)]
    if stage == 's3':
        return [(c, pt('C2', e=e, t=t)) for c in ('fifo', 'voq1') for e in (4, 8) for t in (0, 1)]
    if stage == 's4':
        return ([(c, pt('B', t=t)) for c in ('yx', 'yx_voq1') for t in (0, 1)] +
                [(c, pt('C1', t=t)) for c in ('fifo', 'voq1') for t in (0, 1)] +
                [(c, pt('A', t=0)) for c in ('fifo', 'voq1')])
    if stage == 's5':
        return [(c, pt('C2', t=t)) for c in ('voq1w', 'voq2w') for t in (0, 1)]
    if stage == 'ni':
        return [(c, pt('C2', t=t)) for c in ('fifo_ni256', 'voq1_ni256', 'voq2_ni256') for t in (0, 1)]
    raise ValueError(stage)


STAGES = ('s1', 's2', 's3', 's4', 's5', 'ni')


# ---------------------------------------------------------------- extra metrics
def cluster_pos(c):
    return (c % 4 + 1, c // 4 + 1)


def hbm_pos(n):
    edge, i = divmod(n, 4)
    return [(0, i + 1), (i + 1, 5), (5, i + 1), (i + 1, 0)][edge]


def static_bound(out, order):
    """Trace-weighted static bound (GB/s): busiest channel from the run's actual flows and response
    routing, and the per-endpoint two-bus HBM bound (column bus 8 cycles/entry, row bus 24 cycles
    per touched 8 KiB region)."""
    w = json.loads((out/'workload.json').read_text())
    arch, tb = w['architecture'], w['token_bytes']
    flows = defaultdict(int)
    regions = defaultdict(lambda: defaultdict(int))
    for u in w['users']:
        for a in u['address_indices']:
            addr = a * tb
            n = (addr - arch['hbm_start_base']) // arch['hbm_node_addr_space']
            local = addr - arch['hbm_start_base'] - n * arch['hbm_node_addr_space']
            flows[(n, u['cluster'])] += tb
            regions[n][local // 8192] += 1
    total = sum(flows.values())
    load = defaultdict(int)
    for (n, c), b in flows.items():
        for ch in CDG.path(hbm_pos(n), cluster_pos(c), order):
            load[ch] += b
    link_time = max(load.values()) / LINK_GBPS                       # ns
    hbm_time = max(sum(max(8*k, 24) for k in r.values()) * TCK_NS for r in regions.values())
    return {'bound_link_gbps': total / link_time, 'bound_hbm_gbps': total / hbm_time,
            'bound_gbps': total / max(link_time, hbm_time)}


def endpoint_idle(out, rec):
    r = json.loads((out/'results.json').read_text())['results'][0]
    act = [c for c in r['clusters'] if c['count']]
    b, e = min(c['roi_begin_ns'] for c in act), max(c['roi_end_ns'] for c in act)
    fr = []
    for x in rec['endpoints']:
        db = sqlite3.connect(next((out/'hw-gather/run').glob(f"DRAMSysRecordable{x['node']}_*_ch0.tdb")).resolve().as_uri()+'?mode=ro', uri=True)
        try:
            d = [v[0] for v in db.execute('SELECT SUM(AverageBufferDepth) FROM BufferDepth WHERE Time > ? AND Time <= ? GROUP BY Time',
                                          (b*1e-9, e*1e-9))]
        finally:
            db.close()
        fr.append(float(np.mean(np.array(d) < 2)) if d else float('nan'))
    return float(np.mean(fr))


def metrics(cfg, p, out):
    rec = F.metrics(cfg, p, out)
    rec.update(static_bound(out, RSP_ORDER.get(cfg, 0)))
    rec['endpoint_idle_frac'] = endpoint_idle(out, rec)
    lat = np.concatenate([np.array(x.get('lat_all', []), float) for x in rec['requesters']])
    rec['lat_p50'], rec['lat_p95'], rec['lat_p99'] = (float(np.percentile(lat, q)) for q in (50, 95, 99))
    for x in rec['requesters']:
        x.pop('lat_all', None)
    return rec


# ---------------------------------------------------------------- run
def run_stage(stage, args):
    env = dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2', SSW_TIMEOUT='3600')
    items = stage_points(stage)
    by_cfg = defaultdict(list)
    for c, p in items:
        by_cfg[c].append(p)
    for cfg, pts in by_cfg.items():
        todo = [p for p in pts if not (F.RAW4/cfg/'3'/p['name']/'exp6.json').exists()]
        if not todo:
            continue
        reuse = [p for p in todo if (F.RAW4/cfg/'3'/p['name']/'exp4.json').exists()]
        for p in reuse:                       # Experiment 4 baselines (yx, xy_mirrored): add exp6 metrics only
            out = F.RAW4/cfg/'3'/p['name']
            rec = metrics(cfg, p, out)
            (out/'exp6.json').write_text(json.dumps(rec)+'\n')
            print(f"REUSED {cfg} {p['name']} agg={rec['agg_gbps']:.1f}", flush=True)
        todo = [p for p in todo if p not in reuse]
        if not todo:
            continue
        arch = F.make_arch(cfg)
        X.ARCH, X.RAW = arch, F.RAW4/cfg
        F.build_hw(arch, F.RAW4/cfg/'_hw', env)
        print(f'HW_BUILT {cfg}', flush=True)
        built = []
        for p in todo:
            o = X.RAW/'3'/p['name']
            if (o/'exp2.json').exists():
                (o/'exp2.json').unlink()
            built.append((p, X.build(p, env, args.N)))

        def work(item, cfg=cfg):
            p, out = item
            sd = out/'noc_stats'
            if sd.exists():
                shutil.rmtree(sd)
            sd.mkdir()
            X.run_and_report(out, dict(env, FLOONOC_STATS_DIR=str(sd)))
            rec = metrics(cfg, p, out)
            (out/'exp4.json').write_text(json.dumps(rec)+'\n')
            (out/'exp6.json').write_text(json.dumps(rec)+'\n')
            w = rec['noc'].get('wide', {})
            print(f"DONE {cfg} {p['name']} agg={rec['agg_gbps']:.1f} bound={rec['bound_gbps']:.0f} "
                  f"lat={rec['lat_mean']:.0f}/p99 {rec['lat_p99']:.0f} idle={rec['endpoint_idle_frac']:.2f} "
                  f"wide hol/flit={w.get('hol_per_flit', 0):.2f} down/flit={w.get('blk_down_per_flit', 0):.2f} "
                  f"inflight/req={rec['in_flight_total']/len(rec['requesters']):.0f}", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            for f in [pool.submit(work, it) for it in built]:
                f.result()
    collect()


# ---------------------------------------------------------------- collect
def load_all():
    recs, seen = [], set()
    for st in STAGES:
        for cfg, p in stage_points(st):
            f = F.RAW4/cfg/'3'/p['name']/'exp6.json'
            if f.exists() and (cfg, p['name']) not in seen:
                seen.add((cfg, p['name']))
                recs.append(json.loads(f.read_text()))
    return recs


def collect():
    recs = load_all()
    if not recs:
        return
    DEST.mkdir(parents=True, exist_ok=True)
    base = defaultdict(list)
    for r in recs:
        base[(r['config'], r['org'], r['E'])].append(r['agg_gbps'])
    rows = []
    for r in recs:
        w, q, rs = (r['noc'].get(n, {}) for n in ('wide', 'req', 'rsp'))
        b = BASELINE.get(r['config'])
        bl = np.mean(base[(b, r['org'], r['E'])]) if b and base.get((b, r['org'], r['E'])) else None
        g = (r['agg_gbps'] - bl) / (r['bound_gbps'] - bl) if bl is not None and r['bound_gbps'] > bl else None
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
            'config': r['config'], 'label': LABEL.get(r['config'], r['config']), 'point': r['point'], 'org': r['org'],
            'E': r['E'], 'trial': r['trial'], 'agg_gbps': r['agg_gbps'], 'req_rate_sum_gbps': r['req_rate_sum_gbps'],
            'bound_gbps': r['bound_gbps'], 'bound_link_gbps': r['bound_link_gbps'], 'bound_hbm_gbps': r['bound_hbm_gbps'],
            'eta_static': r['agg_gbps'] / r['bound_gbps'], 'baseline_gbps': bl, 'G_HoL': g,
            'lat_mean_ns': r['lat_mean'], 'lat_p50_ns': r['lat_p50'], 'lat_p95_ns': r['lat_p95'], 'lat_p99_ns': r['lat_p99'],
            'endpoint_idle_frac': r['endpoint_idle_frac'], 'dram_queue_mean': r['queue_depth_mean'],
            'act_per_entry': r['act_per_entry'], 'inflight_per_req': r['in_flight_total'] / len(r['requesters']),
            'wide_link_util_max': w.get('link_util_mean_max'), 'wide_hol_per_flit': w.get('hol_per_flit'),
            'wide_down_per_flit': w.get('blk_down_per_flit'), 'wide_taken_per_flit': w.get('blk_taken_per_flit'),
            'req_hol_per_flit': q.get('hol_per_flit'), 'rsp_hol_per_flit': rs.get('hol_per_flit'),
            'wide_fifo_occ_mean': w.get('fifo_occ_mean'), 'sim_wall_s': r['sim_wall_s']}.items()})
    with (DEST/'results.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for r in recs:
        if r['trial'] == 0:
            pd = DEST/'points'/r['config']/r['point']
            pd.mkdir(parents=True, exist_ok=True)
            F.noc_map(r, pd/'router_map.png')
    plots(rows)
    print(f'COLLECTED {len(rows)} runs -> {DEST}', flush=True)


def m(rows, key, **sel):
    v = [r[key] for r in rows if all(r[k] == x for k, x in sel.items()) and r[key] is not None]
    return (float(np.mean(v)), float(np.min(v)), float(np.max(v))) if v else (np.nan, np.nan, np.nan)


def plots(rows):
    # 1 headline: C2 E16
    cfgs = [c for c in ('fifo', 'voq1', 'voq2', 'voq1w', 'voq2w', 'fifo_ni256', 'voq1_ni256', 'voq2_ni256') if any(r['config'] == c and r['org'] == 'C2' and r['E'] == 16 for r in rows)]
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    x = np.arange(len(cfgs))
    s = [m(rows, 'agg_gbps', config=c, org='C2', E=16) for c in cfgs]
    ax.bar(x, [v[0] for v in s], .6, yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]], capsize=3,
           color=['#7f8c8d'] + ['#2e86ab'] * (len(cfgs) - 1))
    bnd = m(rows, 'bound_gbps', config='fifo', org='C2', E=16)[0]
    ax.axhline(bnd, color='k', ls='--', lw=1, label=f'static bound (trace-weighted) {bnd:.0f}')
    ax.axhline(831.7, color='#16867c', ls=':', lw=1.2, label='local 1:1 (A) 831.7')
    for i, v in enumerate(s):
        ax.text(i, v[0] + 10, f'{v[0]:.0f}', ha='center')
    ax.set_xticks(x, [LABEL[c] for c in cfgs], rotation=12)
    ax.set(ylabel='Aggregate bandwidth (GB/s)', title='C2 all-to-all, E = 16, XY: removing head-of-line blocking (2 trials)')
    ax.legend(); ax.grid(axis='y', alpha=.25)
    fig.savefig(DEST/'headline_c2_e16.png', dpi=150); plt.close(fig)
    # 2 G_HoL vs E (shared VOQ)
    Es = [e for e in (4, 8, 16) if any(r['config'] == 'voq1' and r['org'] == 'C2' and r['E'] == e for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
    for c, col in (('fifo', '#7f8c8d'), ('voq1', '#2e86ab')):
        v = [m(rows, 'agg_gbps', config=c, org='C2', E=e)[0] for e in Es]
        axes[0].plot(Es, v, 'o-', color=col, label=LABEL[c])
    axes[0].plot(Es, [m(rows, 'bound_gbps', config='fifo', org='C2', E=e)[0] for e in Es], 'k--', label='static bound')
    axes[0].set(xlabel='E', ylabel='GB/s', title='C2 bandwidth vs endpoints'); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].bar([str(e) for e in Es], [m(rows, 'G_HoL', config='voq1', org='C2', E=e)[0] for e in Es], color='#2e86ab')
    axes[1].set(xlabel='E', ylabel='G_HoL', title='Share of the gap to the static bound recovered (shared VOQ)', ylim=(0, 1.05))
    axes[1].grid(axis='y', alpha=.25)
    fig.savefig(DEST/'scaling_g_hol.png', dpi=150); plt.close(fig)
    # 3 stall breakdown + endpoint idle + latency
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), layout='constrained')
    x = np.arange(len(cfgs))
    for k, (key, lab, col) in enumerate((('wide_hol_per_flit', 'HoL (head blocked, a free output wanted by a flit behind)', '#8e44ad'),
                                          ('wide_down_per_flit', 'downstream FIFO full', '#c0392b'),
                                          ('wide_taken_per_flit', 'lost arbitration / matching', '#f39c12'))):
        axes[0].bar(x + (k-1)*.27, [m(rows, key, config=c, org='C2', E=16)[0] for c in cfgs], .27, color=col, label=lab)
    axes[0].set(title='Wide network: cycles per flit-hop', ylabel='cycles'); axes[0].legend(fontsize=7)
    axes[1].bar(x, [m(rows, 'endpoint_idle_frac', config=c, org='C2', E=16)[0] for c in cfgs], .6, color='#16867c')
    axes[1].set(title='HBM endpoint idle fraction (queue < 2)', ylim=(0, 1))
    for k, (q, col) in enumerate((('lat_p50_ns', '#2e86ab'), ('lat_p95_ns', '#e67e22'), ('lat_p99_ns', '#c0392b'))):
        axes[2].bar(x + (k-1)*.27, [m(rows, q, config=c, org='C2', E=16)[0] for c in cfgs], .27, color=col, label=q[4:7])
    axes[2].set(title='Row latency (ns)'); axes[2].legend()
    for a in axes:
        a.set_xticks(x, [LABEL[c] for c in cfgs], rotation=20, fontsize=8); a.grid(axis='y', alpha=.25)
    fig.suptitle('C2, E = 16: where cycles go, before and after VOQ')
    fig.savefig(DEST/'diagnostics_c2_e16.png', dpi=150); plt.close(fig)
    # 4 other organizations
    pairs = [('A', 'fifo', 'voq1'), ('B', 'yx', 'yx_voq1'), ('C1', 'fifo', 'voq1'), ('C2', 'fifo', 'voq1'),
             ('C2', 'yx', 'yx_voq1'), ('C2', 'xy_mirrored', 'xym_voq1')]
    pairs = [p for p in pairs if any(r['config'] == p[2] and r['org'] == p[0] and r['E'] == 16 for r in rows)]
    fig, ax = plt.subplots(figsize=(12, 4.6), layout='constrained')
    x = np.arange(len(pairs))
    for k, idx in enumerate((1, 2)):
        ax.bar(x + (k-.5)*.38, [m(rows, 'agg_gbps', config=p[idx], org=p[0], E=16)[0] for p in pairs], .38,
               color='#7f8c8d' if k == 0 else '#2e86ab', label='FIFO' if k == 0 else 'shared VOQ')
    ax.scatter(x, [m(rows, 'bound_gbps', config=p[1], org=p[0], E=16)[0] for p in pairs], marker='_', s=900, color='k', label='static bound')
    ax.set_xticks(x, [f'{p[0]} ({p[1].replace("fifo", "XY").replace("xy_mirrored", "XY-mirr.").upper() if p[1] != "fifo" else "XY"})' for p in pairs])
    ax.set(ylabel='GB/s', title='E = 16: FIFO vs shared VOQ per organization and routing'); ax.legend(); ax.grid(axis='y', alpha=.25)
    fig.savefig(DEST/'organizations_e16.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=(*STAGES, 'collect'))
    ap.add_argument('--N', type=int, default=262144)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--keep-model', action='store_true')
    a = ap.parse_args()
    if a.stage == 'collect':
        collect()
        return
    run_stage(a.stage, a)
    if not a.keep_model:
        F.build_hw(F.BASE_ARCH, F.RAW4/'_restore_hw', dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2'))
        print('HW_RESTORED default', flush=True)


if __name__ == '__main__':
    sys.exit(main())
