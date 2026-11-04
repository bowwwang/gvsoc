#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mesh scaling experiment: 4x4 -> 8x8 -> 16x16 clusters, HBM channels on the perimeter (4N).

Same per-channel workload as Experiments 2/3 (K_e = 1024, exact L32 = 4, 8 KiB striping, context 16,384
entries per channel). Organizations (kernel `org`): A = local 1:1 (minimum-distance pairing, only the
paired clusters active), C2 = all-to-all among the paired clusters (rotating schedule, one requester
per channel at a time), CA = all-to-all among all N^2 clusters (whole regions per cluster and channel,
staggered start). Configs set the mesh size (arch num_cluster_x/y, hbm_chan_placement).
Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp7/<config>/3/<point>/.
Results: experiments/exp7_mesh_scaling/.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_sweep as X      # noqa: E402
import exp3_sweep as S      # noqa: E402
import exp4_sweep as F      # noqa: E402
import meshgeom as G        # noqa: E402

BASE_ARCH = X.IMPL/'config/arch/sparse_sweep_hbm16_noc512.py'
RAW7 = X.IMPL/'build/sparse_sweep/exp7'
DEST = X.EXP/'exp7_mesh_scaling'
CHAN_PER_KE = 16384          # context entries per channel


def mesh_cfg(n, **extra):
    d = {'num_cluster_x': str(n), 'num_cluster_y': str(n), 'hbm_chan_placement': f'[{n},{n},{n},{n}]'}
    d.update(extra)
    return d


MEM3D = dict(mem3d_enable='1', mem3d_type='"HBM2E-3600.json"', mem3d_addr_base='0x10000000000', mem3d_node_space='0xc0000000')
CONFIGS = {
    'm4': mesh_cfg(4), 'm8': mesh_cfg(8), 'm16': mesh_cfg(16),
    'm8_voq1': mesh_cfg(8, noc_router_mode='1'),
    # 3D (mem-on-logic): the same perimeter chip plus one HBM2E stacked channel per cluster (N^2 channels);
    # the edge channels stay in the chip and idle (fairness audit in analyze.py)
    'm4_3d': mesh_cfg(4, **MEM3D), 'm8_3d': mesh_cfg(8, **MEM3D),
    # 16 x 16: same DRAM timing, lighter DRAMSys recording (idle edge channels: no database; stacked
    # channels: 1500-clock statistics windows) - the full recording reached 11.5 GB RSS at 2.8 ms
    'm16_3d': mesh_cfg(16, **dict(MEM3D, mem3d_type='"HBM2E-3600-nowin.json"'), hbm_type='"HBM2E-3600-norec.json"'),
    'm4_3d_lr': mesh_cfg(4, **dict(MEM3D, mem3d_type='"HBM2E-3600-nowin.json"'), hbm_type='"HBM2E-3600-norec.json"'),
}
MESH = {'m4': 4, 'm8': 8, 'm16': 16, 'm8_voq1': 8, 'm4_3d': 4, 'm8_3d': 8, 'm16_3d': 16, 'm4_3d_lr': 4}


def pt(org, n, t=0):
    e = 4 * n
    p = F.pt(org, e=e, t=t)
    p['name'] = f'{org}_N{n}/t{t}'
    p['mesh'] = n
    p['context'] = CHAN_PER_KE * e
    return p


def pt3d(org, n, t=0):
    """3D point: every cluster owns a stacked channel, so E = N^2 (A = local 1:1 on all clusters,
    CA = all-to-all among all clusters, whole regions per (cluster, channel), staggered start)."""
    e = n * n
    p = F.pt(org, e=e, t=t)
    p['name'] = f'{org}_N{n}_3d/t{t}'
    p['mesh'], p['memory'], p['context'] = n, 'mem3d', CHAN_PER_KE * e
    p['extra'] += '        self.memory = "mem3d"\n'
    return p


def stage_points(stage):
    if stage == 'm8_3d_pilot':
        return [('m8_3d', pt3d('A', 8, 0))]
    if stage == 'm8_3d':
        return [('m8_3d', pt3d(o, 8, t)) for o in ('A', 'CA') for t in (0, 1)]
    if stage == 'm16_3d_pilot':
        return [('m16_3d', pt3d('A', 16, 0))]
    if stage == 'm16_3d':
        return [('m16_3d', pt3d(o, 16, 0)) for o in ('A', 'CA')]
    if stage == 'm4_3d_lr':   # recording-variant check: must reproduce the 4x4 local 832 GB/s
        return [('m4_3d_lr', pt3d('A', 4, 0))]
    if stage == 'm4_3d':   # 4x4 in this harness (= exp8 local / a2a CA on the 4x4 chip)
        return [('m4_3d', pt3d(o, 4, t)) for o in ('A', 'CA') for t in (0, 1)]
    if stage == 'm4':      # 4x4 anchor in the same harness (pairing = the Experiment 2 PAIRS table)
        return [('m4', pt(o, 4, t)) for o in ('A', 'C2', 'CA') for t in (0, 1)]
    if stage == 'pilot':
        return [('m8', pt('A', 8, 0))]
    if stage == 'm8':
        return [('m8', pt(o, 8, t)) for o in ('A', 'C2', 'CA') for t in (0, 1)]
    if stage == 'm16pilot':
        return [('m16', pt('A', 16, 0))]
    if stage == 'm16':
        return [('m16', pt(o, 16, 0)) for o in ('A', 'C2', 'CA')]
    if stage == 'm16a2a':
        return [('m16', pt(o, 16, 0)) for o in ('C2', 'CA')]
    if stage == 'voq':
        return [('m8_voq1', pt(o, 8, 0)) for o in ('C2', 'CA')]
    raise ValueError(stage)


STAGES = ('m4', 'pilot', 'm8', 'm16pilot', 'm16', 'm16a2a', 'voq', 'm4_3d', 'm8_3d_pilot', 'm8_3d', 'm16_3d_pilot', 'm16_3d', 'm4_3d_lr')


def make_arch(cfg):
    text = BASE_ARCH.read_text()
    for attr, lit in CONFIGS[cfg].items():
        line = f'        self.{attr:<24}= {lit}'   # no trailing comment: the SDK header generator copies it for list values
        pat = re.compile(rf'^\s*self\.{attr}\s*=.*$', re.M)
        text = pat.sub(line, text) if pat.search(text) else text.replace('        self.noc_outstanding', line + '\n        self.noc_outstanding', 1)
    out = RAW7/cfg/'arch.py'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


# ---------------------------------------------------------------- metrics
def entry_owner(w):
    """(node, entry) -> requesting cluster; per-(node, cluster) bytes; per-node region counts. Nodes are
    indices into the run's endpoint layout (edge HBM or stacked channels)."""
    a, tb, base = w['architecture'], w['token_bytes'], w.get('gather_base', 0)
    layout = w['hbm_node_layout']
    starts = [nd['base'] for nd in layout]
    sizes = [nd.get('size', a['hbm_node_addr_space']) for nd in layout]
    own, flows, regions = {}, defaultdict(int), defaultdict(lambda: defaultdict(int))
    for u in w['users']:
        for idx in u['address_indices']:
            addr = base + idx * tb
            node = next(i for i, (b, sz) in enumerate(zip(starts, sizes)) if b <= addr < b + sz)
            local = addr - starts[node]
            own[(node, local // tb)] = u['cluster']
            flows[(node, u['cluster'])] += tb
            regions[node][local // 8192] += 1
    return own, flows, regions


def request_order(out, w, own):
    """Per channel: share of consecutive arrivals from a different cluster, share of regions whose
    entries arrive split by other requests (DRAMSys Transactions, first 32 B read of each entry)."""
    tb = w['token_bytes']
    rec2node = {nd.get('recording', nd['id']): nd['id'] for nd in w['hbm_node_layout']}
    sw, sp = [], []
    for f in sorted((out/'hw-gather/run').glob('DRAMSysRecordable*_ch0.tdb')):
        recording = int(re.search(r'Recordable(\d+)_', f.name)[1])
        if recording not in rec2node:     # the idle memory's recordings
            continue
        node = rec2node[recording]
        db = sqlite3.connect(f.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            rows = db.execute("SELECT Address, TimeOfGeneration FROM Transactions WHERE Command='R' ORDER BY TimeOfGeneration, ID").fetchall()
        finally:
            db.close()
        first = {}
        for ad, t in rows:
            first.setdefault(ad // tb, t)
        order = sorted(first, key=first.get)
        o = [own.get((node, e), -1) for e in order]
        if len(o) < 2:
            continue
        sw.append(np.mean([o[i] != o[i - 1] for i in range(1, len(o))]))
        pos = defaultdict(list)
        for i, e in enumerate(order):
            pos[e // 32].append(i)
        sp.append(np.mean([max(v) - min(v) != len(v) - 1 for v in pos.values()]))
    return float(np.mean(sw)), float(np.mean(sp))


def endpoint_idle(out, rec, begin, end):
    """Mean over the endpoints of the fraction of the window in which the channel is idle. With
    windowed statistics (BufferDepth): windows whose summed buffer depth is below 2. Without them
    (EnableWindowing off, large meshes): the window time not covered by any read data strobe."""
    fr = []
    for x in rec['endpoints']:
        f = next((out/'hw-gather/run').glob(f"DRAMSysRecordable{x.get('recording', x['node'])}_*_ch0.tdb"))
        db = sqlite3.connect(f.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            d = [v[0] for v in db.execute('SELECT SUM(AverageBufferDepth) FROM BufferDepth WHERE Time > ? AND Time <= ? GROUP BY Time',
                                          (begin * 1e-9, end * 1e-9))]
            if d:
                fr.append(float(np.mean(np.array(d) < 2)))
                continue
            strobes = db.execute('''SELECT DataStrobeBegin, DataStrobeEnd FROM Phases WHERE PhaseName IN ('RD','RDA')
                                    AND DataStrobeBegin >= ? AND DataStrobeEnd <= ? ORDER BY DataStrobeBegin''',
                                 (begin * 1000, end * 1000 + 1000)).fetchall()
        finally:
            db.close()
        busy, cur_b, cur_e = 0, None, None
        for b, e in strobes:
            if cur_e is None or b > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_b
                cur_b, cur_e = b, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            busy += cur_e - cur_b
        fr.append(1 - busy / ((end - begin) * 1000))
    return float(np.mean(fr))


def metrics(cfg, p, out):
    rec = S.metrics(p, out)
    w = json.loads((out/'workload.json').read_text())
    n = w['architecture']['num_cluster_x']
    r = json.loads((out/'results.json').read_text())['results'][0]
    act = [c for c in r['clusters'] if c['count']]
    begin, end = min(c['roi_begin_ns'] for c in act), max(c['roi_end_ns'] for c in act)
    own, flows, regions = entry_owner(w)
    memory = w.get('memory', 'hbm')
    link = G.static_bound([(nd, c, b) for (nd, c), b in flows.items()], n, memory=memory)
    hbm_time = max(sum(max(8 * k, 24) for k in reg.values()) / 1.8 for reg in regions.values())
    total = sum(flows.values())
    switch, split = request_order(out, w, own)
    lat = np.concatenate([np.array(x.get('lat_all', []), float) for x in rec['requesters']])
    for x in rec['requesters']:
        x.pop('lat_all', None)
    sd = out/'noc_stats'
    noc = F.noc_stats(out, begin, end) if sd.exists() and any(sd.iterdir()) else {}
    rec.update(config=cfg, org=p['org'], mesh=n, memory=memory, channels=len(rec['endpoints']), clusters=n * n,
               requesters=len(act), bound_link_gbps=link, bound_hbm_gbps=total / hbm_time,
               bound_gbps=min(link, total / hbm_time), endpoint_idle_frac=endpoint_idle(out, rec, begin, end),
               order_switch=switch, order_split=split, lat_p50=float(np.percentile(lat, 50)),
               lat_p99=float(np.percentile(lat, 99)), noc=noc,
               req_rate_sum_gbps=sum(x['bursts'] * 256 / x['dur_ns'] for x in rec['requesters']))
    return rec


# ---------------------------------------------------------------- run
def run_stage(stage, args):
    env = dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2', SSW_TIMEOUT=str(args.timeout))
    by_cfg = defaultdict(list)
    for c, p in stage_points(stage):
        by_cfg[c].append(p)
    for cfg, pts in by_cfg.items():
        todo = [p for p in pts if not (RAW7/cfg/'3'/p['name']/'exp7.json').exists()]
        if not todo:
            continue
        arch = make_arch(cfg)
        X.ARCH, X.RAW = arch, RAW7/cfg
        if args.skip_hw:      # the installed model must already be this config (no other stage may rebuild it)
            print(f'HW_REUSED {cfg}', flush=True)
        else:
            F.build_hw(arch, RAW7/cfg/'_hw', env)
            print(f'HW_BUILT {cfg}', flush=True)
        built = []
        for p in todo:
            o = X.RAW/'3'/p['name']
            if (o/'exp2.json').exists():
                (o/'exp2.json').unlink()
            built.append((p, X.build(p, env, p['context'])))
            print(f'BUILT {cfg} {p["name"]}', flush=True)

        def work(item, cfg=cfg):
            p, out = item
            sd = out/'noc_stats'
            if sd.exists():
                shutil.rmtree(sd)
            sd.mkdir()
            run_env = dict(env, FLOONOC_STATS_DIR=str(sd)) if args.stats else env
            X.run_and_report(out, run_env)
            rec = metrics(cfg, p, out)
            (out/'exp7.json').write_text(json.dumps(rec) + '\n')
            print(f"DONE {cfg} {p['name']} agg={rec['agg_gbps']:.1f} per-ch={rec['agg_gbps']/rec['channels']:.1f} "
                  f"bound={rec['bound_gbps']:.0f} idle={rec['endpoint_idle_frac']:.2f} switch={rec['order_switch']:.3f} "
                  f"split={rec['order_split']:.3f} act={rec['act_per_entry']:.2f} wall={rec['sim_wall_s']:.0f}s", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            for f in [pool.submit(work, it) for it in built]:
                f.result()
    collect()


def collect():
    rows, seen = [], set()
    for st in STAGES:
        for cfg, p in stage_points(st):
            f = RAW7/cfg/'3'/p['name']/'exp7.json'
            if f.exists() and (cfg, p['name']) not in seen:
                seen.add((cfg, p['name']))
                r = json.loads(f.read_text())
                rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
                    'config': cfg, 'point': r['point'], 'org': r['org'], 'memory': r.get('memory', 'hbm'), 'mesh': r['mesh'], 'clusters': r['clusters'],
                    'channels': r['channels'], 'requesters': r['requesters'], 'trial': r['trial'],
                    'agg_gbps': r['agg_gbps'], 'per_channel_gbps': r['agg_gbps'] / r['channels'],
                    'local_prediction_gbps': 52.0 * r['channels'], 'share_of_prediction': r['agg_gbps'] / (52.0 * r['channels']),
                    'bound_gbps': r['bound_gbps'], 'bound_link_gbps': r['bound_link_gbps'], 'bound_hbm_gbps': r['bound_hbm_gbps'],
                    'eta_static': r['agg_gbps'] / r['bound_gbps'], 'req_rate_sum_gbps': r['req_rate_sum_gbps'],
                    'endpoint_idle_frac': r['endpoint_idle_frac'], 'order_switch': r['order_switch'], 'order_split': r['order_split'],
                    'mesh_bytes_per_useful_byte': r.get('mesh_hops_per_byte'),
                    'act_per_entry': r['act_per_entry'], 'lat_mean_ns': r['lat_mean'], 'lat_p50_ns': r['lat_p50'],
                    'lat_p99_ns': r['lat_p99'], 'span_ns': r['span_ns'], 'sim_wall_s': r['sim_wall_s']}.items()})
    # Rows of points that have no local raw results (e.g. the 2D mesh points produced in the 2D clone)
    # are kept from the existing CSV; a re-collected (config, point) replaces its old row.
    kept = []
    if (DEST/'results.csv').exists():
        with (DEST/'results.csv').open(newline='') as fh:
            kept = [r for r in csv.DictReader(fh) if (r['config'], r['point']) not in seen]
    rows = kept + rows
    if not rows:
        return
    DEST.mkdir(parents=True, exist_ok=True)
    fields = list(rows[-1])
    fields += [k for r in rows for k in r if k not in fields]
    with (DEST/'results.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval=''); wr.writeheader(); wr.writerows(rows)
    print(f'COLLECTED {len(rows)} runs ({len(kept)} kept from the previous CSV) -> {DEST}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=(*STAGES, 'collect'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--timeout', type=int, default=14400)
    ap.add_argument('--stats', action='store_true', help='enable router statistics (FLOONOC_STATS_DIR)')
    ap.add_argument('--keep-model', action='store_true')
    ap.add_argument('--skip-hw', action='store_true', help='reuse the installed model (must match the config)')
    a = ap.parse_args()
    if a.stage == 'collect':
        collect()
        return
    run_stage(a.stage, a)
    if not a.keep_model:
        F.build_hw(BASE_ARCH, RAW7/'_restore_hw', dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2'))
        print('HW_RESTORED default', flush=True)


if __name__ == '__main__':
    sys.exit(main())
