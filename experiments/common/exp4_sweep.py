#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 4 driver: recovering distributed sparse-gather throughput.

Same HBM work as Experiment 3 (K_e = 1024, exact L32 = 4, 8 KiB striping, same traces). One
*config* = one hardware model (arch variant: routing order, router FIFO depth, NI limit, ...).
Configs are built one after another (each rebuilds the installed model); the points of a config
run in a parallel pool. Every run writes FlooNoC router statistics (FLOONOC_STATS_DIR, see
pulp/floonoc_v2/floonoc_router_v2.cpp) that are summarised over the measurement window.
Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp4/<config>/3/<point>/.
Results: experiments/exp4_noc_recovery/<stage>/. The default in-order model is reinstalled at the end.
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
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_sweep as X   # noqa: E402
import exp3_sweep as S   # noqa: E402

BASE_ARCH = X.IMPL/'config/arch/sparse_sweep_hbm16_noc512.py'
RAW4 = X.IMPL/'build/sparse_sweep/exp4'
DEST = X.EXP/'exp4_noc_recovery'
NETS = ('req', 'rsp', 'wide')
DIRS = ('right', 'left', 'up', 'down', 'local')
A_REF = {64: 831.7, 256: 894.1}   # Experiment 3 local 1:1 at E = 16 (GB/s)

# Arch overrides per config (attribute -> python literal). noc_route_algo: 0 xy, 1 yx, 2 xy_mirrored, 3 yx_mirrored. Base: in-order DMA, NI 64, XY, FIFO 2.
CONFIGS = {
    'xy': {},
    'yx': {'noc_route_algo': '1'},
    'xy_mirrored': {'noc_route_algo': '2'},
    'yx_mirrored': {'noc_route_algo': '3'},
}
for _r in ('xy', 'yx', 'xy_mirrored', 'yx_mirrored'):
    for _q in (4, 8, 16):
        CONFIGS[f'{_r}_q{_q}'] = dict(CONFIGS[_r], noc_router_input_queue_size=str(_q))


def pt(org, e=16, t=0, d=None, nd=None, b=None):
    desc = f'_nd{nd}_b{b}' if nd else ''
    name = f'{org}{d if d else ""}_E{e}{desc}/t{t}'
    extra = f'        self.org = "{org}"\n' + (f'        self.dconc = {d}\n' if d else '')
    if nd:
        extra += f'        self.ndesc = {nd}\n        self.batch = {b}\n'
    return dict(name=name, exp='3', org=org, dconc=d, ndesc=nd or 2, batch=b or 128, l32=4, C=1, E=e, K=1024,
                trial=t, gran='region', assign=org, extra=extra)


P4A = ((2, 128), (4, 64), (8, 32), (16, 16))


def stage_points(stage, args):
    """(config, point) pairs of one stage."""
    if stage == 'p0':        # instrumentation, XY baseline
        return [('xy', pt(o)) for o in ('A', 'B', 'C1', 'C2')]
    if stage == 'p3a':       # destination concurrency, XY
        return [('xy', pt('CD', t=t, d=d)) for d in (1, 2, 4, 8, 16) for t in (0, 1)]
    if stage == 'p1':        # routing order (FlooNoC route_algo_e)
        return [(c, pt(o, t=t)) for c in ('xy', 'yx', 'xy_mirrored', 'yx_mirrored')
                for o in ('A', 'B', 'C2') for t in (0, 1)]
    if stage == 'p2a':       # router input FIFO depth under the chosen route
        r = args.route
        return [(f'{r}_q{q}' if q != 2 else r, pt(o, t=t)) for q in (2, 4, 8, 16)
                for o in ('A', 'B', 'C2') for t in ((0, 1) if o == 'C2' else (0,))]
    if stage == 'p4a':       # descriptors in flight x rows per descriptor (C1, XY)
        # All keep nd x b = 256 rows (= the AXI backend's burst slots). Settings with more rows
        # offered than slots (4x128, 8x128, 16x64) hang the iDMA model at the start of the gather
        # (observed 2026-10-03; simulations killed after > 35 min without progress).
        return [('xy', pt('C1', t=t, nd=nd, b=b)) for nd, b in P4A for t in (0, 1)]
    raise ValueError(stage)


def make_arch(cfg):
    """Arch file for one config: the base file with attribute lines replaced or added in __init__."""
    text = BASE_ARCH.read_text()
    for attr, lit in CONFIGS[cfg].items():
        line = f'        self.{attr:<24}= {lit}   # exp4 config {cfg}'
        pat = re.compile(rf'^\s*self\.{attr}\s*=.*$', re.M)
        if pat.search(text):
            text = pat.sub(line, text)
        else:
            text = text.replace('        self.noc_outstanding', line + '\n        self.noc_outstanding', 1)
    out = RAW4/cfg/'arch.py'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def build_hw(arch, log_dir, env):
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir/'hw.log').open('w') as log:
        subprocess.run(['bash', str(X.STEP), 'hw'], env=dict(env, SSW_OUTPUT=str(log_dir), SSW_ARCH=str(arch), SSW_KERNEL='x'),
                       check=True, stdout=log, stderr=subprocess.STDOUT)


def noc_stats(out, begin, end):
    """Summarise router statistics over the window [begin, end) (cycles = ns at 1 GHz)."""
    win = 16
    w0, w1 = begin // win, (end + win - 1) // win
    per = {}   # (net, x, y, dir) -> arrays
    for f in (out/'noc_stats').glob('*.txt'):
        head = f.open().readline()
        m = re.search(r'router (\S+) x=(\d+) y=(\d+) win=(\d+) .* queue=(\d+)', head)
        path, x, y, q = m[1], int(m[2]), int(m[3]), int(m[5])
        net = next(n for n in NETS if f'{n}_router' in path)
        a = np.loadtxt(f, delimiter=',', comments='#', ndmin=2)
        if not len(a):
            continue
        a = a[(a[:, 0] >= w0) & (a[:, 0] < w1)]
        for d in range(5):
            r = a[a[:, 1] == d]
            per[(net, x, y, d)] = dict(q=q, occ=r[:, 2].sum(), occ_max=r[:, 3].max() if len(r) else 0,
                                       lock=r[:, 4].sum(), taken=r[:, 5].sum(), down=r[:, 6].sum(),
                                       res=r[:, 7].sum(), n=r[:, 8].sum(), flits=r[:, 9].sum(),
                                       out_stall=r[:, 10].sum() if a.shape[1] > 10 else 0.0,
                                       hol=r[:, 11].sum() if a.shape[1] > 11 else 0.0,
                                       win_util=(r[:, 9]/win) if len(r) else np.zeros(0))
    span = end - begin
    res = {'span_cycles': span}
    for net in NETS:
        ps = {k: v for k, v in per.items() if k[0] == net}
        links = [v for k, v in ps.items() if k[3] != 4 and v['flits'] > 0]   # router-to-router/NI outputs
        n_in = sum(v['n'] for v in ps.values())
        if not links or not n_in:
            continue
        wu = np.concatenate([v['win_util'] for v in links])
        res[net] = {
            'link_util_mean_max': max(v['flits'] for v in links) / span,        # busiest output, whole window
            'link_util_win_max': float(wu.max()),                               # busiest output in a 16-cycle window
            'link_win_ge90_frac': float((wu >= 0.9).sum() / (len(links) * (w1 - w0))),
            'fifo_occ_mean': sum(v['occ'] for v in ps.values()) / span / len(ps),   # per input port
            'fifo_occ_max': int(max(v['occ_max'] for v in ps.values())),
            'res_per_hop_ns': sum(v['res'] for v in ps.values()) / n_in,       # input-FIFO residence per flit-hop
            'blk_lock_per_flit': sum(v['lock'] for v in ps.values()) / n_in,
            'blk_taken_per_flit': sum(v['taken'] for v in ps.values()) / n_in,
            'blk_down_per_flit': sum(v['down'] for v in ps.values()) / n_in,
            'hol_per_flit': sum(v['hol'] for v in ps.values()) / n_in,   # exp6 HoL cycles per flit-hop
            # outputs stalled by a full downstream FIFO: to another router vs into an NI (ejection)
            'out_stall_mesh_max': max((v['out_stall'] for k, v in ps.items() if k[3] != 4), default=0) / span,
            'out_stall_local_max': max((v['out_stall'] for k, v in ps.items() if k[3] == 4), default=0) / span,
            'routers': {f'{k[1]},{k[2]},{DIRS[k[3]]}': {kk: (float(vv) if kk != 'win_util' else float(vv.max()) if len(vv) else 0.0)
                                                      for kk, vv in v.items()} for k, v in ps.items()},
        }
    return res


def metrics(cfg, p, out):
    rec = S.metrics(p, out)
    r = json.loads((out/'results.json').read_text())['results'][0]
    act = [c for c in r['clusters'] if c['count']]
    begin, end = min(c['roi_begin_ns'] for c in act), max(c['roi_end_ns'] for c in act)
    rec.update(config=cfg, org=p['org'], dconc=p['dconc'], ndesc=p['ndesc'], batch=p['batch'], noc=noc_stats(out, begin, end),
               req_rate_sum_gbps=sum(x['bursts']*256/x['dur_ns'] for x in rec['requesters']))
    return rec


def run_stage(stage, args):
    env = dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2', SSW_TIMEOUT='3600')
    items = stage_points(stage, args)
    if args.only:
        items = [it for it in items if any(s in f'{it[0]}/{it[1]["name"]}' for s in args.only)]
    by_cfg = defaultdict(list)
    for c, p in items:
        by_cfg[c].append(p)
    for cfg, pts in by_cfg.items():
        todo = [p for p in pts if not (RAW4/cfg/'3'/p['name']/'exp4.json').exists()]
        if not todo:
            continue
        arch = make_arch(cfg)
        X.ARCH, X.RAW = arch, RAW4/cfg
        build_hw(arch, RAW4/cfg/'_hw', env)
        print(f'HW_BUILT {cfg}', flush=True)
        built = []
        for p in todo:
            o = X.RAW/'3'/p['name']
            if (o/'exp2.json').exists():
                (o/'exp2.json').unlink()
            built.append((p, X.build(p, env, args.N)))
            print(f'BUILT {cfg} {p["name"]}', flush=True)

        def work(item, cfg=cfg):
            p, out = item
            sd = out/'noc_stats'
            if sd.exists():
                shutil.rmtree(sd)
            sd.mkdir()
            X.run_and_report(out, dict(env, FLOONOC_STATS_DIR=str(sd)))
            rec = metrics(cfg, p, out)
            (out/'exp4.json').write_text(json.dumps(rec)+'\n')
            w = rec['noc'].get('wide', {})
            print(f"DONE {cfg} {p['name']} agg={rec['agg_gbps']:.1f} reqsum={rec['req_rate_sum_gbps']:.1f} "
                  f"lat={rec['lat_mean']:.0f} q={rec['queue_depth_mean']:.1f} wide_util_max={w.get('link_util_mean_max', 0):.2f} "
                  f"wide_blk(lock/taken/down)={w.get('blk_lock_per_flit', 0):.1f}/{w.get('blk_taken_per_flit', 0):.1f}/"
                  f"{w.get('blk_down_per_flit', 0):.1f}", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            for f in [pool.submit(work, it) for it in built]:
                f.result()
    if not args.keep_model:
        build_hw(BASE_ARCH, RAW4/'_restore_hw', env)
        print('HW_RESTORED default', flush=True)
    collect(stage, args)


def load(stage, args):
    recs = []
    for cfg, p in stage_points(stage, args):
        f = RAW4/cfg/'3'/p['name']/'exp4.json'
        if f.exists():
            recs.append(json.loads(f.read_text()))
    return recs


def row(r):
    w = r['noc'].get('wide', {})
    q = r['noc'].get('req', {})
    ref = A_REF[64]
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
        'config': r['config'], 'point': r['point'], 'org': r['org'], 'dconc': r['dconc'], 'ndesc': r.get('ndesc', 2),
        'batch': r.get('batch', 128), 'E': r['E'], 'trial': r['trial'],
        'agg_gbps': r['agg_gbps'], 'eta_recovery': r['agg_gbps']/ref, 'req_rate_sum_gbps': r['req_rate_sum_gbps'],
        'eta_recovery_reqsum': r['req_rate_sum_gbps']/ref, 'span_ns': r['span_ns'],
        'act_per_entry': r['act_per_entry'], 'queue_depth_mean': r['queue_depth_mean'],
        'rows_in_flight_total': r['in_flight_total'], 'lat_mean_ns': r['lat_mean'],
        'lat_p95_ns_max': max(x['lat_p95'] for x in r['requesters']), 'slots_max': r['slots_max'],
        'wide_link_util_mean_max': w.get('link_util_mean_max'), 'wide_link_util_win_max': w.get('link_util_win_max'),
        'wide_link_win_ge90_frac': w.get('link_win_ge90_frac'), 'wide_fifo_occ_mean': w.get('fifo_occ_mean'),
        'wide_fifo_occ_max': w.get('fifo_occ_max'), 'wide_res_per_hop_ns': w.get('res_per_hop_ns'),
        'wide_blk_lock_per_flit': w.get('blk_lock_per_flit'), 'wide_blk_taken_per_flit': w.get('blk_taken_per_flit'),
        'wide_blk_down_per_flit': w.get('blk_down_per_flit'),
        'req_link_util_mean_max': q.get('link_util_mean_max'), 'req_res_per_hop_ns': q.get('res_per_hop_ns'),
        'req_blk_down_per_flit': q.get('blk_down_per_flit'), 'sim_wall_s': r['sim_wall_s']}.items()}


def collect(stage, args):
    recs = load(stage, args)
    if not recs:
        return
    dest = DEST/stage
    dest.mkdir(parents=True, exist_ok=True)
    rows = [row(r) for r in recs]
    with (dest/'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (dest/'requesters.csv').open('w', newline='') as f:
        rr = [{'config': r['config'], 'point': r['point'], **{k: v for k, v in x.items() if k not in ('lat_hist', 'lat_all')}}
              for r in recs for x in r['requesters']]
        w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    for r in recs:
        if r['trial'] == 0:
            pd = dest/'points'/r['config']/r['point']
            pd.mkdir(parents=True, exist_ok=True)
            src = RAW4/r['config']/'3'/r['point']/'noc_hw_gather.png'
            if src.exists():
                shutil.copy2(src, pd/'noc_hw_gather.png')
            noc_map(r, pd/'router_map.png')
    {'p0': plots_p0, 'p3a': plots_p3a, 'p1': plots_p1, 'p2a': plots_p2a, 'p4a': plots_p4a}[stage](dest, recs)
    print(f'COLLECTED {stage} {len(recs)} runs -> {dest}', flush=True)


def noc_map(r, path):
    """Wide network: per-router blocked time by reason and input-FIFO occupancy; link use as arrows."""
    w = r['noc'].get('wide')
    if not w:
        return
    span = r['noc']['span_cycles']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), layout='constrained')
    agg = defaultdict(lambda: np.zeros(5))
    for key, v in w['routers'].items():
        x, y, d = key.split(',')
        a = agg[(int(x), int(y))]
        a += [v['lock'], v['taken'], v['down'], v['occ'], v['flits']]
    for ax, (idx, title) in zip(axes[:2], ((None, 'Head-of-queue blocked time, all inputs (% of window)'),
                                            (3, 'Mean input-FIFO occupancy, sum of inputs (flits)'))):
        img = np.zeros((4, 4))
        for (x, y), a in agg.items():
            if 1 <= x <= 4 and 1 <= y <= 4:
                img[y-1, x-1] = (a[0]+a[1]+a[2])/span*100 if idx is None else a[3]/span
        im = ax.imshow(img, origin='lower', cmap='magma_r', extent=(0.5, 4.5, 0.5, 4.5))
        for (x, y), a in agg.items():
            if 1 <= x <= 4 and 1 <= y <= 4:
                ax.text(x, y, f'{img[y-1, x-1]:.0f}' if idx is None else f'{img[y-1, x-1]:.1f}', ha='center', va='center', fontsize=8,
                        color='w' if img[y-1, x-1] > img.max()*0.6 else 'k')
        fig.colorbar(im, ax=ax, shrink=.8); ax.set_title(title, fontsize=10)
        ax.set_xticks(range(1, 5)); ax.set_yticks(range(1, 5)); ax.set_xlabel('router x'); ax.set_ylabel('router y')
    ax = axes[2]
    step = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}
    for key, v in w['routers'].items():
        x, y, d = key.split(',')
        di = DIRS.index(d)
        if di == 4 or v['flits'] == 0:
            continue
        x, y = int(x), int(y)
        dx, dy = step[di]
        u = v['flits']/span
        off = .08 if di in (0, 2) else -.08
        ax.annotate('', xy=(x+dx*.8 + (0 if dx else off), y+dy*.8 + (off if dx else 0)),
                    xytext=(x+dx*.2 + (0 if dx else off), y+dy*.2 + (off if dx else 0)),
                    arrowprops=dict(arrowstyle='->', lw=1+5*u, color=plt.cm.viridis(min(u, 1))))
    ax.set(xlim=(-0.3, 5.3), ylim=(-0.3, 5.3), aspect='equal', title='Wide outputs: mean flits/cycle (colour, width)')
    ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.grid(alpha=.2)
    fig.suptitle(f"{r['config']} {r['point']}: {r['agg_gbps']:.0f} GB/s (wide network, measurement window)")
    fig.savefig(path, dpi=120); plt.close(fig)


def stat(recs, key, **sel):
    v = [r[key] for r in recs if all(r.get(k) == x for k, x in sel.items())]
    return (np.mean(v), np.min(v), np.max(v)) if v else (np.nan, np.nan, np.nan)


def wide(r, k):
    return r['noc'].get('wide', {}).get(k, np.nan)


def plots_p0(dest, recs):
    orgs = [r['org'] for r in recs]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout='constrained')
    x = np.arange(len(recs))
    axes[0].bar(x, [r['agg_gbps'] for r in recs], color=[S.ORG_COL[o] for o in orgs])
    axes[0].set(ylabel='GB/s', title='Aggregate bandwidth')
    b = np.array([[wide(r, 'blk_lock_per_flit'), wide(r, 'blk_taken_per_flit'), wide(r, 'blk_down_per_flit')] for r in recs])
    bot = np.zeros(len(recs))
    for i, (lab, col) in enumerate((('wormhole lock (other packet owns output)', '#8e44ad'),
                                    ('output taken this cycle', '#f39c12'), ('downstream FIFO full', '#c0392b'))):
        axes[1].bar(x, b[:, i], bottom=bot, color=col, label=lab); bot += b[:, i]
    axes[1].set(ylabel='blocked cycles per flit-hop', title='Wide network: why a head flit waits'); axes[1].legend(fontsize=8)
    axes[2].bar(x - .2, [wide(r, 'link_util_mean_max') for r in recs], .4, label='busiest link, whole window')
    axes[2].bar(x + .2, [wide(r, 'link_win_ge90_frac') for r in recs], .4, label='share of link-windows ≥ 90% busy')
    axes[2].set(title='Wide-network link use'); axes[2].legend(fontsize=8)
    for a in axes:
        a.set_xticks(x, orgs); a.grid(axis='y', alpha=.25)
    fig.suptitle('P0: router-level view, XY routing, E = 16, trial 0')
    fig.savefig(dest/'p0_summary.png', dpi=150); plt.close(fig)


def plots_p3a(dest, recs):
    Ds = (1, 2, 4, 8, 16)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout='constrained')
    for a, key, lab in zip(axes, ('agg_gbps', 'req_rate_sum_gbps', 'act_per_entry'),
                           ('Aggregate bandwidth (GB/s)', 'Sum of per-requester rates (GB/s)', 'Row opens per entry')):
        s = [stat(recs, key, dconc=d) for d in Ds]
        a.errorbar(Ds, [v[0] for v in s], yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]], marker='o', capsize=3, color='#e67e22')
        a.set(xscale='log', xlabel='D = endpoints a requester works on at a time', ylabel=lab)
        a.set_xticks(Ds, [str(d) for d in Ds]); a.grid(alpha=.25)
    axes[0].axhline(A_REF[64], color='#16867c', ls=':', label='A local 1:1'); axes[0].legend()
    axes[0].set_title('D = 1 is C2 order, D = 16 is C1 order')
    fig.suptitle('P3A: destination concurrency, E = 16, XY routing (2 trials)')
    fig.savefig(dest/'p3a_destination_concurrency.png', dpi=150); plt.close(fig)


def plots_p1(dest, recs):
    cfgs, orgs = ('xy', 'yx', 'xy_mirrored', 'yx_mirrored'), ('A', 'B', 'C2')
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), layout='constrained')
    x = np.arange(len(cfgs))
    for i, o in enumerate(orgs):
        for a, key in zip(axes, ('agg_gbps', 'req_rate_sum_gbps', 'lat_mean')):
            s = [stat(recs, key, config=c, org=o) for c in cfgs]
            a.bar(x + (i-1)*.27, [v[0] for v in s], .27, yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]],
                  capsize=2, color=S.ORG_COL[o], label=S.ORG_LABEL[o])
    for a, t in zip(axes, ('Aggregate bandwidth (GB/s)', 'Sum of per-requester rates (GB/s)', 'Mean row latency (ns)')):
        a.set_xticks(x, ['XY', 'YX', 'XY mirrored\n(req XY, rsp YX)', 'YX mirrored\n(req YX, rsp XY)']); a.set_title(t); a.grid(axis='y', alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle('P1: routing order (FlooNoC route_algo_e), E = 16, 2 trials')
    fig.savefig(dest/'p1_routing.png', dpi=150); plt.close(fig)


def plots_p2a(dest, recs):
    qs = (2, 4, 8, 16)
    def depth(r):
        m = re.search(r'_q(\d+)$', r['config'])
        return int(m[1]) if m else 2
    for r in recs:
        r['depth'] = depth(r)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout='constrained')
    for o in ('A', 'B', 'C2'):
        for a, key in zip(axes, ('agg_gbps', 'lat_mean', 'queue_depth_mean')):
            s = [stat(recs, key, org=o, depth=q) for q in qs]
            a.errorbar(qs, [v[0] for v in s], yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]], marker='o', capsize=3,
                       color=S.ORG_COL[o], label=S.ORG_LABEL[o])
    for a, t in zip(axes, ('Aggregate bandwidth (GB/s)', 'Mean row latency (ns)', 'Mean DRAM queue depth')):
        a.set(xscale='log', xlabel='router input FIFO depth (flits)', title=t); a.set_xticks(qs, [str(q) for q in qs]); a.grid(alpha=.25)
    axes[0].legend()
    fig.suptitle(f'P2A: router input FIFO depth, E = 16, route {recs[0]["config"].split("_q")[0]}')
    fig.savefig(dest/'p2a_fifo_depth.png', dpi=150); plt.close(fig)


def plots_p4a(dest, recs):
    combos = P4A
    lab = [f'{nd} x {b}' for nd, b in combos]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout='constrained')
    x = np.arange(len(combos))
    for a, key, t in zip(axes, ('agg_gbps', 'in_flight_total', 'lat_mean'),
                         ('Aggregate bandwidth (GB/s)', 'Rows in flight, all requesters', 'Mean row latency (ns)')):
        s = [stat(recs, key, ndesc=nd, batch=b) for nd, b in combos]
        a.bar(x, [v[0] for v in s], .6, yerr=[[v[0]-v[1] for v in s], [v[2]-v[0] for v in s]], capsize=3, color='#c0392b')
        a.set_xticks(x, lab); a.set_xlabel('descriptors in flight x rows per descriptor'); a.set_title(t); a.grid(axis='y', alpha=.25)
    fig.suptitle('P4A: descriptors in flight x rows per descriptor (256 rows total), C1, E = 16, XY (2 trials)')
    fig.savefig(dest/'p4a_descriptors.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('p0', 'p3a', 'p1', 'p2a', 'p4a'))
    ap.add_argument('--collect', action='store_true', help='only collect existing runs')
    ap.add_argument('--route', default='xy', help='p2a: routing config to use')
    ap.add_argument('--N', type=int, default=262144)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--keep-model', action='store_true', help='do not reinstall the default model at the end')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.collect:
        collect(a.stage, a)
    else:
        run_stage(a.stage, a)


if __name__ == '__main__':
    sys.exit(main())
