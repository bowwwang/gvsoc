#!/usr/bin/env python3
"""Step 6 charts: rate over the chip window vs one measured factor of the selection distribution, for dataflow A, dataflow B
(scoreboard kernel) and the static link bound (the busiest mesh link of dataflow A's read-return traffic at 64 GB/s; B's
roofline is its busiest channel, reported as that channel's utilisation in the README tables), with B/A below. Points come from results.csv (step6/{mesh}_{A|B}_{tag}_seed{n}_r{req})
and the x value from selection_metrics.csv (measured on the trace for the run's owner count and query count: load skew for
the hot-share sweep, owners per query for the owners sweep, query peak for the peak sweep). Real-trace reference points
(tags starting with 'lsa-') are drawn hollow. Slide-sized (8.75 x 4.4 in).

Usage: plot_saf_step6.py out.png --mesh 8x8 --requesters 64 --axis share|owners|peak [--lsa TAG=TRACE ...]
  --lsa  : reference points to add, e.g. lsa-iid=T1024k_rl64_qrl1_s1_q64 (their results rows step6/... or step5/m8bd_* are looked up by --lsa-point)
"""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
AXIS = {'share': ('load_skew', 'load skew (busiest owner / mean), measured on the list', 'hot-owner share'),
        'owners': ('owners_per_query', 'owners per query, measured on the list', 'owners per query'),
        'peak': ('query_peak', 'query peak (busiest owner of a query / its mean), measured on the list', 'query peak')}
BASE = {'4x4': ('owners16', 'peak2.4'), '8x8': ('owners46', 'peak4.1')}       # the base shape per mesh (the real iid trace's)


def factor_tag(axis, mesh):
    owners, peak = BASE[mesh]
    return {'share': lambda t: t.startswith('share') and t.endswith(f'_{owners}_{peak}'),
            'owners': lambda t: t.startswith('share0.25_owners') and t.endswith(f'_{peak}'),
            'peak': lambda t: t.startswith(f'share0.25_{owners}_peak')}[axis]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--mesh', default='8x8'); ap.add_argument('--requesters', type=int, default=64)
    ap.add_argument('--axis', choices=list(AXIS), required=True)
    ap.add_argument('--lsa', nargs='*', default=[], help='TAG=TRACE reference points (results rows step6/{mesh}_{A|B}_{TAG}_seed1_r{req})')
    ap.add_argument('--ref', nargs=4, action='append', default=[], metavar=('TAG', 'TRACE', 'A_POINT', 'B_POINT'),
                    help='reference point with explicit results rows (e.g. the step-5 backdoor series on the real traces)')
    ap.add_argument('--title', default=None)
    ap.add_argument('--b-suffix', default='', help="suffix of the B point names, e.g. _whole-burst (B re-measured with one address flit per write burst, step 7 I0)")
    a = ap.parse_args()
    owners = 16 if a.mesh == '4x4' else 64
    res = {r['point']: r for r in csv.DictReader((ROOT / 'results/results.csv').open())}
    met = {(r['trace'], int(r['owners']), int(r['queries'])): r for r in csv.DictReader((ROOT / 'results/selection_metrics.csv').open())}
    xkey, xlabel, factor = AXIS[a.axis]
    def lookup(tag, trace, points=None):
        out = {}
        for df in 'AB':
            key = points[df] if points else f"step6/{a.mesh}_{df}_{tag}_seed1_r{a.requesters}{a.b_suffix if df == 'B' else ''}/t0"
            r = res.get(key)
            if r and r.get('attn_pass') == 'True':
                out[df] = (float(r['agg_gbps']), float(r['static_bound_gbps']))
        m = met.get((trace, owners, a.requesters))
        return (float(m[xkey]) if m else None), out
    series = []
    tags = sorted({p.split('_', 2)[2].rsplit('_seed', 1)[0] for p in res if p.startswith(f'step6/{a.mesh}_')})
    for tag in tags:
        if tag.startswith('lsa-') or not factor_tag(a.axis, a.mesh)(tag):
            continue
        x, vals = lookup(tag, f'synthetic_1M_{a.mesh}_{tag}_seed1_q64')
        if x is not None and vals:
            series.append((x, vals, tag, False))
    for spec in a.lsa:
        tag, trace = spec.split('=')
        x, vals = lookup(tag, trace)
        if x is not None and vals:
            series.append((x, vals, tag, True))
    for tag, trace, pa, pb in a.ref:
        x, vals = lookup(tag, trace, {'A': pa, 'B': pb})
        if x is not None and vals:
            series.append((x, vals, tag, True))
    series.sort(key=lambda s: s[0])
    fig = plt.figure(figsize=(8.75, 4.4))
    ax = fig.add_axes([0.08, 0.36, 0.9, 0.56]); ax2 = fig.add_axes([0.08, 0.1, 0.9, 0.2], sharex=ax)
    for df, col, lab in (('A', '#9fc5e8', 'A (requester gathers)'), ('B', '#1269B0', 'B (owner computes, scoreboard)')):
        xs = [s[0] for s in series if df in s[1] and not s[3]]; ys = [s[1][df][0] for s in series if df in s[1] and not s[3]]
        ax.plot(xs, ys, '-o', color=col, label=lab, ms=5)
        for s in series:
            if df in s[1] and s[3]:
                ax.plot([s[0]], [s[1][df][0]], 'o', mfc='white', mec=col, mew=1.5, ms=7)
    xb = [s[0] for s in series if s[1] and not s[3]]; yb = [next(iter(s[1].values()))[1] for s in series if s[1] and not s[3]]
    ax.plot(xb, yb, '--', color='#52514e', lw=1, label='static link bound (dataflow A: busiest mesh link at 64 GB/s)')
    for s in series:                                                        # the real traces' bounds as hollow grey marks
        if s[1] and s[3]:
            ax.plot([s[0]], [next(iter(s[1].values()))[1]], 'v', mfc='white', mec='#52514e', ms=5)
    for s in series:
        if 'A' in s[1] and 'B' in s[1]:
            ax2.plot([s[0]], [s[1]['B'][0] / s[1]['A'][0]], 'o' if not s[3] else 'o', color='#F29545', mfc='white' if s[3] else '#F29545', ms=5)
    ax2.axhline(1.0, color='#e7e6e2', lw=1); ax2.set_ylabel('B / A', fontsize=8); ax2.tick_params(labelsize=7)
    ax.set_ylabel('GB/s of rows read over the chip window', fontsize=8); ax.tick_params(labelsize=7); plt.setp(ax.get_xticklabels(), visible=False)
    ax2.set_xlabel(xlabel, fontsize=8)
    ax.set_title(a.title or f'{a.mesh}, 3D, full attention, {a.requesters} requesters, backdoor preload: {factor} sweep (hollow = real LSA traces)', fontsize=8.5)
    ax.legend(fontsize=7, frameon=False, loc='upper right')
    for s in series:
        for df in s[1]:
            ax.annotate(f'{s[1][df][0]:.0f}', (s[0], s[1][df][0]), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=6)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    fig.savefig(a.out, dpi=200); print('wrote', a.out, len(series), 'points')


if __name__ == '__main__':
    main()
