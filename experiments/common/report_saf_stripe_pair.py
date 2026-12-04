#!/usr/bin/env python3
"""Striping-granularity report (step 9, 2026-12-03): for every striping block and list, the workload skew (offline, from the
selection lists under the run's striping), the aggregate DRAM throughput, and the access locality (activations per gathered
entry, mesh bytes per useful byte, mean row latency, channel queue depth) of one or more point sets side by side (e.g. the
baseline kernel against the pair gather). Reads the harness's saf.json records; the skew is computed as saf_selection_metrics.py
does, with the striping block in place of the trace's block (owner = (position // block) % owners, window and sinks excluded).
Usage: report_saf_stripe_pair.py --mesh 8 --requesters 64 --blocks 16 8 4 2 1 --out table.txt \
           "baseline=VARIANT/8x8_B_{list}_seed1_r64_baseline_stripe{b}/t0" "pair gather=VARIANT/8x8_B_{list}_seed1_r64_pair-gather_stripe{b}/t0"
The point pattern takes {list} (lsa-iid, lsa-convoy) and {b} (the block); VARIANT is the variant arch name under the saf results.
"""
import argparse, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
RAWS = ROOT / 'soft_hier_sdk/implementation/build/sparse_sweep/saf'
TRACES = ROOT / 'soft_hier_sdk/implementation/build/traces/lsa'
LISTS = {'lsa-iid': ('uniform', 'T1024k_rl64_qrl1_s1_q64'), 'lsa-convoy': ('convoy', 'T1024k_rl64_s1_q64')}
LISTS4 = {'lsa-iid': ('uniform', 'T1024k_rl64_qrl1_s1'), 'lsa-convoy': ('convoy', 'T1024k_rl64_s1')}


def skew(tdir: Path, owners: int, queries: int, block: int) -> float:
    m = json.loads((tdir / 'manifest.json').read_text())
    sel, lengths = np.load(tdir / 'selected.npy'), np.load(tdir / 'lengths.npy')
    window, sink, context = m['lsa']['window'], m['lsa']['sink'], m['world']['context']
    load = np.zeros(owners)
    for t in range(min(queries, sel.shape[0])):
        pos = sel[t, :int(lengths[t])]; pos = pos[pos >= 0].astype(np.int64)
        position = context + t
        pos = pos[~((pos >= position + 1 - window) | (pos < sink))]
        load += np.bincount((pos // block) % owners, minlength=owners)
    return float(load.max() / load.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', type=int, default=8); ap.add_argument('--requesters', type=int, default=64)
    ap.add_argument('--blocks', type=int, nargs='+', default=[16, 8, 4, 2, 1]); ap.add_argument('--out', default=None)
    ap.add_argument('sets', nargs='+', help='label=VARIANT/point pattern with {list} and {b}')
    a = ap.parse_args()
    owners = a.mesh * a.mesh
    lists = LISTS if a.mesh == 8 else LISTS4
    sets = [(s.split('=', 1)[0], s.split('=', 1)[1]) for s in a.sets]
    lines = []
    hdr = ('| list | block | skew S |' + ''.join(f' {lab}: GB/s | bound | act/entry | mesh B/B | lat ns | queue | pass |' for lab, _ in sets))
    lines.append(hdr); lines.append('|' + '---|' * (3 + 7 * len(sets)))
    for tag, (lname, trace) in lists.items():
        for b in a.blocks:
            s = skew(TRACES / trace, owners, a.requesters, b)
            row = f'| {lname} | {b} | {s:.3f} |'
            for lab, pat in sets:
                f = RAWS / pat.format(list=tag, b=b) / 'saf.json'
                if f.exists():
                    r = json.loads(f.read_text())
                    row += (f" {r['agg_gbps']:.0f} | {r['static_bound_gbps']:.0f} | {r.get('act_per_entry', float('nan')):.2f} | "
                            f"{r['mesh_bytes_per_useful_byte']:.2f} | {r['lat_mean']:.0f} | {r['queue_depth_mean']:.1f} | "
                            f"{'yes' if (r.get('attention') or {}).get('pass') else 'NO'} |")
                else:
                    row += ' - | - | - | - | - | - | - |'
            lines.append(row)
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
