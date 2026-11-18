#!/usr/bin/env python3
"""Selection-list metrics for step 6 (KV selection distribution sweep), measured on a trace directory the harness reads
(synthetic_selection.py or lsa_trace.py gen), under the run's placement: striped 512-token blocks, owner = block mod N,
window and sinks excluded (round-1 rule), on the first `queries` queries (one query per requester, all concurrent).

  load skew        S   = busiest owner's rows / mean owner rows over the query set (+ effective owners N_eff =
                         (sum r)^2 / sum r^2, idle owners, share of the top quarter of the owners)
  owners per query F   = owners touched by one query (mean); rows per (query, owner) mean and max
  query peak       S_q = busiest owner of one query / that query's mean over its owners (mean over queries)
  runs                 = mean run length and the share of positions in runs of exactly 4 / of 8 or more / of 32 or more
                         consecutive positions (row locality: the channel's row-buffer and burst behaviour)

Usage: saf_selection_metrics.py TRACE_DIR [TRACE_DIR ...] --owners 16 64 --queries 16 32 64 [--csv results/selection_metrics.csv]
Every chart of the sweep takes its x value from the csv (one row per trace x owners x query subset), never from a knob.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

FIELDS = ['trace', 'owners', 'queries', 'load_skew', 'n_eff', 'idle_owners', 'top_quarter_share', 'owners_per_query',
          'rows_per_query_owner', 'max_rows_per_query_owner', 'query_peak', 'mean_run', 'runs_of_4', 'runs_ge_8', 'runs_ge_32']


def run_lengths(positions: np.ndarray) -> np.ndarray:
    if len(positions) == 0:
        return np.zeros(0, dtype=np.int64)
    p = np.sort(positions)
    breaks = np.nonzero(np.diff(p) != 1)[0]
    starts = np.concatenate(([0], breaks + 1)); ends = np.concatenate((breaks + 1, [len(p)]))
    return ends - starts


def metrics(tdir: Path, owners: int, queries: int) -> dict:
    m = json.loads((tdir / 'manifest.json').read_text())
    sel, lengths = np.load(tdir / 'selected.npy'), np.load(tdir / 'lengths.npy')
    block, window, sink, context = m['lsa']['block'], m['lsa']['window'], m['lsa']['sink'], m['world']['context']
    q = min(queries, sel.shape[0])
    load = np.zeros(owners); fan, rows_qo, max_qo, peak, runs = [], [], [], [], []
    for t in range(q):
        pos = sel[t, :int(lengths[t])]; pos = pos[pos >= 0].astype(np.int64)
        position = context + t
        pos = pos[~((pos >= position + 1 - window) | (pos < sink))]                  # window + sinks excluded
        c = np.bincount((pos // block) % owners, minlength=owners); load += c
        nz = c[c > 0]
        fan.append(len(nz)); rows_qo.append(nz.mean()); max_qo.append(nz.max()); peak.append(nz.max() / nz.mean())
        runs.append(run_lengths(pos))
    runs = np.concatenate(runs)
    weight = runs.astype(np.float64)
    srt = np.sort(load)[::-1]
    return {'trace': tdir.name, 'owners': owners, 'queries': q,
            'load_skew': round(float(load.max() / load.mean()), 3), 'n_eff': round(float(load.sum() ** 2 / (load ** 2).sum()), 1),
            'idle_owners': int((load == 0).sum()), 'top_quarter_share': round(float(srt[:owners // 4].sum() / load.sum()), 3),
            'owners_per_query': round(float(np.mean(fan)), 1), 'rows_per_query_owner': round(float(np.mean(rows_qo)), 1),
            'max_rows_per_query_owner': round(float(np.mean(max_qo)), 1), 'query_peak': round(float(np.mean(peak)), 3),
            'mean_run': round(float(runs.mean()), 1), 'runs_of_4': round(float(weight[runs == 4].sum() / weight.sum()), 3),
            'runs_ge_8': round(float(weight[runs >= 8].sum() / weight.sum()), 3), 'runs_ge_32': round(float(weight[runs >= 32].sum() / weight.sum()), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+'); ap.add_argument('--owners', type=int, nargs='+', default=[16, 64])
    ap.add_argument('--queries', type=int, nargs='+', default=[16, 32, 64]); ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    rows = []
    for t in a.traces:
        for n in a.owners:
            for q in a.queries:
                rows.append(metrics(Path(t), n, q))
    print(f"{'trace':58s} {'own':>3s} {'q':>3s} {'skew':>5s} {'N_eff':>5s} {'idle':>4s} {'top1/4':>6s} {'F':>5s} {'rows':>5s} {'max':>5s} {'peak':>5s} {'run':>5s} {'run4':>5s} {'run8+':>5s} {'r32+':>5s}")
    for r in rows:
        print(f"{r['trace']:58s} {r['owners']:3d} {r['queries']:3d} {r['load_skew']:5.2f} {r['n_eff']:5.1f} {r['idle_owners']:4d} {r['top_quarter_share']:6.2f} "
              f"{r['owners_per_query']:5.1f} {r['rows_per_query_owner']:5.0f} {r['max_rows_per_query_owner']:5.0f} {r['query_peak']:5.2f} {r['mean_run']:5.1f} {r['runs_of_4']:5.2f} {r['runs_ge_8']:5.2f} {r['runs_ge_32']:5.2f}")
    if a.csv:
        p = Path(a.csv); old = []
        if p.exists():
            old = [r for r in csv.DictReader(p.open()) if (r['trace'], int(r['owners']), int(r['queries'])) not in {(x['trace'], x['owners'], x['queries']) for x in rows}]
        with p.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            for r in old + rows:
                w.writerow({k: r[k] for k in FIELDS})
        print('wrote', p, len(old) + len(rows), 'rows')


if __name__ == '__main__':
    main()
