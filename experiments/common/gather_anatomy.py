#!/usr/bin/env python3
"""Where the channel's active span goes, from a markers-fine dataflow-B trace: per owner, the DMA engine's streaming time by
descriptor kind (K pass, V pass) with its rate, the gaps between gathers inside the active span and what the control core was
doing when each gap opened, the per-descriptor rate against its size. Usage: gather_anatomy.py TRACE [--owner PID] [--csv OUT]"""
import argparse, collections, csv, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_blocking import load, jb

ROW = 256


def owner(X, pid):
    tr = collections.defaultdict(list)
    for e in X:
        if e["pid"] == pid: tr[e["tid"]].append((e["ts"], e["ts"] + e.get("dur", 0.0), e["name"], e.get("args", {})))
    for v in tr.values(): v.sort()
    g = [(t0, t1, n, a) for t0, t1, n, a in tr["iDMA gather"] if n.startswith(("K rows", "V rows"))]
    if not g: return None
    span0, span1 = g[0][0], max(t1 for t0, t1, n, a in g); span = span1 - span0
    by = collections.defaultdict(lambda: [0.0, 0])            # kind -> [time, bytes]
    desc = []
    for t0, t1, n, a in g:
        rows = int(a.get("rows", 0)); b = rows * ROW; k = n[0]
        by[k][0] += t1 - t0; by[k][1] += b
        desc.append(dict(kind=k, rows=rows, bytes=b, dur=t1 - t0, rate=b / (t1 - t0) / 1e3 if t1 > t0 else 0.0, t0=t0, t1=t1, job=jb(n)[0] if jb(n) else -1))
    stream = sum(v[0] for v in by.values()); gaps = []
    cc = tr["owner job (core 0)"]
    # the control core's markers number jobs modulo 16, the engine slices uniquely: match the issue markers by order
    # (the k-th 'issue K rows' marker belongs to the k-th K descriptor, the k-th 'issue V rows' to the k-th V descriptor)
    issue = {"K": [t0 for t0, t1, n, a in cc if a.get("stage") == 22], "V": [t0 for t0, t1, n, a in cc if a.get("stage") == 23]}
    order = {"K": 0, "V": 0}; idx = []
    for t0, t1, n, a in g: k = n[0]; idx.append(order[k]); order[k] += 1
    for i, ((a0, a1, an, aa), (b0, b1, bn, ba)) in enumerate(zip(g[:-1], g[1:])):
        gap = b0 - a1
        if gap > 0.02:
            doing = [n for t0, t1, n, a in cc if t0 <= a1 < t1 and a.get("stage") != 4]
            k = bn[0]; j = idx[i + 1]
            late = (issue[k][j] - a1) if j < len(issue[k]) else None
            gaps.append(dict(at=a1, gap=gap, doing=doing[-1][:40] if doing else "idle (no marker)", next_issue_late_by=late, next_job=jb(bn)[0] if jb(bn) else None))
    tot_gap = sum(x["gap"] for x in gaps)
    return dict(span=span, stream=stream, idle=span - stream, by=dict(by), desc=desc, gaps=gaps, tot_gap=tot_gap, rate_k=by["K"][1] / by["K"][0] / 1e3, rate_v=by["V"][1] / by["V"][0] / 1e3,
                used_active=sum(v[1] for v in by.values()) / span / 1e3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--owner", type=int); ap.add_argument("--csv"); a = ap.parse_args()
    X = load(a.trace); pids = sorted(set(e["pid"] for e in X)); res = {p: owner(X, p) for p in pids}; res = {p: r for p, r in res.items() if r}
    rows = []
    for p, r in res.items():
        rows.append(dict(cluster=p, active_span_us=round(r["span"], 2), stream_share=round(100 * r["stream"] / r["span"], 1), idle_share=round(100 * r["idle"] / r["span"], 1),
                         k_share=round(100 * r["by"]["K"][0] / r["span"], 1), v_share=round(100 * r["by"]["V"][0] / r["span"], 1), rate_k_gbs=round(r["rate_k"], 1), rate_v_gbs=round(r["rate_v"], 1),
                         used_while_active_gbs=round(r["used_active"], 1), gaps=len(r["gaps"]), gap_time_us=round(r["tot_gap"], 2), gap_share=round(100 * r["tot_gap"] / r["span"], 1)))
    med = sorted(rows, key=lambda x: x["used_while_active_gbs"])[len(rows) // 2]
    print("== per owner (median by used-while-active):", med)
    print(f"== all owners: streaming share of the active span median {statistics.median(x['stream_share'] for x in rows):.1f} %, idle {statistics.median(x['idle_share'] for x in rows):.1f} %; "
          f"K-pass rate median {statistics.median(x['rate_k_gbs'] for x in rows):.1f} GB/s, V-pass {statistics.median(x['rate_v_gbs'] for x in rows):.1f}; used while active median {statistics.median(x['used_while_active_gbs'] for x in rows):.1f} GB/s")
    p = a.owner or med["cluster"]; r = res[p]
    print(f"== owner {p}: gaps > 20 ns: {len(r['gaps'])}, total {r['tot_gap']:.2f} us = {100 * r['tot_gap'] / r['span']:.1f} % of the active span")
    doing = collections.Counter(x["doing"] for x in r["gaps"]); print("   what core 0 was doing when the engine went idle:", doing.most_common(6))
    late = [x["next_issue_late_by"] for x in r["gaps"] if x["next_issue_late_by"] is not None]
    if late: print(f"   next job's gather issued late by: median {statistics.median(late):.3f} us, max {max(late):.3f} (negative = issued before the engine went idle: the gap is the slot condition, not the issue)")
    sizes = collections.defaultdict(list)
    for d in r["desc"]: sizes[(d["kind"], (d["rows"] // 16) * 16)].append(d["rate"])
    print("   per-descriptor rate by kind and size (rows, GB/s median, n):", sorted((k, round(statistics.median(v), 1), len(v)) for k, v in sizes.items()))
    if a.csv:
        with open(a.csv, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        with open(str(a.csv).replace(".csv", "_gaps.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["at", "gap", "doing", "next_issue_late_by", "next_job"]); w.writeheader(); w.writerows(r["gaps"])
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
