#!/usr/bin/env python3
"""Per-unit busy shares of an owner over its active span, from a stage trace (Perfetto JSON, gzip or plain).

For every track of the owner (DMA engines, tensor unit, transpose engine, softmax cores, merge core, core 0): the union of
its slices over the active span (first gather start to last gather end), split into work and scoreboard waits, the slice
count and the median slice duration; for the second DMA engine, the transfers by kind (count, median, sum). Owners are
the clusters with a gather track; the median owner by gather busy share is reported unless --pid is given.
"""
import argparse, collections, gzip, json, statistics

def load(f):
    with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as h: X = json.load(h)
    return X["traceEvents"] if isinstance(X, dict) else X

def union(iv):
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot

def owner_tracks(ev, pid):
    tn = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e.get("pid") == pid}
    sl = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("pid") == pid: sl[e["tid"]].append(e)
    return tn, sl

def analyse(ev, pid):
    tn, sl = owner_tracks(ev, pid)
    gt = [t for t, n in tn.items() if n == "iDMA gather"]
    if not gt: return None
    g = sl[gt[0]]; t0 = min(e["ts"] for e in g); t1 = max(e["ts"] + e["dur"] for e in g); span = t1 - t0
    rows = []
    for tid, es in sl.items():
        name = tn.get(tid, str(tid))
        es = [e for e in es if e["ts"] < t1 and e["ts"] + e["dur"] > t0]
        clip = lambda e: (max(e["ts"], t0), min(e["ts"] + e["dur"], t1))
        wait = [e for e in es if "wait" in e["name"].lower() or "sleep" in e["name"].lower()]
        work = [e for e in es if e not in wait]
        rows.append(dict(track=name, busy=union([clip(e) for e in es]) / span, work=union([clip(e) for e in work]) / span,
                         wait=union([clip(e) for e in wait]) / span, n=len(work), med=statistics.median([e["dur"] for e in work]) if work else 0))
    kinds = None
    c2 = [t for t, n in tn.items() if n == "iDMA2 c2c"]
    if c2:
        by = collections.defaultdict(list)
        for e in sl[c2[0]]:
            if t0 <= e["ts"] < t1: by[e["name"]].append(e["dur"])
        kinds = {k: (len(v), statistics.median(v), sum(v)) for k, v in by.items()}
    return dict(pid=pid, t0=t0, t1=t1, span=span, rows=sorted(rows, key=lambda r: r["track"]), kinds=kinds,
                gather_busy=next(r["busy"] for r in rows if r["track"] == "iDMA gather"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--pid", type=int); ap.add_argument("--jobs", type=int, default=0, help="jobs of the owner (per-job sums)")
    a = ap.parse_args(); ev = load(a.trace)
    pids = sorted(set(e["pid"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e["args"]["name"] == "iDMA gather"))
    res = {p: analyse(ev, p) for p in pids}; res = {p: r for p, r in res.items() if r}
    if a.pid is None:
        order = sorted(res, key=lambda p: res[p]["gather_busy"]); a.pid = order[len(order) // 2]
    r = res[a.pid]
    print(f"owners {len(res)}; owner {a.pid} (gather busy {100*r['gather_busy']:.1f} %, median over owners {100*statistics.median(x['gather_busy'] for x in res.values()):.1f} %); active span {r['span']:.1f} us")
    print(f"{'track':24s} {'busy%':>6s} {'work%':>6s} {'wait%':>6s} {'n':>5s} {'median us':>9s}")
    for x in r["rows"]: print(f"{x['track'][:24]:24s} {100*x['busy']:6.1f} {100*x['work']:6.1f} {100*x['wait']:6.1f} {x['n']:5d} {x['med']:9.3f}")
    if r["kinds"]:
        print("engine 2 transfers by kind: count, median us, sum us" + (f", per job us (jobs {a.jobs})" if a.jobs else ""))
        tot = 0
        for k, (n, med, s) in sorted(r["kinds"].items(), key=lambda kv: -kv[1][2]):
            tot += s; print(f"  {k:20s} {n:4d} {med:8.3f} {s:8.1f}" + (f" {s/a.jobs:8.3f}" if a.jobs else ""))
        print(f"  {'sum':20s} {'':4s} {'':8s} {tot:8.1f}" + (f" {tot/a.jobs:8.3f}" if a.jobs else "") + f"   ({100*tot/r['span']:.0f} % of the span if serial)")
    # across owners: the softmax cores' work share and engine 2's busy share
    def share(track, key):
        v = [next((x[key] for x in rr["rows"] if x["track"] == track), None) for rr in res.values()]; v = [x for x in v if x is not None]
        return (100 * statistics.median(v), 100 * min(v), 100 * max(v)) if v else None
    for t, k in (("softmax core 1", "work"), ("softmax core 8", "work"), ("iDMA2 c2c", "busy"), ("iDMA gather", "busy"), ("RedMule", "busy"), ("owner job (core 0)", "work")):
        s = share(t, k)
        if s: print(f"over owners, {t} {k}: median {s[0]:.1f} % (min {s[1]:.1f}, max {s[2]:.1f})")

if __name__ == "__main__": main()
