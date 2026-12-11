#!/usr/bin/env python3
"""The job boundary of an owner step by step, from a stage trace with fine markers.

For job j+1 the chain that must complete before its K gather starts: the context freed (back(j+1-ctx) end), the take
(core 0's 'pull list' marker; its list pull is the engine-2 'pull list' transfer issued inside it), the list landed, the
open (the first 'command block' marker of the job), the K issue ('issue K rows' marker), the K start on the engine. Each
is reported relative to V(j) end (negative = before the engine ran dry). Engine slices carry unique job ids; control-core
markers number jobs modulo 16 and are disambiguated by occurrence order. Medians over the boundaries with a gap > 50 ns
and over all boundaries.
"""
import argparse, gzip, json, re, statistics, collections

def load(f):
    with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as h: X = json.load(h)
    return X["traceEvents"] if isinstance(X, dict) else X

def med(v): return statistics.median(v) if v else float("nan")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--pid", type=int, required=True); ap.add_argument("--ctx", type=int, default=4); ap.add_argument("--mod", type=int, default=16)
    a = ap.parse_args(); ev = load(a.trace); pid = a.pid
    tn = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e.get("pid") == pid}
    by = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("pid") == pid: by[tn.get(e["tid"], str(e["tid"]))].append(e)
    end = lambda e: e["ts"] + e["dur"]
    def by_job(track, prefix):
        d = {}
        for e in by[track]:
            m = re.match(prefix + r".*?job (\d+)", e["name"])
            if m: d[int(m.group(1))] = e
        return d
    K = by_job("iDMA gather", r"K rows"); V = by_job("iDMA gather", r"V rows"); B = by_job("RedMule", r"back")
    def markers(prefix):   # control-core markers: job r mod 16, k-th occurrence -> r + 16 k
        es = sorted((e for e in by["owner job (core 0)"] if re.match(prefix + r".*?job \d+", e["name"])), key=lambda e: e["ts"])
        seen = collections.Counter(); d = {}
        for e in es:
            r = int(re.search(r"job (\d+)", e["name"]).group(1)); j = r + a.mod * seen[r]; seen[r] += 1
            if j not in d: d[j] = e
        return d
    T = markers(r"pull list"); I = markers(r"issue K rows")
    # the open's wait for the pulls (old kernel: 'scoreboard wait: DMA2>=n, DMA2>=n', no job id): matched to the K issue that follows it
    waits = sorted((e for e in by["owner job (core 0)"] if e["name"].startswith("scoreboard wait: DMA2")), key=lambda e: e["ts"])
    O = {}
    for j, e in I.items():
        w = [x for x in waits if x["ts"] <= e["ts"] and end(x) >= e["ts"] - 0.3]
        O[j] = w[-1] if w else e
    # the first take in the trace may not be job 0: shift the modulo numbering so that take(j) precedes K(j)
    pulls = sorted((e for e in by["iDMA2 c2c"] if e["name"] == "pull list"), key=lambda e: e["ts"])
    def pull_of(t):      # the list pull issued inside the take marker t
        c = [p for p in pulls if t["ts"] <= p["ts"] <= end(t) + 0.05]
        return c[0] if c else None
    jobs = sorted(j for j in K if j - 1 in V and j in T and j in I)
    rows = []
    for j in jobs:
        v = end(V[j - 1]); p = pull_of(T[j]); cf = end(B[j - a.ctx]) if j - a.ctx in B else None
        rows.append(dict(j=j, gap=K[j]["ts"] - v, ctx=(cf - v) if cf is not None else None, take=T[j]["ts"] - v, landed=(end(p) - v) if p else None,
                         pull_lat=(end(p) - p["ts"]) if p else None, open=O[j]["ts"] - v, waited=(O[j] is not I[j]), issue=I[j]["ts"] - v, start=K[j]["ts"] - v))
    print(f"owner {pid}: boundaries {len(rows)} (K {len(K)}, takes {len(T)}, issues {len(I)}, list pulls matched {sum(r['landed'] is not None for r in rows)}, opens that waited for the pulls {sum(r['waited'] for r in rows)}), contexts {a.ctx}")
    for label, sel in (("all boundaries", rows), ("boundaries with a gap > 50 ns", [r for r in rows if r["gap"] > 0.05])):
        print(f"-- {label}: {len(sel)}; medians relative to V(j) end, us (negative = before the engine ran dry)")
        for k, name in (("ctx", f"context freed (back(j+1-{a.ctx}) end)"), ("take", "take (list pull issued)"), ("landed", "list landed"), ("open", "open (its wait for the pulls, else the K issue)"), ("issue", "K issued"), ("start", "K started")):
            v = [r[k] for r in sel if r[k] is not None]
            print(f"   {name:36s} {med(v):8.3f}   (p10 {sorted(v)[int(0.1*len(v))] if v else float('nan'):8.3f}, p90 {sorted(v)[int(0.9*len(v))] if v else float('nan'):8.3f})")
        v = [r["pull_lat"] for r in sel if r["pull_lat"] is not None]; print(f"   {'list pull latency':36s} {med(v):8.3f}")
    # the binding step: for the gap boundaries, which of take / landed / open / issue is the last to happen before the start
    late = collections.Counter()
    for r in [r for r in rows if r["gap"] > 0.05]:
        steps = {k: r[k] for k in ("ctx", "landed", "open", "issue") if r[k] is not None}
        # the step whose completion is closest before the start (the start follows it within the hand-off)
        k = max(steps, key=lambda k: steps[k]); late[k] += 1
    print("the step closest before the K start at the gap boundaries:", dict(late))

if __name__ == "__main__": main()
