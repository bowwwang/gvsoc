#!/usr/bin/env python3
"""The per-job chain of an owner from a stage trace: where each job's commands wait, aligned by order.

Per job j (one batch per job assumed for the gap arithmetic; the per-command figures hold for any batch count): the K and
V gathers, the front GEMM, the softmax (last of the softmax cores), the V^T transpose, the back GEMM, and the folds of
the requester role that share the tensor unit's queue. Reports medians over jobs of: the gather gap V(j) end -> K(j+1)
start; the slot condition's time back(j+1-ndesc) end against K(j+1) start; the tensor unit's idle between back(j-1) end
and front(j) start while K(j) had landed (head-of-line loss); the chain front(j) start -> back(j) end; the softmax and
V^T latencies; the folds between back(j) and front(j+1).
"""
import argparse, gzip, json, re, statistics, collections

def load(f):
    with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as h: X = json.load(h)
    return X["traceEvents"] if isinstance(X, dict) else X

def med(v): return statistics.median(v) if v else float("nan")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--pid", type=int, required=True); ap.add_argument("--ndesc", type=int, default=3)
    a = ap.parse_args(); ev = load(a.trace); pid = a.pid
    tn = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e.get("pid") == pid}
    by = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("pid") == pid: by[tn.get(e["tid"], str(e["tid"]))].append(e)
    srt = lambda L: sorted(L, key=lambda e: e["ts"])
    K = srt([e for e in by["iDMA gather"] if e["name"].startswith("K rows")]); V = srt([e for e in by["iDMA gather"] if e["name"].startswith("V rows")])
    F = srt([e for e in by["RedMule"] if e["name"].startswith("front")]); B = srt([e for e in by["RedMule"] if e["name"].startswith("back")])
    M = srt([e for e in by["RedMule"] if e["name"].startswith("merge")]); VT = srt([e for e in by["transpose"] if e["name"].startswith("V^T")])
    # the softmax markers carry the batch index within the job: align by order per core, the batch's end = the last core
    percore = [sorted(e["ts"] + e["dur"] for e in es if e["name"].startswith("softmax b")) for t, es in by.items() if t.startswith("softmax core") and t != "softmax core 8"]
    S = [max(c[i] for c in percore) for i in range(min(len(c) for c in percore))]
    n = min(len(K), len(V), len(F), len(B), len(VT), len(S)); print(f"owner {pid}: jobs aligned {n} (K {len(K)}, V {len(V)}, front {len(F)}, back {len(B)}, V^T {len(VT)}, softmax batches {len(S)}, folds {len(M)})")
    end = lambda e: e["ts"] + e["dur"]
    gap, slot_lead, hol, hol_k, chain, smlat, vtlat, backwait, frontwait, folds_between, fold_time = ([] for _ in range(11))
    for j in range(n):
        if j + 1 < n:
            gap.append(K[j + 1]["ts"] - end(V[j]))
            if j + 1 - a.ndesc >= 0: slot_lead.append(K[j + 1]["ts"] - end(B[j + 1 - a.ndesc]))
        if j >= 1:
            idle = F[j]["ts"] - end(B[j - 1]); hol.append(idle)
            if end(K[j]) <= end(B[j - 1]): hol_k.append(idle)          # K had landed when the unit went idle: pure head-of-line / fold loss
            fb = [m for m in M if end(B[j - 1]) <= m["ts"] < F[j]["ts"]]; folds_between.append(len(fb)); fold_time.append(sum(m["dur"] for m in fb))
        chain.append(end(B[j]) - F[j]["ts"]); smlat.append(S[j] - end(F[j])); vtlat.append(end(VT[j]) - end(V[j]))
        backwait.append(B[j]["ts"] - max(S[j], end(VT[j]))); frontwait.append(F[j]["ts"] - end(K[j]))
    pitch = (end(V[n - 1]) - K[0]["ts"]) / n
    print(f"pitch {pitch:.3f} us; gather per job (K+V durations) {med([K[j]['dur'] + V[j]['dur'] for j in range(n)]):.3f} us")
    print(f"gather gap V(j) end -> K(j+1) start: median {med(gap):.3f} us, mean {statistics.mean(gap):.3f}, share of gaps > 50 ns {100*sum(g > 0.05 for g in gap)/len(gap):.0f} %")
    print(f"slot condition: K(j+1) start - back(j+1-{a.ndesc}) end: median {med(slot_lead):.3f} us (near 0 = the slot was the condition met last)")
    print(f"front(j) start - K(j) end: median {med(frontwait):.3f} us")
    print(f"tensor unit idle back(j-1) end -> front(j) start: median {med(hol):.3f} us; with K(j) already landed: {len(hol_k)} of {len(hol)} jobs, median {med(hol_k):.3f} us")
    print(f"folds between back(j-1) and front(j): median {med(folds_between):.0f}, mean {statistics.mean(folds_between):.2f}, time {statistics.mean(fold_time):.3f} us per job")
    print(f"chain front(j) start -> back(j) end: median {med(chain):.3f} us = front {med([f['dur'] for f in F]):.3f} + softmax latency {med(smlat):.3f} + back wait {med(backwait):.3f} + back {med([b['dur'] for b in B]):.3f}; V^T latency after V landed {med(vtlat):.3f}")

if __name__ == "__main__": main()
