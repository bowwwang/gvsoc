#!/usr/bin/env python3
"""The job pitch of an owner and its anatomy, from a markers-fine Perfetto stage trace of dataflow B (no new run).

Per owner cluster: the pitch (time from one job open to the next), the control core's busy time in that pitch (its markers,
by kind: open, pulls, issues, command blocks, publishes, bookkeeping; scoreboard waits and sleeps separately), the gather
time of the job (its K and V slices on the DMA engine), the job's chain latency (open to its last back GEMM), the jobs in
flight at each open (opened, not yet returned: the merge core's 'issue partial' marker), and the DMA engine's busy share of
the owner's window. The headroom of the protocol is pitch minus the gather time of a job: what the owner's control plane
adds above the channel-bound pitch. Usage: job_pitch.py TRACE.json.gz [--csv OUT]"""
import argparse, collections, csv, gzip, json, re, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_blocking import load, jb

CONTROL = {15: 'open', 19: 'pull list', 20: 'pull query', 22: 'issue K', 23: 'issue V', 49: 'command block', 35: 'publish', 37: 'reset', 31: 'bookkeeping',
           14: 'take', 21: 'open Q^T', 25: 'release softmax', 27: 'prep back', 29: 'trigger V^T'}
WAIT = {18: 'scoreboard wait', 48: 'sleep', 44: 'end wait', 45: 'end barrier', 46: 'end dma'}


def owner_pitch(X, pid):
    tr = collections.defaultdict(list)
    for e in X:
        if e["pid"] == pid: tr[e["tid"]].append((e["ts"], e["ts"] + e.get("dur", 0.0), e["name"], e.get("args", {})))
    for v in tr.values(): v.sort()
    cc = tr["owner job (core 0)"]
    opens = [(t0, int(n.split()[1])) for t0, t1, n, a in cc if a.get("stage") == 4]
    if len(opens) < 2: return None
    # returns: the merge core's 'issue partial job j' (stage 11) marks the job's return; its job ids are unique
    rets = {}
    for c in range(1, 9):
        for t0, t1, n, a in tr.get(f"softmax core {c}", []):
            if a.get("stage") == 11:
                k = re.search(r'job (\d+)', n); 
                if k: rets[int(k.group(1))] = t1
    # gathers per job (unique job ids in the slice names), back GEMM end per job
    gather = collections.defaultdict(float); back_end = {}; batches = collections.Counter()
    for t0, t1, n, a in tr["iDMA gather"]:
        k = jb(n)
        if k: gather[k[0]] += t1 - t0
        if k and n.startswith("K rows"): batches[k[0]] += 1
    for t0, t1, n, a in tr["RedMule"]:
        k = jb(n)
        if k and n.startswith("back"): back_end[k[0]] = max(back_end.get(k[0], 0.0), t1)
    dma_busy = sum(t1 - t0 for t0, t1, n, a in tr["iDMA gather"])
    win0 = min(t0 for t0, t1, n, a in tr["iDMA gather"]); win1 = max(t1 for t0, t1, n, a in tr["iDMA gather"])
    rows = []
    for (t_open, j), (t_next, j2) in zip(opens[:-1], opens[1:]):
        pitch = t_next - t_open
        busy = collections.Counter(); wait = 0.0; ivals = []
        for t0, t1, n, a in cc:
            if t0 < t_open or t0 >= t_next: continue
            st = a.get("stage")
            d = min(t1, t_next) - t0
            if st in CONTROL:
                ivals.append((t0, min(t1, t_next)))
                if st != 15: busy[CONTROL[st]] += d                   # leaf kinds; 'open' is a container of several of them
            elif st in WAIT: wait += d
            elif st == 4: pass
            else: busy['other'] += d; ivals.append((t0, min(t1, t_next)))
        # the control core's busy time is the union of its marker intervals (markers nest: open > bookkeeping, reset, ...)
        union = 0.0; cur = None
        for a0, a1 in sorted(ivals):
            if cur is None or a0 > cur[1]:
                if cur: union += cur[1] - cur[0]
                cur = [a0, a1]
            else: cur[1] = max(cur[1], a1)
        if cur: union += cur[1] - cur[0]
        inflight = sum(1 for t0, jj in opens if t0 <= t_open and rets.get(jj, 1e18) > t_open)
        rows.append(dict(job=j, open_us=round(t_open, 3), pitch_us=round(pitch, 3), control_us=round(union, 3), wait_us=round(wait, 3),
                         idle_us=round(max(0.0, pitch - union - wait), 3), gather_us=round(gather.get(j, 0.0), 3), batches=batches.get(j, 0),
                         chain_us=round(back_end.get(j, t_open) - t_open, 3), inflight=inflight,
                         **{"c_" + k.replace(" ", "_"): round(v, 3) for k, v in busy.items()}))
    return dict(rows=rows, dma_busy_share=dma_busy / (win1 - win0) if win1 > win0 else 0.0, window_us=win1 - win0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--csv"); a = ap.parse_args()
    X = load(a.trace); pids = sorted(set(e["pid"] for e in X))
    per = {p: owner_pitch(X, p) for p in pids}; per = {p: r for p, r in per.items() if r}
    out = []
    for p, r in per.items():
        rows = r["rows"]; med = lambda k: statistics.median(x[k] for x in rows); mean = lambda k: statistics.mean(x[k] for x in rows)
        out.append(dict(cluster=p, jobs=len(rows) + 1, window_us=round(r["window_us"], 2), dma_busy_share=round(100 * r["dma_busy_share"], 1),
                        pitch_med=round(med("pitch_us"), 3), pitch_mean=round(mean("pitch_us"), 3), control_med=round(med("control_us"), 3),
                        wait_med=round(med("wait_us"), 3), idle_med=round(med("idle_us"), 3), gather_med=round(med("gather_us"), 3),
                        chain_med=round(med("chain_us"), 3), inflight_mean=round(mean("inflight"), 2), batches_mean=round(mean("batches"), 2),
                        headroom_med=round(med("pitch_us") - med("gather_us"), 3)))
    busiest = max(out, key=lambda o: o["dma_busy_share"]); median_owner = sorted(out, key=lambda o: o["pitch_med"])[len(out) // 2]
    for lab, o in (("busiest owner (DMA busy)", busiest), ("median owner (by pitch)", median_owner)):
        print(f"== {lab}: cluster {o['cluster']}, {o['jobs']} jobs, window {o['window_us']:.1f} us, DMA busy {o['dma_busy_share']:.1f} %")
        print(f"   pitch {o['pitch_med']:.3f} us (mean {o['pitch_mean']:.3f}) = control core busy {o['control_med']:.3f} + waits {o['wait_med']:.3f} + other idle {o['idle_med']:.3f}")
        print(f"   gather per job {o['gather_med']:.3f} us ({o['batches_mean']:.1f} batches), chain open->last back GEMM {o['chain_med']:.3f} us, jobs in flight at open {o['inflight_mean']:.2f}")
        print(f"   headroom (pitch - gather) {o['headroom_med']:.3f} us = {100 * o['headroom_med'] / o['pitch_med']:.0f} % of the pitch")
    allp = [o["pitch_med"] for o in out]; allg = [o["gather_med"] for o in out]; alld = [o["dma_busy_share"] for o in out]
    print(f"== all {len(out)} owners: pitch median {statistics.median(allp):.3f} us (min {min(allp):.3f}, max {max(allp):.3f}); gather per job median {statistics.median(allg):.3f}; DMA busy median {statistics.median(alld):.1f} % max {max(alld):.1f} %")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
