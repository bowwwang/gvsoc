#!/usr/bin/env python3
"""Head-of-line blocking in the engines' command queues, measured on the step-9 Perfetto stage traces (no new run).

For every engine command of every cluster the trace gives its start and end (the engine's slice) and the control core's
markers give its enqueue time; its READY time is rebuilt from the kernel's condition formulas (ssw_dataflow_b_sb.h) and
the end times of the completions they name. A command's waiting after it is ready splits into 'engine busy' (another
command runs) and 'head blocked' (the engine is idle, an older command of the queue is not ready): the second part is
what a port that may start any ready command (several in-order queues, or a window) recovers. Two enqueue scenarios:
'actual' (the markers) and 'at job open' (every block of a job posted when the job opens, the protocol's composition once
per job). Usage: head_blocking.py TRACE.json.gz [--csv OUT] [--cluster PID]"""
import argparse, collections, csv, gzip, json, re, statistics
from pathlib import Path

NDESC, SMCORES = 2, 7
JB = re.compile(r'job (\d+) b(\d+)')


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f: ev = json.load(f)["traceEvents"]
    return [e for e in ev if e.get("ph") == "X"]


def jb(name):
    m = JB.search(name); return (int(m.group(1)), int(m.group(2))) if m else None


def cluster_commands(X, pid, scenario, ndesc=3, nbuf=2):
    """Commands of one cluster: dict engine -> list of (kind, key, enqueue, ready, start, end) in start order.
    Every track lists the cluster's batches in the same global order g (the engines' queues are in order and the control
    core issues batch after batch), so the g-th K slice, V slice, score GEMM, back GEMM, transpose, publish marker and
    softmax slice per core all belong to batch g; the control core's markers number jobs modulo 16, the engine slices
    uniquely, so alignment is by order, not by name. ndesc: landing slots of the gather ring (the traced runs use 3);
    nbuf: score / probability / transposed-V buffers (2)."""
    tr = collections.defaultdict(list)
    for e in X:
        if e["pid"] == pid: tr[e["tid"]].append((e["ts"], e["ts"] + e.get("dur", 0.0), e["name"], e.get("args", {})))
    for v in tr.values(): v.sort()
    cc = tr["owner job (core 0)"]
    job_open = {int(n.split()[1]): t0 for t0, t1, n, a in cc if a.get("stage") == 4}
    issue_k = [t0 for t0, t1, n, a in cc if a.get("stage") == 22]
    issue_v = [t0 for t0, t1, n, a in cc if a.get("stage") == 23]
    blocks = [t1 for t0, t1, n, a in cc if a.get("stage") == 49]
    kslice = [(t0, t1, n) for t0, t1, n, a in tr["iDMA gather"] if n.startswith("K rows")]
    vslice = [(t0, t1, n) for t0, t1, n, a in tr["iDMA gather"] if n.startswith("V rows")]
    front = [(t0, t1) for t0, t1, n, a in tr["RedMule"] if n.startswith("front")]
    back = [(t0, t1) for t0, t1, n, a in tr["RedMule"] if n.startswith("back")]
    merges = [(t0, t1, n) for t0, t1, n, a in tr["RedMule"] if not (n.startswith("front") or n.startswith("back"))]
    vt = [(t0, t1) for t0, t1, n, a in tr["transpose"] if n.startswith("V^T")]
    sm = {c: [t1 for t0, t1, n, a in tr.get(f"softmax core {c}", []) if a.get("stage") == 9] for c in range(1, SMCORES + 1)}
    nb = min(len(kslice), len(vslice), len(front), len(back), len(vt), *[len(v) for v in sm.values()])
    if nb == 0: return {}
    def job_of(g):
        k = jb(kslice[g][2]); return k[0] if k else None
    def enq(g, marker):
        if scenario == "open":
            t = job_open.get(job_of(g)); return t if t is not None else marker
        return marker
    def softmax_done(g):
        return -1e18 if g < 0 else max(sm[c][g] for c in range(1, SMCORES + 1))
    def back_end(g):
        return -1e18 if g < 0 else back[g][1]
    out = collections.defaultdict(list)
    for g in range(nb):
        mk = issue_k[g] if g < len(issue_k) else kslice[g][0]
        mv = issue_v[g] if g < len(issue_v) else vslice[g][0]
        mb = blocks[g] if g < len(blocks) else max(mk, mv)
        slot_free = back_end(g - ndesc)
        out["DMA gather"].append(("K rows", g, enq(g, mk), min(slot_free, kslice[g][0]), kslice[g][0], kslice[g][1]))   # ready clamped at the
        out["DMA gather"].append(("V rows", g, enq(g, mv), min(slot_free, vslice[g][0]), vslice[g][0], vslice[g][1]))   # start: converter boundary
        out["RedMule"].append(("front", g, enq(g, mb), max(kslice[g][1], softmax_done(g - nbuf)), front[g][0], front[g][1]))
        out["transpose"].append(("V^T", g, enq(g, mb), max(vslice[g][1], back_end(g - nbuf)), vt[g][0], vt[g][1]))
        out["RedMule"].append(("back", g, enq(g, mb), max(softmax_done(g), vt[g][1]), back[g][0], back[g][1]))
    for t0, t1, n in merges:                                   # merge ops: enqueued when ready (the merge core issues them)
        out["RedMule"].append(("merge", n[:12], t0 - 1e-6, t0 - 1e-6, t0, t1))
    for eng in out: out[eng].sort(key=lambda c: c[4])
    return out


def analyse(cmds):
    """Per engine: busy, idle, recoverable idle (head blocked, a younger command ready, engine idle), per-kind delays."""
    res = {}
    for eng, lst in cmds.items():
        if not lst: continue
        t_first, t_last = min(c[4] for c in lst), max(c[5] for c in lst)
        busy = sum(c[5] - c[4] for c in lst)
        # events: scan the queue in order; the head at time t is the oldest not-started command
        events = sorted(set([c[2] for c in lst] + [c[3] for c in lst] + [c[4] for c in lst] + [c[5] for c in lst]))
        recover = 0.0; delay_kind = collections.defaultdict(float); n_kind = collections.Counter(); blocked_kind = collections.Counter()
        for a, b in zip(events[:-1], events[1:]):
            t = a; span = b - a
            if span <= 0: continue
            running = any(c[4] <= t < c[5] for c in lst)
            if running: continue
            pending = [c for c in lst if c[2] <= t < c[4]]          # enqueued, not started
            if not pending: continue
            head = pending[0]
            if head[3] > t and any(c[3] <= t for c in pending[1:]):   # head not ready, a younger one ready, engine idle
                recover += span
                for c in pending[1:]:
                    if c[3] <= t: delay_kind[c[0]] += span; blocked_kind[c[0]] += 1
        for c in lst: n_kind[c[0]] += 1
        res[eng] = dict(window=t_last - t_first, busy=busy, idle=t_last - t_first - busy, recover=recover,
                        kinds={k: (n_kind[k], delay_kind.get(k, 0.0)) for k in n_kind})
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--csv"); ap.add_argument("--cluster", type=int)
    a = ap.parse_args(); X = load(a.trace)
    pids = sorted(set(e["pid"] for e in X)); rows = []
    for scenario in ("actual", "open"):
        per = {}
        for pid in pids:
            r = analyse(cluster_commands(X, pid, scenario)); per[pid] = r
            for eng, d in r.items():
                rows.append(dict(scenario=scenario, cluster=pid, engine=eng, window_us=round(d["window"], 3), busy_us=round(d["busy"], 3),
                                 idle_us=round(d["idle"], 3), recoverable_us=round(d["recover"], 3),
                                 recoverable_pct_window=round(100 * d["recover"] / d["window"], 2) if d["window"] else 0,
                                 recoverable_pct_idle=round(100 * d["recover"] / d["idle"], 2) if d["idle"] else 0,
                                 kinds=";".join(f"{k}:{n}:{round(dl, 3)}" for k, (n, dl) in d["kinds"].items())))
        busiest = max(pids, key=lambda p: per[p].get("RedMule", {}).get("busy", 0))
        print(f"\n== scenario {scenario}: busiest owner cluster {busiest}")
        for eng, d in per[busiest].items():
            print(f"   {eng:12s} window {d['window']:8.1f} us  busy {d['busy']:7.1f}  idle {d['idle']:7.1f}  recoverable idle {d['recover']:6.2f} us "
                  f"({100 * d['recover'] / d['window']:.2f} % of window, {100 * d['recover'] / max(d['idle'], 1e-9):.1f} % of idle)  "
                  + ", ".join(f"{k}: n={n} delayed {dl:.2f} us" for k, (n, dl) in d["kinds"].items()))
        for eng in ("RedMule", "transpose", "DMA gather"):
            vals = [100 * per[p][eng]["recover"] / per[p][eng]["window"] for p in pids if eng in per[p] and per[p][eng]["window"] > 0]
            bz = [100 * per[p][eng]["busy"] / per[p][eng]["window"] for p in pids if eng in per[p] and per[p][eng]["window"] > 0]
            if vals: print(f"   all clusters, {eng:10s}: recoverable idle % of window  median {statistics.median(vals):.2f}  max {max(vals):.2f}  mean {statistics.mean(vals):.2f} | busy % of window median {statistics.median(bz):.1f} max {max(bz):.1f}")
        heavy = [p for p in pids if 100 * per[p]["DMA gather"]["busy"] / per[p]["DMA gather"]["window"] > 90]
        if heavy:
            v = [100 * per[p]["RedMule"]["recover"] / per[p]["RedMule"]["window"] for p in heavy]
            print(f"   owners with the DMA busy > 90 % of their window: {len(heavy)}; their tensor-unit recoverable idle % median {statistics.median(v):.2f} max {max(v):.2f}")
        front_delay = [sum(dl for k, (n, dl) in per[p]["RedMule"]["kinds"].items() if k == "front") / max(1, sum(n for k, (n, dl) in per[p]["RedMule"]["kinds"].items() if k == "front")) for p in pids]
        print(f"   mean delay of a score GEMM behind a blocked head, per owner: median {statistics.median(front_delay):.3f} us  max {max(front_delay):.3f} us")
    if a.csv:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            per = {}
            for pid in pids: per[pid] = analyse(cluster_commands(X, pid, "actual"))
            xs = [100 * per[p]["DMA gather"]["busy"] / per[p]["DMA gather"]["window"] for p in pids]
            ys = [100 * per[p]["RedMule"]["recover"] / per[p]["RedMule"]["window"] for p in pids]
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
            ax.scatter(xs, ys, s=22, color="#1269B0"); ax.set_xlabel("DMA gather busy, % of the owner's window"); ax.set_ylabel("tensor unit idle while its head is blocked\nand a younger command is ready, % of the window")
            ax.set_title("Head-of-line blocking of the tensor unit, 64 owners (convoy, 64 requesters, 16-token blocks)", fontsize=9)
            ax.grid(True, color="#e6e6e6", lw=0.5); [ax.spines[k].set_visible(False) for k in ("top", "right")]
            fig.tight_layout(); fig.savefig(Path(str(Path(a.csv).with_suffix(".png")).replace("_table_", "_scatter_"))); plt.close(fig)
            print("wrote", str(Path(a.csv).with_suffix(".png")).replace("_table_", "_scatter_"))
        except Exception as ex:
            print("figure skipped:", ex)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
