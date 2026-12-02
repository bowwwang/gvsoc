#!/usr/bin/env python3
"""What the owner's control core (core 0) does per job, from a Perfetto trace of a dataflow-B run with the kernel's stage
markers (trace_stages=1: coarse spans; trace_stages=2: the fine control-core breakdown). For every cluster the slices of the
core-0 tracks (owner role and requester role) are grouped by step; the table gives, per step, the time per job (sum over the
window / number of jobs), the number of slices per job and the median slice, plus the share of the window core 0 is inside any
marked step. --job N --cluster C lists one job's events on every track of that cluster (core 0 and the engines), in time order.
Usage: trace_core0_steps.py <perfetto.json> [--cluster C] [--job N] [--clusters a,b,c]
"""
import argparse, json, re, statistics as st
from collections import defaultdict

WHAT = {   # step name -> what core 0 does there (plain words)
    'pull list': 'take: start the DMA that copies the job\'s position list from the requester',
    'pull Q': 'take: start the DMA that copies the query vector (2 KiB) from the requester',
    'take next job': 'take: scan the mailbox for a header and copy it',
    'open next job': 'open: the whole set-up of a job on core 0 (coarse envelope)',
    'wait list+Q': 'open: wait until the list and the query have landed',
    'reset context': 'open: wait for the previous partial of this context, free the mailbox slot, zero the running max, sum and output',
    'enqueue Q^T': 'open: enqueue the transpose of the query on the transpose engine',
    'issue K rows': 'open, per batch: write the gather descriptor for the batch\'s K rows',
    'issue V rows': 'open, per batch: write the gather descriptor for the batch\'s V rows',
    'enqueue K.Q^T': 'open, per batch: enqueue the front matrix command (scores = K . Q^T)',
    'enqueue V^T': 'open, per batch: enqueue the transpose of the batch\'s V rows',
    'enqueue V^T.P^T': 'open, per batch: enqueue the back matrix command (output += V^T . P^T)',
    'publish batch': 'open, per batch: write the batch-table entry for the softmax cores and bump the counter',
    'issue partial': 'return: start the two DMAs that send the partial output and its head to the requester',
    'partial return': 'return: start the two DMAs that send the partial output and its head to the requester',
    'ticket (atomic)': 'return: fetch a ticket from the requester\'s arrival counter (atomic add over the sync bus)',
    'scoreboard wait': 'wait on a scoreboard counter (an engine has not finished something core 0 needs)',
    'merge fold': 'requester role: fold one arrived partial into the running result (vector ops + two matrix commands)',
    'send': 'requester role: send the query\'s headers to its owners',
    'merge': 'requester role: final merge of a query',
    'wait for a job (poll)': 'owner role idle: no header to take / no job to open; serving the requester role',
    'sleep for a job': 'owner role asleep on the scoreboard: no header pushed yet, or no free context (job FIFO)',
    'command block': 'open, per batch: write the three engine commands as a 33-word block in local memory and hand one pointer to the fetch unit',
    'bookkeeping': 'core 0 inside a job but in no marked step (loop control, flag reads, the scan)',
}


def key(n):
    n = n.split(':')[0] if n.startswith('scoreboard wait') else n
    n = re.sub(r'\s+(job|b|q)\s*\d+\b', '', n); n = re.sub(r'\s+\d+$', '', n); n = re.sub(r'\s+b\d+$', '', n)
    return n.strip()


def load(path):
    d = json.load(open(path)); ev = d['traceEvents'] if isinstance(d, dict) else d
    tn = {(e['pid'], e['tid']): e['args']['name'] for e in ev if e.get('ph') == 'M' and e.get('name') == 'thread_name'}
    return tn, [e for e in ev if e.get('ph') == 'X']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace'); ap.add_argument('--cluster', type=int, default=None); ap.add_argument('--job', type=int, default=None)
    ap.add_argument('--clusters', default=None, help='comma-separated cluster ids for the table (default: all owners)')
    a = ap.parse_args()
    tn, X = load(a.trace)
    pids = sorted({e['pid'] for e in X})
    sel = [int(c) for c in a.clusters.split(',')] if a.clusters else pids
    per = defaultdict(float); cnt = defaultdict(int); durs = defaultdict(list); njobs = 0; window = 0.0; marked = 0.0; pitch = []
    for pid in sel:
        c0 = [e for e in X if e['pid'] == pid and tn.get((pid, e['tid'])) in ('owner job (core 0)', 'requester (core 0)')]
        jobs = sorted([e for e in c0 if e['name'].startswith('job')], key=lambda e: e['ts'])
        if not jobs:
            continue
        njobs += len(jobs)
        pitch += [b['ts'] - x['ts'] for x, b in zip(jobs, jobs[1:])]
        t0 = min(e['ts'] for e in c0); t1 = max(e['ts'] + e['dur'] for e in c0); window += t1 - t0
        iv = sorted((e['ts'], e['ts'] + e['dur']) for e in c0 if not e['name'].startswith('job') and not e['name'].startswith('wait for a job') and key(e['name']) != 'bookkeeping')
        cur = None
        for s, t in iv:
            if cur and s <= cur[1]: cur[1] = max(cur[1], t)
            else:
                if cur: marked += cur[1] - cur[0]
                cur = [s, t]
        if cur: marked += cur[1] - cur[0]
        for e in c0:
            k = key(e['name'])
            if k == 'job': continue
            per[k] += e['dur']; cnt[k] += 1; durs[k].append(e['dur'])
    print(f'{len(sel)} clusters, {njobs} jobs; job pitch (start to next start) median {st.median(pitch):.2f} us; core 0 inside a marked step {100*marked/window:.0f} % of its window')
    print(f"{'step':24s} {'us/job':>7s} {'n/job':>6s} {'median':>7s}  what core 0 does")
    for k, v in sorted(per.items(), key=lambda kv: -kv[1]):
        print(f'{k:24s} {v/njobs:7.3f} {cnt[k]/njobs:6.2f} {st.median(durs[k]):7.3f}  {WHAT.get(k, "")}')
    if a.job is not None:
        pid = a.cluster if a.cluster is not None else sel[0]
        rows = sorted([e for e in X if e['pid'] == pid and not tn[(pid, e['tid'])].startswith('softmax')], key=lambda e: e['ts'])
        jobs = sorted([e for e in rows if e['name'].startswith('job')], key=lambda e: e['ts'])
        j = jobs[a.job]; lo, hi = j['ts'] - 0.2, j['ts'] + j['dur'] + 0.2
        print(f"\ncluster {pid}, {j['name']}: {j['ts']:.2f} .. {j['ts']+j['dur']:.2f} us (next job starts {jobs[a.job+1]['ts']:.2f})")
        for e in rows:
            if e['ts'] + e['dur'] >= lo and e['ts'] <= hi and e['dur'] > 0.002:
                print(f"  {e['ts']-j['ts']:7.3f} +{e['dur']:6.3f}  {tn[(pid, e['tid'])]:20s} {e['name'][:72]}")


if __name__ == '__main__':
    main()
