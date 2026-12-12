#!/usr/bin/env python3
"""Step 10 round twelve: the fetch unit's issued blocks and the job FIFO's pushed headers of one cluster, from a diagnostic
simulation log (SSW_EXTRA_TRACES + SSW_KEEP_MARKERS). Prints per block: time, pointer, index, mode, the three tags and the
condition words; per header: ntok. Usage: cb_blocks.py LOG CLUSTER [--from-us T] [--last N]"""
import re, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('log'); ap.add_argument('cluster', type=int)
ap.add_argument('--from-us', type=float, default=0.0); ap.add_argument('--last', type=int, default=0)
a = ap.parse_args()
cf = re.compile(r'^(\d+): \d+: \[/chip/cluster_%d/cmd_fetch/trace\s*\] \[CmdFetch\] issued ptr 0x([0-9a-f]+) g (\d+) mode (\d+) words(.*)$' % a.cluster)
jf = re.compile(r'^(\d+): \d+: \[/chip/cluster_%d/job_fifo/trace\s*\] \[JobFifo\] pushed (\d+) tail (\d+) hdr (.*)$' % a.cluster)
def cond(w):
    i, t = w >> 28, w & 0x0FFFFFFF
    return 'none' if i == 15 else '%s>=%d' % ({0: 'D1', 1: 'D2', 2: 'RM', 3: 'TR', 4: 'SM', 5: 'BT', 6: 'JP', 7: 'JR'}.get(i, 'c%d' % i), t)
def tag(w):
    t = w >> 8
    return '(%d,%d,%d)%s' % (t >> 20, (t >> 8) & 0xfff, t & 0xff, '|z' if w & 1 else '')
rows = []
with open(a.log, 'rb') as f:
    for raw in f:
        line = raw.decode('utf-8', 'replace')
        m = cf.match(line)
        if m:
            t = int(m[1]) / 1e6
            if t < a.from_us: continue
            w = [int(x, 16) for x in m[5].split()]
            rows.append(('B', t, 'ptr %s g %3s m%s | front m=%d c=%s %s %s tag %s | tr m=%d c=%s %s tag %s | back m=%d c=%s %s tag %s' % (
                m[2], m[3], m[4], w[0], cond(w[8]), cond(w[9]), cond(w[10]), tag(w[11]), w[12], cond(w[17]), cond(w[18]), tag(w[20]),
                w[22], cond(w[29]), cond(w[30]), tag(w[32]))))
            continue
        m = jf.match(line)
        if m:
            t = int(m[1]) / 1e6
            if t < a.from_us: continue
            h = [int(x, 16) for x in m[4].split()]
            rows.append(('H', t, 'pushed %s tail %s flag %d req %d rslot %d ntok %d' % (m[2], m[3], h[0], h[1], h[2], h[3])))
if a.last: rows = rows[-a.last:]
for k, t, s in rows: print('%s %10.3f us  %s' % (k, t, s))
