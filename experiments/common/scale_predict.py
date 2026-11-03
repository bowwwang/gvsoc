import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
LINK, CHAN = 64.0, 52.0
def run(N):
    D = N + 2
    routers = {(x, y) for x in range(1, N+1) for y in range(1, N+1)}
    clusters = sorted(routers, key=lambda p: (p[1], p[0]))            # cluster c at (c%N+1, c//N+1)
    chans = [(0, i+1) for i in range(N)] + [(i+1, N+1) for i in range(N)] + [(N+1, i+1) for i in range(N)] + [(i+1, 0) for i in range(N)]
    def attach(p):
        x, y = p
        for q in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
            if q in routers: return q
    def nxt(cur, dst):                                               # XY with the model's border rule
        x, y = cur; dx, dy = dst
        if dx != x:
            nx = x-1 if dx < x else x+1
            if (nx != 0 and nx != D-1) or y == dy: return (nx, y)
        return (x, y-1 if dy < y else y+1)
    def path(src, dst):
        ch, cur = [(src, attach(src))], attach(src)
        while cur != dst:
            n = nxt(cur, dst); ch.append((cur, n)); cur = n
        ch.append((cur, 'eject')); return ch
    C = len(chans)
    dist = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])
    cost = np.array([[dist(ch, cl) for cl in clusters] for ch in chans])
    ri, ci = linear_sum_assignment(cost)
    pair = {chans[r]: clusters[c] for r, c in zip(ri, ci)}
    def bound(flows):                                                 # flows: (channel, cluster, bytes)
        load = defaultdict(float); tot = 0
        for ch, cl, b in flows:
            tot += b
            for l in path(ch, cl): load[l] += b
        return tot / (max(load.values()) / LINK)
    K = 1024 * 256                                                    # bytes per channel
    local = [(ch, pair[ch], K) for ch in chans]
    req = [pair[ch] for ch in chans]
    a2a_c = [(ch, r, K / C) for ch in chans for r in req]
    a2a_all = [(ch, cl, K / len(clusters)) for ch in chans for cl in clusters]
    # rotating schedule among the C paired requesters (pair list ordered around the perimeter)
    order = chans
    steps = []
    for s in range(C):
        load = defaultdict(int)
        fl = [(order[k], pair[order[(k - s) % C]]) for k in range(C)]
        for ch, cl in fl:
            for l in path(ch, cl):
                if l[1] != 'eject': load[l] += 1
        kmax = max(load.values())
        steps.append(kmax)
    blk = K / C
    t = sum(blk / min(CHAN, LINK / k) for k in steps)
    lock = C * C * blk / t
    print(f'N={N:2}: clusters {N*N:3}, channels {C:2}; local mean hops {np.mean([dist(ch, pair[ch]) for ch in chans]):.2f}; '
          f'expected local {CHAN*C:6.0f} GB/s (HBM-limited); link limit local {bound(local):6.0f}, '
          f'A2A-C {bound(a2a_c):6.0f}, A2A-all {bound(a2a_all):6.0f} GB/s; rotating A2A-C lock-step {lock:5.0f} GB/s '
          f'(worst link per step: mean {np.mean(steps):.1f}, max {max(steps)})')
for N in (4, 8, 16): run(N)
