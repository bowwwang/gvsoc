#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Channel-dependency-graph (CDG) deadlock check for the SoftHier FlooNoC v2 wide network.

Re-implements the router's next-hop function (pulp/chips/soft_hier_old/floonoc_v2/
floonoc_router_v2.cpp get_next_router_pos, including the border rule and the exp4 orders
0 = X first, 1 = Y first, 2 = by injecting side) and the NI attachment of border NIs
(floonoc_v2.py _ni_router_pos: x+1, x-1, y+1, y-1 first router found). It enumerates every flow
the network can carry for a routing mode, builds the dependency edges between consecutive
channels (directed links) and reports a cycle if one exists. An acyclic CDG means the routing
cannot deadlock on this network (Dally & Seitz). Mesh: 6 x 6 positions, routers at 1..4.
"""
import itertools
import sys

DIM = 6
ROUTERS = {(x, y) for x in range(1, 5) for y in range(1, 5)}
CLUSTERS = sorted(ROUTERS)
HBMS = sorted({(0, y) for y in range(1, 5)} | {(5, y) for y in range(1, 5)} |
              {(x, 0) for x in range(1, 5)} | {(x, 5) for x in range(1, 5)})


def attach(p):
    """Router a border NI injects into (the NI at a router position uses that router)."""
    if p in ROUTERS:
        return p
    x, y = p
    for q in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
        if q in ROUTERS:
            return q
    raise ValueError(p)


def next_hop(cur, dst, order, inject_x):
    x, y = cur
    dx, dy = dst
    if (dx, dy) == (x, y):
        return cur
    if order == 2:
        order = 1 if inject_x in (0, DIM-1) else 0
    if order == 1:
        if dy != y:
            ny = y-1 if dy < y else y+1
            if (ny != 0 and ny != DIM-1) or x == dx:
                return (x, ny)
        return (x-1 if dx < x else x+1, y)
    if dx != x:
        nx = x-1 if dx < x else x+1
        if (nx != 0 and nx != DIM-1) or y == dy:
            return (nx, y)
    return (x, y-1 if dy < y else y+1)


def path(src, dst, order):
    """Channels (from, to) used by a flow from NI src to NI dst."""
    chans, cur = [], attach(src)
    if cur != src:
        chans.append((src, cur))
    for _ in range(40):
        if cur == dst:
            chans.append((cur, 'eject'))
            return chans
        nxt = next_hop(cur, dst, order, src[0])
        if nxt == cur:                      # reached the router of the destination NI position
            chans.append((cur, 'eject'))
            return chans
        chans.append((cur, nxt))
        if nxt not in ROUTERS:              # entered a border NI: delivered
            return chans
        cur = nxt
    raise RuntimeError(f'no route {src}->{dst}')


def flows(mode):
    """(src, dst, order) of all wide-network flows for a routing mode (req order, rsp order)."""
    req, rsp = mode
    out = []
    for s, d in itertools.product(CLUSTERS, CLUSTERS + HBMS):     # wide write requests
        if s != d:
            out.append((s, d, req))
    for s, d in itertools.product(CLUSTERS + HBMS, CLUSTERS):     # read responses back to clusters
        if s != d:
            out.append((s, d, rsp))
    return out


def find_cycle(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, set()).add(b)
    state, stack = {}, []

    def dfs(u):
        state[u] = 1; stack.append(u)
        for v in graph.get(u, ()):
            if state.get(v) == 1:
                return stack[stack.index(v):] + [v]
            if not state.get(v):
                c = dfs(v)
                if c:
                    return c
        state[u] = 2; stack.pop()
        return None
    sys.setrecursionlimit(10000)
    for u in list(graph):
        if not state.get(u):
            c = dfs(u)
            if c:
                return c
    return None


def check(name, mode, cls=None):
    """cls: None = both classes on one channel (model), 'req' / 'rsp' = one class alone
    (RTL WideRwDecouple = Phys: wide reads and writes on separate physical channels)."""
    edges = set()
    fl = flows(mode)
    if cls == 'req':
        fl = [f for f in fl if f[1] in CLUSTERS + HBMS and f[0] in CLUSTERS and f[2] == mode[0]][:len(CLUSTERS)*(len(CLUSTERS)+len(HBMS)-1)]
    elif cls == 'rsp':
        fl = fl[len(CLUSTERS)*(len(CLUSTERS)+len(HBMS)-1):]
    name = name + ('' if cls is None else f' [{cls} only]')
    for s, d, o in fl:
        p = path(s, d, o)
        edges.update(zip(p, p[1:]))
    cyc = find_cycle(edges)
    print(f'{name:28} req/rsp order {mode}: {len(edges)} dependencies -> '
          + ('ACYCLIC (deadlock-free)' if not cyc else f'CYCLE: {" -> ".join(map(str, cyc[:8]))} ...'))
    return cyc is None


if __name__ == '__main__':
    ok = True
    for name, mode in (('xy', (0, 0)), ('yx', (1, 1)), ('xy_mirrored', (0, 1)), ('yx_mirrored', (1, 0)),
                       ('rsp_src_side', (0, 2))):
        check(name, mode)
        for cls in ('req', 'rsp'):
            ok &= check(name, mode, cls)
    print('per-class result (decoupled channels):', 'all acyclic' if ok else 'some class has a cycle')
    sys.exit(0 if ok else 1)
