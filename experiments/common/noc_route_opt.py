#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 4 P1C: static, deadlock-free response routes that minimise the busiest link.

Flows: read responses on the wide network, from every HBM NI to every cluster (balanced all-to-all,
equal weight). Candidates per flow: the two one-turn minimal paths (X first / Y first, with the
model's border rule: never travel along a border position). Greedy local search from all-XY: switch
a flow to its other path when that lowers (max link load, sum of squared loads) AND keeps the
response channel-dependency graph acyclic (noc_cdg_check). Requests keep XY (separate class).

Output: a route table for the router model (env FLOONOC_ROUTE_TABLE), one line per (flow, router):
`inject_x inject_y dest_x dest_y router_x router_y next_x next_y`, plus a summary.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noc_cdg_check as C   # noqa: E402


def load(paths, weights):
    c = Counter()
    for f, p in paths.items():
        for ch in p:
            if ch[1] != 'eject':
                c[ch] += weights[f]
    return c


def objective(c):
    v = list(c.values())
    return (max(v), sum(x*x for x in v))


def acyclic(paths):
    edges = set()
    for p in paths.values():
        edges.update(zip(p, p[1:]))
    return C.find_cycle(edges) is None


def optimise(flows, weights):
    paths = {f: C.path(f[0], f[1], 0) for f in flows}
    assert acyclic(paths)
    best = objective(load(paths, weights))
    improved = True
    while improved:
        improved = False
        for f in sorted(flows, key=lambda f: -weights[f]):
            alt = C.path(f[0], f[1], 1)
            if alt == paths[f]:
                continue
            old = paths[f]
            paths[f] = alt
            obj = objective(load(paths, weights))
            if obj < best and acyclic(paths):
                best, improved = obj, True
            else:
                paths[f] = old
    return paths, best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, help='route table file to write')
    a = ap.parse_args()
    flows = [(h, c) for h in C.HBMS for c in C.CLUSTERS]
    weights = {f: 1.0 for f in flows}
    for name, order in (('xy', 0), ('yx', 1)):
        p = {f: C.path(f[0], f[1], order) for f in flows}
        print(f'{name:10} max link load {objective(load(p, weights))[0]:.0f} flows (each HBM sends 16)')
    paths, (mx, sq) = optimise(flows, weights)
    n_y = sum(1 for f in flows if paths[f] != C.path(f[0], f[1], 0))
    print(f'optimised  max link load {mx:.0f} flows; {n_y} of {len(flows)} flows use Y first; response CDG acyclic: {acyclic(paths)}')
    lines = []
    for (src, dst), p in paths.items():
        for a_, b in p:
            if b != 'eject' and a_ in C.ROUTERS:
                lines.append(f'{src[0]} {src[1]} {dst[0]} {dst[1]} {a_[0]} {a_[1]} {b[0]} {b[1]}')
    Path(a.out).write_text('\n'.join(lines) + '\n')
    print(f'wrote {len(lines)} entries -> {a.out}')


if __name__ == '__main__':
    main()
