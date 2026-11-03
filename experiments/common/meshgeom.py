#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mesh geometry for SoftHier meshes of any size N x N (mesh scaling experiment).

Positions follow flex_cluster.py / topology.py: cluster c at (c % N + 1, c // N + 1); HBM channels on the
border, channel ids W0..W(N-1), N0.., E0.., S0.. at (0, i+1), (i+1, N+1), (N+1, i+1), (i+1, 0).
`path()` reproduces the SoftHier FlooNoC v2 router's XY next-hop function including its border rule
(floonoc_router_v2.cpp get_next_router_pos, order 0).
"""
from collections import defaultdict


def cluster_pos(c, n):
    return (c % n + 1, c // n + 1)


def channel_pos(ch, n, memory='hbm'):
    if memory == 'mem3d':             # stacked channel ch sits on cluster ch
        return cluster_pos(ch, n)
    edge, i = divmod(ch, n)
    return [(0, i + 1), (i + 1, n + 1), (n + 1, i + 1), (i + 1, 0)][edge]


def channel_label(ch, n, memory='hbm'):
    if memory == 'mem3d':
        return f'M{ch}'
    edge, i = divmod(ch, n)
    return 'WNES'[edge] + str(i)


def path(src, dst, n):
    """Channels (from, to) of an XY route from NI position src to NI position dst; the last one is the
    ejection (router, 'eject') when dst is a cluster."""
    d = n + 2
    inside = lambda p: 1 <= p[0] <= n and 1 <= p[1] <= n

    def attach(p):
        if inside(p):
            return p
        x, y = p
        for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if inside(q):
                return q

    def nxt(cur, dst):
        x, y = cur
        dx, dy = dst
        if dx != x:
            nx_ = x - 1 if dx < x else x + 1
            if (nx_ != 0 and nx_ != d - 1) or y == dy:
                return (nx_, y)
        return (x, y - 1 if dy < y else y + 1)

    chans, cur = [], attach(src)
    if cur != src:
        chans.append((src, cur))
    while cur != dst:
        nx_ = nxt(cur, dst)
        chans.append((cur, nx_))
        if not inside(nx_):
            return chans
        cur = nx_
    chans.append((cur, 'eject'))
    return chans


def static_bound(flows, n, link_gbps=64.0, memory='hbm'):
    """flows: iterable of (channel id, cluster id, bytes) on the read-data return network (XY).
    Returns (total bytes / busiest-channel time) in GB/s. With memory='mem3d' a flow from a channel to
    its own cluster is a loopback and loads no mesh link (it still counts in the total)."""
    load, total = defaultdict(float), 0.0
    for ch, c, b in flows:
        total += b
        src, dst = channel_pos(ch, n, memory), cluster_pos(c, n)
        if src == dst:
            continue
        for l in path(src, dst, n):
            load[l] += b
    return total / (max(load.values()) / link_gbps) if load else float('inf')
