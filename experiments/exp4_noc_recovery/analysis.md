# Experiment 4 — analysis

55 completed simulations at E = 16 (stage tables list 4 / 10 / 24 / 16 / 8 runs; points shared
between stages are simulated once) plus 6 P4A runs that hung (see P4A), and static analyses. All
completed runs pass the full address audit. Settings: [README.md](README.md).
Reference: A local 1:1 = 831.7 GB/s (NI 64). η = bandwidth / 831.7.

## Short answer

| Mechanism tried | B remote 1:1 | C1 all-to-all, interleaved | C2 all-to-all, grouped |
| --- | ---: | ---: | ---: |
| baseline (XY, FIFO 2, 2 × 128-row descriptors) | 279 (η 0.34) | 318 (0.38) | 307 (0.37) |
| P3A best destination concurrency (D = 8) | — | — | 324 (0.39) |
| **P1 best routing (YX / XY-mirrored)** | **452 (0.54)** | — | 324 (0.39) |
| P2A FIFO 2 → 16 (XY-mirrored) | 451 | — | 326 (0.39) |
| P4A best descriptor split (8 × 32) | — | 334 (0.40) | — |

1. **B is a routing problem, and routing fixes most of it.** Responses that go Y first remove the
   overlapping XY paths: +62%. Only the response order matters (it carries the 256 B payload).
2. **All-to-all (C1, C2) is not fixed by any single RTL-aligned knob.** Routing order, FIFO depth,
   issue order and descriptor size each move it by ≤ 5–9%. η stays ≈ 0.4. Under the decision tree of
   the design, this points to "the mesh is poorly matched to large all-to-all KV movement" unless
   the half-rate jam effect below turns out to be a model artifact.
3. **Static link capacity is not the limit.** Under balanced all-to-all the busiest link must carry
   24 of 256 equal response flows for XY, YX and the best deadlock-free one-turn mix. Static bound
   ≈ 683 GB/s (η ≈ 0.82). Measured ≈ 320 GB/s, with the busiest link exactly at its static share.

## P0 — where the traffic waits

![p0](p0/p0_summary.png)

- A: links up to 0.81 flit/cycle and no blocking. B: few near-saturated links (0.82) on the slow
  pairs' paths. C1/C2: links only ~0.45 flit/cycle on average, but 0.56–0.59 cycles of
  downstream-full blocking per flit-hop.
- The jam sits at the **edge rows** under XY (router rows y = 1 and y = 4): their horizontal
  outputs are stalled 30–50% of the time, and the HBM injection ports at the edge/corner routers
  are blocked 45–57% of the time. Ejection into clusters is never stalled.
- Read-response beats are **single-flit packets** (model and RTL chimney), so wormhole locking plays
  no role (0 everywhere).
- Map: `p0/points/xy/C2_E16/t0/router_map.png`.

**Half-rate jam (measured, cause not isolated).** A wide output that is backpressured ≥ 8 cycles of
a 16-cycle window sends ≤ 8 flits, and flits + stalled cycles = 16: it alternates send / stall.
Same at FIFO depth 8. So a jammed link carries ≤ 0.5 flit/cycle whatever the buffer depth, which
explains why P2A does nothing. Reading the link protocol, the stall/unstall handshake alone should
sustain 1 flit/cycle. A candidate cause is round-robin merging along the edge rows ("parking-lot"),
but the per-port counters cannot confirm it. **This is the most important open question:** if it is
a model artifact, the all-to-all numbers here are pessimistic.

## P3A — destination concurrency

![p3a](p3a/p3a_destination_concurrency.png)

D = 1, 2, 4, 8, 16 → 307, 303, 322, 324, 322 GB/s. Larger D balances requester finish times
(aggregate up) but mixes regions at the endpoints (row opens 2.00 → 2.18, per-requester sum
350 → 326). The effects nearly cancel. NoC blocking is the same for every D.

## P1 — routing order

![p1](p1/p1_routing.png)

| Org | XY | YX | XY-mirrored | YX-mirrored |
| --- | ---: | ---: | ---: | ---: |
| A | 831.7 | 831.7 | 831.7 | 831.7 |
| B | 278.8 | 451.7 | 449.8 | 278.3 |
| C2 | 307.1 | 308.8 | 324.0 | 295.2 |

YX moves C2's hot spots from the horizontal edge-row links to the vertical edge-column links
(mirror image), so C2 does not improve. Corner routers carry two HBMs each (16 HBMs on 12 edge
routers); whichever dimension goes first, both corner HBMs leave on the same first link.

**Deadlock check** (`../common/noc_cdg_check.py`, channel-dependency graph of all wide flows):
XY and YX acyclic; mirrored modes have a cycle when wide writes and read responses share one wide
channel, but each class alone is acyclic — matching FlooNoC's rule that mirrored routing needs
`WideRwDecouple = Phys`. The P1 runs had no wide writes. A per-source split (W/E-HBM responses
Y first) has a cycle inside the response class, so it was not run.

## P1C — static min-max routes (analysis)
`../common/noc_route_opt.py`: greedy switching of flows between their two one-turn minimal paths
under an acyclic-CDG constraint. Max link load stays 24 flows (XY 24, YX 24). No better
deadlock-free static assignment exists in this path set, so P1C cannot help balanced all-to-all.
`p1c/route_table_a2a.txt` holds the (XY-equivalent) table for reference.

## P2A — router input FIFO depth (XY-mirrored)

![p2a](p2a/p2a_fifo_depth.png)

Depth 2 / 4 / 8 / 16: C2 324.0 / 325.5 / 327.6 / 326.3; B 449.8 / 449.1 / 450.3 / 450.7; A 831.7.
**Transient burst absorption is not the problem.**

## P4A — descriptors in flight (C1, XY)

![p4a](p4a/p4a_descriptors.png)

| descriptors × rows | 2 × 128 | 4 × 64 | 8 × 32 | 16 × 16 |
| --- | ---: | ---: | ---: | ---: |
| GB/s | 318.0 | 319.8 | 333.9 | 329.1 |
| rows in flight (all requesters) | 1,092 | 1,212 | 1,448 | 1,464 |
| mean row latency (ns) | 867 | 960 | 1,099 | 1,127 |

Smaller descriptors raise rows in flight by a third (consistent with the descriptor-level waiting
inferred in Experiment 3), but the extra rows mostly add latency in the jammed NoC: +5% at best.
**Model limitation found:** offering more rows than the 256 AXI burst slots (4 × 128, 8 × 128,
16 × 64) hangs the iDMA model at the start of the gather (killed after > 35 min without progress).

## Hypotheses / decision tree (design note)

| If … | Result |
| --- | --- |
| YX / mirrored routing recovers throughput | **B: yes (+62%)**; C2: no |
| static optimised routing recovers | no (max link load unchanged at 24 flows) |
| deeper FIFOs recover | no |
| VCs recover but FIFOs do not | not run (what-if; RTL VCs do not separate read responses; no wormhole HoL observed) |
| topology-aware phasing recovers | destination concurrency: no (≤ 5%) |
| descriptor queues recover C1 | no (≤ 5%) |
| none approaches local 1:1 | **this is the C1/C2 outcome** → owner-computes (P6) becomes the preferred direction, pending the half-rate check |

## Open points
1. Isolate the half-rate jam: two-router micro-test in the model, and the same pattern in the
   FlooNoC RTL testbench. Decides whether the all-to-all ceiling is real.
2. What-if (lower priority, not RTL): VCs per response destination quadrant — only useful if (1)
   shows real head-of-line effects.
3. P6 owner-computes: case A plus index/Q/partial traffic — largely estimable from A.
4. The iDMA hang with > 256 rows offered.
