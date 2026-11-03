# Experiment 6 — analysis

Settings: [README.md](README.md). Numbers are means of 2 trials (A: 1). Bounds are trace-weighted.

## Short answer

1. **Removing HoL ideally gives +31% for balanced all-to-all** (C2, E = 16: 307 → 403 GB/s with the
   same buffer capacity, 410 GB/s with large buffers). That recovers only **≈ 26% of the gap** to the
   683 GB/s static link bound (G_HoL = 0.26). C2 still runs at **0.6 of its bound**.
2. **The benefit is all in the wide (read-response) network.** VOQ on the wide network only gives the
   same result (402 / 411 GB/s).
3. **Buffer capacity, routing order and the NI limit are not the next bottleneck.** Large VOQ adds 2%,
   YX/XY-mirrored VOQ land at 372–398 GB/s, and allowing 256 outstanding requests makes VOQ *worse*
   (367 / 387 GB/s).
4. **Remote 1:1 (B) is different: VOQ takes it to 98.5% of its bound** (YX: 452 → 504 GB/s,
   G_HoL = 0.87). Once routing has removed B's overlapping paths, HoL was almost all of what remained.
5. **The HoL penalty grows with system size** (C2: +0% at E = 4, +13% at E = 8, +31% at E = 16), but
   the recovered share stays modest (G_HoL 0.02 / 0.17 / 0.26).
6. **Decision (agreed rule):** G_HoL ≲ 0.3 for all-to-all → router redesign alone has a poor return
   for distributed sparse gather; **owner-computes** should be the main direction. Router VOQ remains
   attractive for remote 1:1 patterns.

## S0 — micro-tests (GVSoC, flits/cycle)

| test | FIFO | shared VOQ | large VOQ |
| --- | ---: | ---: | ---: |
| single destination (p1, p3, p4_4, p7f_4) | 1.0 | 1.0 | 1.0 (shares unchanged, e.g. p7f_4 .063/.062/.125/.25/.5) |
| h2 2×2 random, per output | 0.746 / 0.758 | 0.872 / 0.898 | **0.953 / 0.978** |
| hc 2-router chain, total | 1.85 | 2.21 | 2.40 |
| hc4 edge-row bridge, total | 2.12 | 2.52 | 2.77 |

Large VOQ approaches the theoretical 100% throughput of VOQ with maximum matching (h2 ≈ 0.97).
Shared VOQ is in between: with only 3 slots, an input often fills with flits for one blocked output and
stalls the whole incoming link ("buffer hogging"). In VOQ runs the micro classifier's "hol" label for a
north exit means "no flit for this output" (demand-limited), not HoL.

## S1–S5 — system results (GB/s)

| case | FIFO | shared VOQ | large VOQ | static bound | η_static (FIFO → VOQ) | G_HoL (shared) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **C2, E = 16, XY** | **307.1** | **403.2** | **410.3** | **683** | 0.45 → 0.59 | **0.26** |
| C2, E = 16, YX | 308.8 | 397.9 | — | 683 | 0.45 → 0.58 | 0.24 |
| C2, E = 16, XY-mirrored | 324.0 | 371.6 | — | 683 | 0.47 → 0.54 | 0.13 |
| C2, E = 16, VOQ wide only | 307.1 | 402.2 | 411.4 | 683 | 0.45 → 0.59 | 0.25 |
| C2, E = 8 | 262.8 | 296.9 | — | 461 | 0.57 → 0.64 | 0.17 |
| C2, E = 4 | 207.7 | 208.1 | — | 230 | 0.90 → 0.90 | ≈ 0 |
| C1, E = 16 | 318.0 | 409.2 | — | 683 | 0.47 → 0.60 | 0.25 |
| **B, E = 16, YX** | 451.7 | **504.3** | — | 512 | 0.88 → **0.98** | **0.87** |
| A, E = 16 (control) | 831.7 | 832.4 | — | 922 (HBM) | 0.90 → 0.90 | — |
| C2, E = 16, NI 256 | 339.1 | 366.6 | 386.5 | 683 | 0.50 → 0.54 | 0.08 |

Where the time goes (C2, E = 16, wide network, cycles per flit-hop; endpoint idle = share of time an
HBM queue holds < 2 requests):

| | HoL | downstream FIFO full | lost matching | endpoint idle | p50 / p99 latency (ns) |
| --- | ---: | ---: | ---: | ---: | --- |
| FIFO | 0.04 | 0.56 | 0.08 | 0.44 | 1,450 / 5,826 |
| shared VOQ | 0 | 0.36 | 0.17 | 0.27 | 1,336 / 3,349 |
| large VOQ | 0 | 0.27 | 0.21 | 0.26 | 1,217 / 3,425 |

## Reading the results

**Why VOQ helps more than the direct HoL counter suggests.** The counter only sees the local case
(head blocked while a flit behind it wants a free output *this cycle*): 0.04 cycles per flit-hop. Yet
VOQ adds 31%. The larger effect is indirect: a blocked head makes its input fill, which stalls the
upstream link, which blocks the upstream router — the chains of "downstream FIFO full" shrink from
0.56 to 0.36 cycles per flit-hop. HBM endpoints are idle less (0.44 → 0.27) and the latency tail
halves (p99 5.8 → 3.3 µs).

**Why C2 still stops at 0.6 of the bound (INFERRED from the counters).** The remaining loss is mostly
"downstream FIFO full" (0.27–0.36 cycles per flit-hop). The link protocol still has one stall signal
per physical link: when one downstream queue fills, the whole link stops, also for flits that want a
free output there. That is the same blocking, moved from the router input to the link. Neither buffer
size (large VOQ), routing order nor more outstanding requests changes it. Removing it would need
per-output flow control on each link (e.g. one virtual channel per direction with its own credits) —
a much larger router change than an input VOQ.

**Why more outstanding requests hurt.** With NI 256, requesters inject more, the mesh holds more
flits, and blocking chains get longer: endpoints are idle *more* (0.47 vs 0.27) and bandwidth drops
for VOQ. The NI 64 limit was acting as useful admission control, not as the bottleneck.

**Why B recovers almost fully.** With YX routing, B's flows no longer overlap, so B is limited by a
few shared links (bound 512 GB/s). The remaining loss was HoL at the few merge points; VOQ removes it.
All-to-all traffic instead keeps every router merging many directions, so link-level blocking remains.

**C1 vs C2.** With VOQ both reach ≈ 405 GB/s although C1 opens more DRAM rows (2.25 vs 2.00 per entry):
at this level the NoC, not the DRAM, still limits; C1's row-locality penalty would show only once the
NoC is no longer the limit.

## Hypotheses from the design

| expectation | result |
| --- | --- |
| BW_FIFO < BW_VOQ ≤ bound < local | **true**: 307 < 403–410 ≤ 683 < 832 |
| single-destination tests unchanged by VOQ | **true** (rate and per-source shares) |
| h2 rises with VOQ | **true** (0.75 → 0.88 shared, 0.97 large) |
| HoL-blocked cycles collapse | **true** (0 by construction; blocking chains shorter) |
| VOQ approaches the static bound for C2 | **false** (0.59–0.60 of bound) |
| HoL penalty grows with E | **true** (0 / 13 / 31% gain) |
| B: little gain, route-limited | **false**: B gains 12% and reaches 98.5% of its bound |
| C1 with VOQ < C2 with VOQ (DRAM locality) | **not observed** (409 vs 403): the NoC still dominates |

## Correctness checks
Address audit (every flit's hops, payloads, checksums) passes in all 42 runs; per-pair FIFO order and
unchanged next hops hold by construction (and are what the audit replays); capacity limits enforced in
the model; single-destination micro-tests unchanged (rates and fairness). A sanity check: FIFO runs
with the new code reproduce Experiment 4 exactly (C2 303.4 / 310.8 GB/s).

## Next options
1. Owner-computes proxy (P6): the preferred direction for all-to-all.
2. If a router change is still wanted: an idealized per-direction link flow-control (VCs with
   credits) what-if — the next upper bound beyond input VOQ.
3. For remote-pair traffic, a practical VOQ approximation (2–4 queues per input, a separable allocator).
