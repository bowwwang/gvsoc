# Experiment 3 — analysis

52 runs (26 in-order, 26 out-of-order) plus 4 follow-up runs, all passing the full address audit.
Settings: [README.md](README.md). Numbers: `results.csv`, `endpoints.csv`, `requesters.csv`,
`latency_split.csv`.

## Short answer

1. **Requester organization matters a lot.** With the same HBM work on every endpoint, bandwidth at
   E = 16 is 832 GB/s with local pairs (A) and only 279–325 GB/s with remote pairs (B) or all-to-all
   (C1, C2). The DRAM side is not the limit in B, C1 or C2 at E ≥ 8.
2. **Out-of-order DMA retirement does not fix it.** Bandwidth changes by at most ±2% in every case
   (table below). This is true even for C1 at E = 16, where the reorder buffer held each row for
   1.3 µs. **Hypothesis "row-level head-of-line blocking in the DMA causes the all-to-all loss" is
   rejected.**
3. **The loss is in the NoC.** Responses take hundreds of ns, at the tail over 2 µs, to come back
   (local pairs: 8 ns), and the endpoints sit idle for 20–60% of the time.
4. **Raising the NoC network interface (NI) limit from 64 to 256 outstanding bursts does not fix it
   either** (−7% to +5%). It does lift local pairs by 7.5% (follow-up check below).

## Bandwidth (GB/s, mean of 2 trials; D: 1 trial)

| Org | E | In-order | Out-of-order | Change | η_org (in-order) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A local 1:1 | 4 / 8 / 16 | 208.3 / 416.3 / 831.7 | 208.3 / 416.3 / 831.7 | 0 | 1 |
| B remote 1:1 | 4 / 8 / 16 | 207.8 / 239.4 / 278.8 | same | 0 | 1.00 / 0.57 / 0.34 |
| C1 all-to-all, interleaved | 4 / 8 / 16 | 143.4 / 245.3 / 318.0 | 144.2 / 241.6 / 324.8 | +0.5 / −1.5 / +2.1% | 0.69 / 0.59 / 0.38 |
| C2 all-to-all, grouped | 4 / 8 / 16 | 207.7 / 262.8 / 307.1 | 207.7 / 265.4 / 307.4 | 0 / +1.0 / +0.1% | 1.00 / 0.63 / 0.37 |
| D single requester (C5) | 4 / 16 | 63.4 / 60.2 | 63.5 / 60.3 | 0 | 0.30 / 0.07 |

![bandwidth](bw_by_org.png)

Every endpoint had L32,e = 4.00 and K_e = 1,024 in every run, so the HBM work was the same.

## What limits each case (in-order round, trial 0)

Row latency is split into three parts from the trace (`../common/exp3_latency_split.py`):
**wait** = DMA sends the burst → the NoC NI accepts it; **req+HBM** = request transit + DRAM queue
+ DRAM service; **return** = response transit back to the DMA. "Idle" = share of 167 ns windows in
which an endpoint's DRAM queue held fewer than 2 requests.

| Run | BW | wait | req+HBM | return (p95) | rows in NoC per requester | endpoint idle | row opens / entry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A E16 | 832 | 327 | 286 | 8 (12) | 59.7 | 3% | 2.00 |
| B E16 | 279 | 670 | 222 | 235 (1,159) | 61.2 | 60% | 2.00 |
| C1 E4 | 143 | 427 | 355 | 47 (184) | 60.5 | 2% | 2.34 |
| C1 E16 | 314 | 268 | 142 | 456 (1,661) | 46.5 | 20% | 2.18 |
| C2 E16 | 303 | 1,118 | 130 | 593 (2,369) | 60.9 | 46% | 2.00 |

![diagnostics](diagnostics_E16.png)

**A — local pairs: limited by the DRAM (and slightly by the NI).** Responses return in 8 ns. Rows
wait ~330 ns before entering the NoC because each requester's NI holds at most 64 bursts and those
are all at the busy endpoint. The DRAM queue is never empty.

**B — remote pairs: limited by shared NoC links.** At E = 4 the rotated pairs use 4 hops and still
match A, so **distance alone costs nothing**. At E = 8 and 16 some XY paths overlap: at E = 16 one
return link carries three pairs' data (768 KiB). Ten of the 16 pairs finish in ~5.0 µs as in A; the
six pairs on shared links take 9.6–15 µs. Aggregate bandwidth counts the last finisher, so it falls to
279 GB/s; the sum of each requester's own rate is 651 GB/s. The reorder buffer never holds anything
(each requester talks to one endpoint), so out-of-order retirement gives exactly the same result.

**C1 at E = 4 — limited inside the DRAM.** Endpoints are never idle (queue often > 40), yet each
delivers only 36 GB/s instead of 52. Four requesters' sorted streams arrive interleaved at each
endpoint, so rows are closed and reopened: 2.34 row opens per entry instead of 2.00 (3.55 reads per
open instead of 4.00) and fewer banks busy at once (19.6 vs 22.4 per 100 ns). INFERRED: the extra
row conflicts, not the row-command bus, cost the bandwidth (2.34 opens per entry still keeps the
two-bus bound at 57 GB/s). Out-of-order retirement removes the 150 ns reorder hold but gains 0.5%.

**C1 at E = 16 — limited by NoC latency and the descriptor window.** The NoC return time is long
(p95 1.7 µs). The reorder buffer held each row 1.3 µs on average (longer than the trip), yet
removing that hold (round 2) gained only 2%. Rows in the NoC per requester stay at ~45 in both
rounds, below the NI's 64. INFERRED cause: the kernel keeps two 128-row descriptors in flight and
issues descriptor b+1 only when b−1 has completed. In C1 a 128-row descriptor touches all 16
endpoints, so it completes only when its slowest path delivers. The software window then drains.
This is head-of-line blocking at **descriptor** level, which per-row out-of-order retirement cannot
remove. In C2 a descriptor covers only 1–2 endpoints, and C2 keeps ~61 rows in the NoC.

**C2 at E ≥ 8 — limited by NoC congestion.** C2 matches A at E = 4: with the staggered start each
requester works on a different endpoint at any time, like a rotating 1:1 pairing. At E = 8 and 16,
responses take 593 ns on average and up to 2.4 µs at p95. Requesters fill all 256 DMA slots, and
requests wait 1.1 µs for the NI. Endpoints are idle 46% of the time. The busiest return link is
busy only 44% on average, so the congestion is bursty or inside routers, not a single saturated link
(NOT YET ISOLATED). A likely place: the router model's input queues hold only 2 entries
(`router_input_queue_size` default) and an output stays owned until a packet's tail flit has passed
(wormhole), so one blocked response can stall others behind it inside a router.

**D — one requester: limited by its own 64 GB/s DMA port** (63.4 GB/s at E = 4, 60.2 at E = 16),
as expected (H3-4).

## Follow-up check: NI outstanding 64 → 256 (out-of-order DMA, E = 16, trial 0)

One knob only (`noc_outstanding`, arch `sparse_sweep_hbm16_noc512_ooo_ni256.py`), 4 runs:

| Org | NI 64 | NI 256 | Change | rows in NoC per requester (256) | return p95 (ns) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 831.7 | **894.1** | +7.5% | 121 | 11 |
| B | 279.0 | 272.9 | −2.2% | 155 | 4,438 |
| C1 | 320.5 | 297.8 | −7.1% | 69 | 2,699 |
| C2 | 304.8 | 318.9 | +4.6% | 115 | 4,607 |

- For B, C1 and C2, more outstanding requests only make NoC queues longer (return p95 grows to
  2.7–4.6 µs). The NI cap is not what limits them; NoC congestion is.
- For A, the extra requests reach the DRAM queue (now 32.6 deep instead of 27.8), and each endpoint
  gives 55.9 GB/s = **97% of the two-bus bound (57.5 GB/s)**. So the ~52 GB/s per pair in
  Experiments 1 and 2 at L32 ≥ 3 was partly the NI's 64-burst cap, not only the DRAM. (64 bursts ×
  256 B / ~294 ns in the NoC ≈ 56 GB/s per requester.)
- C1 keeps only 69 rows in the NoC even with 256 allowed, which supports the descriptor-window
  explanation above.

## Hypotheses

| | Result |
| --- | --- |
| H3-1 remote 1:1 ≈ local 1:1 | **True at E = 4** (distance is free); false at E ≥ 8 because remote XY paths overlap |
| H3-2 balanced all-to-all much slower | **True** (η = 0.37–0.38 at E = 16), except C2 at E = 4 |
| H3-3 loss with few rows in flight, shallow queues, idle links | **Partly.** Shallow/idle endpoints: yes. Few rows in flight: only C1; B and C2 have *more* rows in flight than A, stuck in the NoC |
| H3-4 one requester capped by its 64 GB/s port | **True** |
| Round 2: out-of-order retirement recovers C1 | **False** (≤ 2.1%). Row-level head-of-line blocking is not the cause |

## Conclusions (plain words)

1. Keep each gather near its data, and keep each endpoint's traffic on its own NoC path. This is
   the only organization that reaches the HBM bound.
2. Distance itself is cheap; *shared paths* are expensive. Remote pairs are fine until their XY
   routes overlap.
3. Retiring rows out of order in the DMA does not help on this system. Do not spend RTL effort on
   that for the all-to-all case.
4. If several requesters must read one endpoint, give each a different endpoint at a time (C2
   order). That works at E = 4. At larger E the NoC still congests.
5. Model note: with 64 outstanding NI bursts, a single local pair is slightly NI-bound at L32 = 4.

## Open points (not run)

- Where exactly C2/B responses wait in the NoC (per-router queue occupancy; router input queue
  depth 2 → deeper).
- Descriptor window for C1: more descriptors in flight or smaller per-endpoint descriptors.
- C1 at E = 4: confirm the bank-conflict explanation with the per-bank ACT/PRE timeline.
- Whether real FlooNoC RTL has the same NI limit and router buffer depths as this model.
