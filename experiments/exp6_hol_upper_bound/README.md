# Experiment 6 — idealized head-of-line removal (virtual output queues) and the NoC upper bound

**Question.** Balanced all-to-all sparse gather (C2, E = 16) reaches ≈ 307 GB/s although the mesh links
could carry ≈ 683 GB/s, and Experiment 5 showed the router loss is input-queued head-of-line (HoL)
blocking. If a flit waiting for a busy output could no longer block flits for free outputs, how much
of the gap would come back — without changing routing, links, HBM, DMA or injection?

## What changes (only the router input organisation)
| mode | name | what an input does |
| --- | --- | --- |
| 0 | FIFO (today) | one FIFO; the head blocks everything behind it; holds ≤ 3 flits |
| 1 | shared VOQ | one queue per next-hop output, **same total capacity** (≤ 3 flits) |
| 2 | large VOQ | one queue per output with 8 flits each (stall only when one queue overflows) |

Switch allocation for VOQ: a maximum-cardinality input/output matching per cycle (an oracle, not an
RTL proposal), with a per-output round-robin pointer for ties (verified to keep the FIFO fairness in
single-destination tests). Each (input, output) queue is FIFO and routing is unchanged, so every flow
stays in order (the address audit, which replays every flit's hops, passes in all runs). VOQ on all
three networks (req, rsp, wide), and on the wide network only (S5).

## Fixed
Experiment 3/4 traces (K_e = 1,024, exact L32 = 4, 8 KiB striping), in-order DMA, 2 × 128-row
descriptors, NI 64 outstanding bursts (plus a 256 check), FlooNoC v2 512-bit, HBM2E-3600.

## Stages and runs (42 runs, all pass the address audit)
- S0 micro-tests (GVSoC bench of Experiment 5, `../exp5_noc_micro`): controls p1/p3/p4_4/p7f_4, HoL
  cases h2/hc/hc4, FIFO vs shared vs large VOQ.
- S1 C2, E = 16, XY: FIFO / shared VOQ / large VOQ (2 trials each).
- S2 routing with shared VOQ: YX, XY-mirrored (baselines reused from Experiment 4).
- S3 C2 at E = 4 and 8: FIFO vs shared VOQ.
- S4 E = 16: B with YX, C1, A (negative control): FIFO vs shared VOQ.
- S5 VOQ on the wide network only (shared and large).
- NI check: FIFO / shared VOQ / large VOQ with NI 256 outstanding bursts.

## Metrics (`results.csv`)
Aggregate bandwidth and per-requester sum; **trace-weighted static bound** (busiest channel from the
run's actual flows and response routing, min with the HBM two-bus bound); η_static = BW / bound;
**G_HoL = (BW − BW_FIFO) / (bound − BW_FIFO)**; latency p50/p95/p99; HBM endpoint idle fraction
(DRAM queue < 2); DRAM queue depth; row opens per entry; rows in flight per requester; wide-network
blocked cycles per flit-hop (HoL, downstream FIFO full, lost arbitration) and busiest-link use.

## Plots
`headline_c2_e16.png`, `scaling_g_hol.png`, `diagnostics_c2_e16.png`, `organizations_e16.png`,
`points/<config>/<point>/router_map.png`.

## Reproduce
`bash scripts/run.sh` (driver `../common/exp6_sweep.py`; each config rebuilds the installed model and the
default model is reinstalled at the end). Model code: `pulp/chips/soft_hier_old/floonoc_v2/floonoc_router_v2.cpp`
(`router_mode`, branch `bowwang/exp4-noc`, uncommitted). Discussion: [analysis.md](analysis.md).
