# Experiment 4 — recovering distributed sparse-gather throughput

**Question.** Remote (B) and all-to-all (C1, C2) gathers reach only 279–318 GB/s at E = 16, against
832 GB/s for local pairs (Experiment 3), with the same HBM work. Which network, routing, buffering
or requester mechanism recovers that throughput? KPI: η_recovery = bandwidth / 831.7 GB/s (local
1:1, NI 64), reported both with the aggregate (makespan) bandwidth and with the sum of each
requester's own rate.

## Fixed in every run
Experiment 3 traces (K_e = 1,024, exact L32,e = 4, 8 KiB striping, same trace per E and trial),
E = 16, HW gather, in-order DMA, NI 64 outstanding bursts, FlooNoC v2 512-bit, HBM2E-3600.
One variable per stage; all model changes are off by default.

## Stages (one folder each)

| Stage | Variable | Runs |
| --- | --- | --- |
| `p0/` | none — router instrumentation (XY): A, B, C1, C2, trial 0 | 4 |
| `p3a/` | destination concurrency D ∈ {1, 2, 4, 8, 16}: each requester works on D endpoints at a time (rotated start, interleaved in sorted order). D = 1 is C2's order, D = 16 is C1's | 10 |
| `p1/` | routing order, FlooNoC `route_algo_e`: XY, YX, XY-mirrored (requests XY, responses YX), YX-mirrored; A, B, C2 | 24 |
| `p1c/` | static deadlock-free route optimisation (analysis only, `../common/noc_route_opt.py`); route table | — |
| `p2a/` | router input FIFO depth 2/4/8/16 under XY-mirrored; A, B, C2 | 16 |
| `p4a/` | descriptors in flight × rows per descriptor at 256 rows total (2×128 baseline, 4×64, 8×32, 16×16); C1. Settings offering more than 256 rows (4×128, 8×128, 16×64) hang the iDMA model and were dropped | 8 |

## Model changes (local branch `bowwang/exp4-noc`, uncommitted)
In `pulp/chips/soft_hier_old/floonoc_v2/` (the NoC copy SoftHier actually builds):
- routing order per flit class (`route_req`/`route_rsp`; arch `noc_route_algo` integer code
  0 xy, 1 yx, 2 xy_mirrored, 3 yx_mirrored, 4 rsp_src_side [not deadlock-free, not run]);
- router statistics when `FLOONOC_STATS_DIR` is set: per 16-cycle window and port, FIFO occupancy,
  head-blocked cycles by reason, residence, flits out, output stalled by downstream. Written at exit.
Kernel/generator: `SSW_NDESC` descriptors in flight with an NDESC-slot ring, configurable batch.

## Metrics and plots
`<stage>/results.csv` (one row per run: bandwidth, η, per-requester sum, latency, DRAM queue,
row opens, wide-network link use / FIFO occupancy / residence / blocked cycles per flit-hop),
`<stage>/requesters.csv`, a stage plot (`p0_summary.png`, `p3a_destination_concurrency.png`,
`p1_routing.png`, `p2a_fifo_depth.png`, `p4a_descriptors.png`), and per point
`points/<config>/<point>/router_map.png` (blocked time and FIFO occupancy per router, link use) and
`noc_hw_gather.png`.

## Reproduce
`bash scripts/run_p0_p3a_p1.sh` then `bash scripts/run_p2a_p4a.sh` (driver `../common/exp4_sweep.py`;
each config rebuilds the installed model, the default model is reinstalled at the end).
Deadlock check: `python3 ../common/noc_cdg_check.py`. Route optimisation:
`python3 ../common/noc_route_opt.py --out p1c/route_table_a2a.txt`.
Discussion: [analysis.md](analysis.md).
