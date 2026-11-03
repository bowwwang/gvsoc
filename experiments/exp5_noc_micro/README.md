# Experiment 5 — RTL validation of the NoC "half-rate jam" (micro-benchmarks)

**Question.** When a FlooNoC output is congested, can it still deliver one flit per cycle? Is the
throughput loss seen in Experiment 4 a GVSoC model artifact or real FlooNoC behaviour? The same
deterministic micro-benchmarks run in the GVSoC SoftHier router model and in FlooNoC RTL.

## Versions and configuration (P0)

| Item | Value |
| --- | --- |
| FlooNoC RTL | github pulp-platform/FlooNoC **c48b645** (2026-10-01), clone `sparse-dma/FlooNoC`, local branch `bowwang/exp5-micro` (uncommitted TB `hw/tb/tb_exp5.sv`) |
| RTL DUT | `floo_router`, 5 ports, 1 VC, `XYRouting`, `XYRouteOpt = 0`, single-flit packets |
| RTL configs | FlooGen default **In2/Out2**; **model-matched In3/Out0**; depth sweep In4/5/8/9 |
| Simulator | Questa 2023.4 (`questa-2023.4 vsim`), Bender 0.32.1 |
| GVSoC model | `pulp/chips/soft_hier_old/floonoc_v2/floonoc_router_v2.cpp` (SoftHier copy) on branch `bowwang/exp4-noc` (uncommitted), router input queue 2 (holds up to 3 flits) |
| Clock | 1 GHz in both (rates are per cycle) |
| Traffic | single-flit wide read-response flits, offered 1 flit/cycle per source unless swept |

## Tests
P1 single stream · P2a/b/c sink ready patterns (short stall / periodic 4-on-4-off / 200-cycle stall)
· P3 2→1 · P4 3→1, 4→1 · P5 2→1 + 200-cycle stall · P6a two-router chain, P6b + merge at R1 · P7_N
parking lot (west source at R0, south source at R1..R(N-1)), P7f_N with a south source at every
router · **h1/h2/h2d/hc/hc4 mixed destinations** (flits choose among an east sink and north sinks;
random with the same LCG and seeds in both simulators, or alternating). hc4 is the edge-row bridge
(4 routers, west source plus an HBM-like south source at every router). Routers sit on row y = 1;
the east sink is at (N+1, 1), north sinks at (x, 2).

## Files
- `gvsoc_tb/` GVSoC bench: `test.py` (cases), `micro_source.cpp`, `micro_sink.cpp`, `Makefile`
  (separate build/install tree `gvsoc/build_exp5`, `gvsoc/install_exp5`).
- `scripts/run_gvsoc.sh QUEUE RATE [cases]` (needs `make build` per case; done by the script),
  `scripts/analyze_gvsoc.py` → `results_gvsoc.csv`.
- `scripts/run_rtl.sh IN OUT [cases]` (env `RATE=<percent>`), `scripts/analyze_rtl.py` →
  `results_rtl.csv`; raw logs in `rtl_runs/in<I>_out<O>[_r<R>]/`.
- `scripts/classify_rtl_trace.py [--crossbar] <trace>`: per-cycle classification (`rtl_runs/trace/`).
- RTL compile (once): in `sparse-dma/FlooNoC/exp5/`, `compile.tcl` = `bender script vsim -t rtl -t test
  -t floo_test -t snitch_cluster -t idma_test -t cc_no_deprecated` + `vlog tb_exp5.sv`;
  `questa-2023.4 vlib work; questa-2023.4 vsim -64 -c -do "source compile.tcl; quit -code 0"`.

Discussion: [analysis.md](analysis.md).
