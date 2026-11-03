# Experiment 5 — RTL validation of the NoC "half-rate jam": analysis

Settings and how to rerun: [README.md](README.md). All numbers are flits/cycle on a 1-flit/cycle
link; "h" cases report the rate into each sink.

## Answer

**The loss is real FlooNoC behaviour, not a GVSoC artifact.** It is input-queued **head-of-line
(HoL) blocking**: each router input is one FIFO; when the head flit waits for an output that is busy,
flits behind it that want a free output wait too. It compounds over hops. The GVSoC SoftHier router
model reproduces FlooNoC RTL within ~1% in every test, including the HoL cases, in both RTL
configurations. Plain merging, parking-lot traffic and recovery after stalls never lose throughput.

Root-cause classification (design §28): **RTL arbitration/queueing behaviour (input-queued HoL)**,
multi-router compounding — not a handshake/FIFO bug, not a model artifact.

## Equivalence table (GVSoC queue 2; RTL FlooNoC c48b645, `floo_router`, XYRouting, XYRouteOpt = 0)

| Test | GVSoC | RTL In2/Out2 (FlooGen default) | RTL In3/Out0 (model-matched) | Pattern |
| --- | ---: | ---: | ---: | --- |
| P1 single stream | 1.000 | 1.000 | 1.000 | `1111…` |
| P2a short stall, recovery | 1.000 | 1.000 | 1.000 | full rate after release |
| P2b sink 4-on/4-off | 0.500 | 0.500 | 0.500 | follows the sink (`11110000`) |
| P2c long stall, recovery | 1.000 | 1.000 | 1.000 | full rate after release |
| P3 2→1 | 1.000 (0.5/0.5) | 1.000 (0.5/0.5) | 1.000 | |
| P4 3→1, 4→1 | 1.000 (⅓ each, ¼ each) | 1.000 | 1.000 | |
| P5 merge + backpressure | 1.000 | 1.000 | 1.000 | |
| P6 two-router chain, + merge at R1 | 1.000, 1.000 | 1.000, 1.000 | 1.000 | |
| P7 parking lot N = 2/3/4 | 1.000 | 1.000 | 1.000 | shares ½, ¼, ⅛, … |
| P7f parking lot, injection at every router (N = 4) | 1.000; .062/.063/.125/.25/.5 | 1.000; .063/.062/.125/.25/.5 | 1.000 | |
| h1 one input → 2 outputs (control) | 1.000 | 1.000 | 1.000 | |
| **h2 2×2, random destinations** | **0.746 / 0.758** | **0.742 / 0.755** | **0.742 / 0.755** | |
| h2d 2×2, alternating destinations | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | |
| **hc 2-router chain (E / N0 / N1)** | 0.728 / 0.372 / 0.747 | 0.736 / 0.374 / 0.755 | 0.737 / 0.376 / 0.757 | |
| **hc4 edge-row bridge (E / N0…N3)** | 0.737 / .088 / .181 / .366 / .752 | 0.733 / .086 / .178 / .363 / .747 | 0.733 / .088 / .179 / .366 / .749 | |

**First test below 0.9: h2** (the smallest mixed-destination test), in both GVSoC and RTL.
Every single-destination test (P1–P7) stays at 1.0.

## Why every missing transfer is missing (RTL, h2, cycles 1000–1199)

`scripts/classify_rtl_trace.py` on the per-cycle trace of router 0 (`+TRACE=1`: input-FIFO head valid,
wanted output, moved; output valid/ready):

| output | transfers | HoL: every valid head wants the other output | no valid head | ready low | other |
| --- | ---: | ---: | ---: | ---: | ---: |
| E | 139 | 61 | 0 | 0 | 0 |
| N | 161 | 39 | 0 | 0 | 0 |

Identical in both RTL configurations (at the crossbar; with OutFifo 2 the port view lags one cycle).
Excerpt (model-matched):

```
cycle | W head: valid want moved | S head: valid want moved | E valid ready | N valid ready
1005  | W 1 N 1 | S 1 E 1 | E 1 1 | N 1 1     both outputs used
1006  | W 1 N 1 | S 1 N 0 | E 0 1 | N 1 1     both heads want N: S waits, E idle (HoL)
1007  | W 1 E 1 | S 1 N 1 | E 1 1 | N 1 1
1009  | W 1 N 0 | S 1 N 1 | E 0 1 | N 1 1     both want N again: E idle
```

Statement in the form asked for by the design: *The throughput loss first appears in the 2-input,
2-output (h2) topology with random destinations. During every missing cycle on output E, both input
FIFOs hold a valid head, but both heads want output N; one moves, the other blocks the flits behind
it. RTL and GVSoC agree (0.742 vs 0.746 per output).*

The model's 2×2 rate matches the textbook input-queued value (0.75). It falls further with fan-in
and hops: in hc4 (4 routers, an HBM-like source at every router) the first router's north exit is
busy only 9% (91% HoL), and the trunk R0→R1 is busy 37% / stalled 63% — the same signature as the
Experiment 4 edge rows (≈ 0.44 flit/cycle busy, ≈ 50% stalled).

## Secondary experiments
- **FIFO depth** (§23): GVSoC queue 2/4/8, RTL In2/3/4/5/8/9: h2 unchanged (0.742–0.758), hc/hc4
  within 2%. The loss is independent of buffer capacity, in RTL as in the model (and in Experiment 4).
- **Injection rate** (§25, h2): offered 0.25 / 0.5 / 0.75 / 1.0 per source → delivered per output
  GVSoC 0.25 / 0.50 / 0.70 / 0.75, RTL 0.25 / 0.50 / 0.685 / 0.75. Throughput saturates at the HoL
  limit; no collapse beyond it.
- **Source count** (§24): the parking lot keeps the trunk at 1.0 for 2–5 sources; only the shares halve.

## System-level implication
- The ≈ 320 GB/s balanced all-to-all point (Experiment 4) is a **credible hardware performance point**
  for this FlooNoC configuration (single FIFO per input, no destination separation, 4 × 4 mesh with
  HBM on all edges), not a pessimistic simulator result. The 320/683 ratio is consistent with HoL
  compounding; it is not a fixed "half rate".
- Remedies must remove HoL, not add buffering: virtual channels / virtual output queues that separate
  destinations (FlooNoC's `floo_vc_router` exists only under `hw/deprecated/` → a what-if), fewer
  conflicting destinations per input (traffic shaping), or **owner-computes** (no large remote
  responses at all). Deeper FIFOs, more outstanding requests and routing order were already shown
  not to help (Experiment 4).

## Model vs RTL notes recorded on the way
- FlooGen routers use OutFifoDepth 2; the model has none. It does not change any rate here.
- RTL `XYRouteOpt = 1` (default) removes Y→X turns, so a flit entering a router from South/North
  cannot leave East/West. The GVSoC model allows those turns (edge-HBM responses travel along the
  edge row). The testbench sets `XYRouteOpt = 0` to mirror the model. A FlooGen mesh would attach edge
  endpoints differently; worth checking before an RTL replay of the full mesh.
