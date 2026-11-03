# Experiment 3 — requester organization, in-order vs out-of-order DMA retirement

**Question.** The HBM workload is the same in every run. Does bandwidth change when we change
only *which compute cluster requests which entries* (and so which NoC paths carry them)? If
all-to-all gathering is slow, is the cause the DMA's in-order retirement of rows?

Background: in 2C, all-to-all gathering (index-chunk) reached only 33–37% of the memory-side
bound, while the DRAM side was healthy ([../exp2c_striping/analysis.md](../exp2c_striping/analysis.md)).

## Fixed in every run

| Parameter | Value |
| --- | --- |
| HBM load | every used endpoint gets K_e = 1,024 entries, **exactly 4 entries in each of 256 touched 8 KiB regions** (L32,e = 4) |
| Placement | 8 KiB region striping over the E endpoints (the 2C winner) |
| Trace | one sorted trace of 1,024 · E entries per (E, trial); **the same trace for every organization and both rounds** |
| System | FlooNoC v2 512-bit, 16 × HBM2E-3600, HW gather, two descriptors in flight, 2-slot ring destination |
| Endpoints, compute clusters | the 2B pairs; E = 16 includes the four 3-hop pairs |

## The variable: requester organization

| Case | Who requests what | Destinations per requester |
| --- | --- | --- |
| A local 1:1 | each pair's cluster gathers all entries of its own endpoint | 1 |
| B remote 1:1 | same clusters, endpoints rotated half-way round the pair list (each cluster gathers one far endpoint) | 1 |
| C1 all-to-all, interleaved | each cluster gets 1/E of every endpoint's regions (whole regions), issued in global sorted order, so consecutive regions go to different endpoints | E |
| C2 all-to-all, grouped | same entries as C1, issued endpoint by endpoint. Cluster i starts at endpoint i and wraps round, so clusters do not all hit the same endpoint at the same time | E |
| D single requester | the centre cluster C5 gathers all 1,024 · E entries | E |

Every requester issues K_r = 1,024 entries (D: 1,024 · E). Runs: A, B, C1, C2 at E ∈ {4, 8, 16}
× 2 trials; D at E ∈ {4, 16} × 1 trial → 26 runs per round.

## Two rounds

1. **In-order (baseline)** — the SoftHier DMA as is. The AXI read backend has 256 burst slots.
   Its reorder buffer gives responses to the destination in issue order, so a slow row blocks
   every faster row behind it (head-of-line blocking). Arch: `sparse_sweep_hbm16_noc512.py`.
2. **Out-of-order** — new model knob `idma_ooo_retire` (arch: `sparse_sweep_hbm16_noc512_ooo.py`).
   Each burst carries its L1 destination and parent row. A response is written to L1 when it
   arrives, its slot is freed at once, and rows are counted complete per descriptor. The knob is
   off by default, so earlier experiments do not change (checked: 2A L4_C1 = 5,034 ns before and after).

## Metrics

- `results.csv` (one row per round × run): aggregate bandwidth; η_org = bandwidth / bandwidth of
  A in-order (same E, trial); E × 52.1 GB/s reference (2B isolated pair at L32 = 4); per-endpoint
  bandwidth, L32,e, row opens per entry, data-bus use; mean DRAM controller queue depth
  (DRAMSys `BufferDepth`, summed over the 64 bank buffers); rows in flight (Little's law from the
  slot trace); mean / p95 row latency (issue → arrival); mean reorder-buffer hold (arrival → release);
  peak slots used and time with all 256 slots busy; hottest return link; mesh hops per byte.
- `endpoints.csv`: per endpoint. `requesters.csv`: per requester.
- `latency_split.csv` (trial 0 runs, `../common/exp3_latency_split.py`): each row's latency split into
  *wait* (DMA → NoC NI accepts), *req+HBM* (request transit + DRAM), *return* (response transit), and
  rows inside the NoC per requester.

## Follow-up check (added after the two rounds)

`round = ni256`: out-of-order DMA **and** NoC NI outstanding bursts 64 → 256
(arch `sparse_sweep_hbm16_noc512_ooo_ni256.py`), for A, B, C1, C2 at E = 16, trial 0. It tests
whether the NI's per-requester limit is what caps the remote and all-to-all cases.

## Plots

- `bw_by_org.png`: bandwidth per organization and E, both rounds.
- `diagnostics_E{4,8,16}.png`: bandwidth, rows in flight, latency, reorder hold, queue depth and
  hottest link per organization, in-order (solid) vs out-of-order (hatched).
- `latency_cdf_E16.png`: row latency distribution per organization at E = 16.
- `points/<round>/<org>_E<e>/t<t>/`: `noc_hw_gather.png` (NoC traffic), `hbm_nodes.png`.

Reproduce: `bash scripts/run.sh` (both rounds, the follow-up check, the latency split, then it
reinstalls the default model; driver: `../common/exp3_sweep.py`; trace builder:
`soft_hier_sdk/implementation/scripts/sparse_sweep/exp2.py`, case `exp == '3'`).
Discussion: [analysis.md](analysis.md).
