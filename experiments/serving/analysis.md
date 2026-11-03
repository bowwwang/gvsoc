# Serving 16 sparse attentions — analysis

All 20 points × 2 variants passed every audit (bit-exact data, exact DMA/NoC/HBM traffic, index
reads, HBM timing). Each point reads the same 8192 entries (2 MiB); only the serving order
changes.

## HBM bandwidth utilization (HW gather; inlined loop in brackets)

| k (clusters per request) | M = 4k | M = 8k | M = 16k | M = 32k |
| --- | ---: | ---: | ---: | ---: |
| 16 (1) | **37.6%** (31.3) | 37.1% (30.6) | 35.4% (29.7) | **35.0%** (29.7) |
| 8 (2) | 36.8% (30.8) | **37.6%** (30.7) | **36.1%** (30.2) | 32.5% (29.1) |
| 4 (4) | 35.9% (29.9) | 35.6% (30.2) | 34.2% (30.3) | 30.9% (29.6) |
| 2 (8) | 31.2% (26.8) | 31.4% (27.1) | 29.2% (26.8) | 28.1% (26.4) |
| 1 (16) | 25.1% (21.8) | 24.6% (21.7) | 23.5% (21.8) | 22.5% (21.3) |

Request completion time for HW gather, in µs since start (first / mean / last):

| k | M = 4k | M = 32k |
| --- | --- | --- |
| 16 | 5.75 / 5.94 / 6.05 | 5.41 / 6.11 / 6.50 |
| 8 | 2.95 / 4.57 / 6.19 | 3.24 / 5.05 / 7.02 |
| 4 | 1.53 / **3.95** / 6.34 | 1.56 / **4.49** / 7.36 |
| 2 | 0.82 / 4.09 / 7.29 | 0.85 / 4.49 / 8.09 |
| 1 | **0.52** / 4.82 / 9.09 | **0.52** / 5.36 / 10.10 |

(All numbers in `results.csv`; the other contexts are in between.)

## Answer: which serving strategy?

- **For the highest HBM utilization, serve one request per cluster (k = 16), or k = 8.** It reaches
  35–38%. Serving one request at a time on all clusters (k = 1) drops to 22–25%, i.e. it needs
  **1.5× more time** for the same 16 requests.
- **If request latency matters too, k = 4 is the best compromise.** It has the lowest *mean*
  completion time at 4k–16k and ties k = 2 at 32k (3.9–4.5 µs). At short contexts it gives up only
  1–2 utilization points against k = 16; at 32k it gives up 4 points.
- **k = 1 only makes sense when the *first* request must be fast** (0.5 µs instead of 5.4–5.8 µs).
  Everything else gets worse.
- HW gather beats the inlined loop everywhere, by 1.2× at best (short contexts, k ≥ 4) and by
  only 1.05× at long contexts with small per-cluster work.

## Why does the bandwidth change? Three reasons, from the HBM timelines

The plots `M_<m>k/k<k>/hbm_timeline.png` show HBM bandwidth over time. The pattern is the same in
all of them: the bandwidth comes in **bursts** that reach 500–650 GB/s (55–70% of the 921 GB/s
peak), separated by near-empty gaps. The average utilization is set mostly by how many gaps there
are and how long they last.

**1. Every wait-for-completion empties the pipeline (the main effect).** A cluster waits for all
its data in two places: after each 128-row batch (a limit of the SoftHier DMA model's queues,
kept the same in all runs) and at each round barrier. After a wait, the pipeline is empty. The
next requests need ~100 ns to reach the HBM, and the last data of the previous batch drains
slowly (see 3). Counting the waits per cluster explains the curve:

| k | 16 | 8 | 4 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| entries per cluster per round | 512 | 256 | 128 | 64 | 32 |
| waits per cluster (batches × rounds) | 4 × 1 | 2 × 2 | 1 × 4 | 1 × 8 | 1 × 16 |
| total waits | 4 | 4 | 4 | 8 | 16 |

k = 16, 8 and 4 have the same number of waits and nearly the same utilization at M = 4k–16k.
Utilization then drops at k = 2 and k = 1, where the waits double and quadruple. Each extra wait
costs ~250–300 ns (M = 4k: 9089 − 6050 ns over 12 extra waits).

**2. Barriers themselves are cheap, but they wait for the slowest cluster.** The barrier gap
itself is only ~45 ns, and the rounds cover 92–100% of the makespan
(`utilization_breakdown.png`, middle). The cost is that each round ends when its *slowest*
cluster is done. With k = 16, a fast cluster just finishes early. With k < 16, every round pays
the tail. The tail grows with the context length: cluster completion times spread over 0.3 µs at
M = 4k but 1.1 µs at 32k, because long contexts cause more DRAM row misses and a longer latency
tail. That is why, at M = 32k, k = 8 and k = 4 fall below k = 16 even with the same number of
waits (35.0 → 32.5 → 30.9%).

**3. Inside a burst, two limits cap the bandwidth at ~55–70%.**
- *DRAM row misses*: 4.4–6.6 row opens per 256 B entry (of at most 8), more for longer
  contexts. This is why utilization falls slowly with M at every k.
- *NoC return network*: in the busiest links (the horizontal links of the top and bottom cluster
  rows, where data from the edge HBM nodes enters the mesh), the traffic reaches ~55 GB/s of the
  64 GB/s link capacity during bursts (measured at M = 4k, k = 16). Data queues there after
  leaving the DRAM, so each burst ends with a slow drain. That drain is the tail each wait pays in
  point 1.

The DRAM row-open count hardly depends on k (right panel of `utilization_breakdown.png`): all
strategies read the same addresses, so the order of serving does not change DRAM locality much.

## Does it make sense?

Yes. The trend follows the count of synchronisation points, and the remaining differences follow
the latency tail, which grows with context length. Both are visible directly in the timelines.
The absolute utilization (≤38%) reflects this model: random 256 B entries on HBM2E with this
address map, 512-bit links, and the SoftHier DMA model's 128-row batch limit. It is not an RTL
number, but the mechanisms are general.

## What would raise utilization (not tested)

1. **Remove waits.** Issue the next batch/request before the previous one completes: overlap
   rounds, double-buffer, or raise the 128-row batch limit if the DMA queues allow it. Our analysis
   predicts k = 16 would gain the most, since it would have almost no pipeline drains.
2. **Do not align clusters.** Replace the global barrier between rounds with per-group progress,
   so a group starts its next request when it is done. This removes the slowest-cluster tail.
3. **Relieve the edge return links** (wider return links, more injection points, or placing
   requests so return traffic spreads over both mesh dimensions).
4. **Fewer row opens per entry** (address mapping that keeps a 256 B entry in fewer banks, or
   larger entries).

Plots: `utilization_vs_k.png`, `utilization_breakdown.png`, `makespan_latency.png`;
per point `M_<m>k/k<k>/{hbm_timeline,noc_inlined_loop,noc_hw_gather,hbm_nodes}.png`.
