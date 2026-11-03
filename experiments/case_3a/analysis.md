# Case 3a — analysis (16 clusters, disjoint private slices, 16 endpoints)

All 12 runs passed every check. Each cluster does the case-2 job, at the same time; C0 uses
exactly case 2's index list.

| M per cluster (total) | Inlined (cycles) | HW gather (cycles) | HW speedup | HW GB/s (all clusters) | case 2 HW (cycles) | 3a vs case 2 | row opens / entry (case 2 → 3a) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k (16k) | 1851 | 1558 | 1.19× | 337 | 767 | 0.49× | 2.0 → 5.3 |
| 2k (32k) | 1850 | 1597 | 1.16× | 328 | 727 | 0.46× | 3.6 → 5.0 |
| 4k (64k) | 1848 | 1521 | 1.22× | 345 | 693 | 0.46× | 5.2 → 5.7 |
| 8k (128k) | 1887 | 1738 | 1.09× | 302 | 701 | 0.40× | 6.3 → 6.4 |
| 16k (256k) | 2052 | 1966 | 1.04× | 267 | 709 | 0.36× | 7.2 → 7.2 |
| 32k (512k) | 2098 | 2024 | 1.04× | 259 | 705 | 0.35× | 7.5 → 7.6 |

## What the results say

**1. Contention costs HW gather a factor 2–3.** Alone (case 2), a cluster finishes its 128
entries in ~700 cycles. With 15 neighbours doing the same, it needs 1520–2020 cycles. The
per-cluster work is identical, so this is purely the cost of sharing.

**2. The shared resource that runs out is the HBM endpoints, not the NoC or the DMA ports.**
- Each endpoint now serves 128 entries instead of 8, all random 256 B reads. It delivers only
  14–25 GB/s: the same "random access" rate we saw for a single endpoint in case 1 at long
  contexts. All 16 together give 260–345 GB/s, about 27–37% of their 921 GB/s peak.
- The DMA ports are only 25–34% busy, and the busiest NoC link carries ~27 GB/s of return data
  against a 64 GB/s capacity (`M_32k/noc_hw_gather.png`). Neither is the limit.

**3. Why the endpoints get slow: the clusters destroy each other's row locality.** Each
cluster's slice lives in a different region of every endpoint. When 16 clusters read at
the same time, each DRAM bank receives requests for 16 different rows and keeps switching
between them. At a short slice (1k) a lone cluster needed 2.0 row opens per entry (case 2);
under contention it needs 5.3. At long slices there was little locality to lose (7.5 → 7.6),
but the endpoints were already in their slow regime.

**4. HW gather's advantage almost disappears (1.04–1.22×).** In case 2, HW gather won 2.5×
because it could use the fast memory that one cluster sees. Here the memory is saturated for
both variants. The inlined loop is still close to its issue limit at short contexts: ~1850
cycles, near case 2's 1766. At long contexts both variants are memory-bound, so the lines
almost meet (2098 vs 2024).

**5. Longer contexts hurt more under contention.** HW gather goes from 0.49× to 0.35× of its
case-2 speed as the slice grows. Longer slices mean more row opens per entry, and with the
endpoints saturated every extra row open adds directly to the runtime.

## Does it make sense?

Yes. Total demand is 16 × 32 KiB = 512 KiB. At the random-access rate of ~20 GB/s per endpoint
(case 1), 16 endpoints need about 512 KiB / 320 GB/s ≈ 1.6 µs, matching the measured
1.5–2.0 µs. The per-cluster spread is small (e.g. 1427–1517 cycles at 4k), so no single cluster
or endpoint is an outlier. Every cluster is slowed the same way.

## Take-aways

- With all clusters reading, **DRAM row locality at the endpoints is the system bottleneck**,
  not the DMA engine or the network.
- **HW gather mainly saves issue overhead.** It pays off when the memory is not saturated
  (cases 1 at short M, 2), and helps little once 16 clusters compete for the same DRAMs.
- Ideas to test (not done): address mappings or placements that keep a 256 B entry in fewer
  banks/rows, or larger entries, to raise per-endpoint random-access bandwidth.

Plots: `sweep.png`, `compare_vs_case_2.png`, `M_<k>k/indices.png` (16 disjoint slices),
`M_<k>k/noc_*.png` (traffic of all clusters), `M_<k>k/hbm_nodes.png` (per-endpoint bandwidth).
