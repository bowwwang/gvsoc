# Case 2 — analysis (1 cluster, context interleaved over 16 endpoints)

All 12 runs passed every check. Same 128-entry index lists as case 1; only the placement differs.

| M | Inlined loop (cycles) | HW gather (cycles) | HW speedup | HW GB/s (% of C0 port) | case 1 HW (cycles) | gain vs case 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 1766 | 767 | 2.30× | 42.7 (67%) | 747 | 0.97× |
| 2k | 1766 | 727 | 2.43× | 45.1 (70%) | 973 | 1.34× |
| 4k | 1772 | 693 | 2.56× | 47.3 (74%) | 1261 | 1.82× |
| 8k | 1768 | 701 | 2.52× | 46.7 (73%) | 1477 | 2.11× |
| 16k | 1778 | 709 | 2.51× | 46.2 (72%) | 1599 | 2.26× |
| 32k | 1764 | 705 | 2.50× | 46.5 (73%) | 1681 | 2.38× |

## What the results say

**1. Spreading the context removes the context-length effect.** HW gather now takes ~700 cycles
at every M; in case 1 it grew from 747 to 1681. The DRAM still opens just as many rows per entry
as in case 1 (2.0 → 7.5, see `results.csv`). Each endpoint now holds 1/16 of the context and
serves only ~8 of the 128 entries, so the 16 DRAMs open their rows **in parallel**. The row-open
cost is still there, but it is hidden.

**2. The new limit is the cluster's own DMA port.** All data has to enter C0 through one
512-bit port: 64 GB/s at 1 GHz. 128 entries × 256 B = 32 KiB therefore need at least 512 cycles.
HW gather takes ~700 cycles and reaches ~46 GB/s (72–74% of the port). The remaining ~190 cycles
are start-up and finish latency: the first index read, the first round trip to a far HBM
endpoint, and the last entries arriving. This estimate is inferred from the 512-cycle minimum, not
measured separately. The NoC plot (`M_32k/noc_hw_gather.png`) shows it directly: requests fan
out from C0 to all 16 endpoints, and all returned data funnels into C0 over two links
(C4→C0 and C1→C0).

**3. The inlined loop gains nothing (~1770 cycles, same as case 1).** It was never limited by
memory; it is limited by the core issuing 128 DMA commands (~14 cycles each). Better memory
placement cannot help it.

**4. As a result HW gather's advantage is large and constant: ~2.5×** at every context length,
against 2.34× → 1.06× in case 1.

**5. At M = 1k, distribution does not help (0.97×).** With a short context the single endpoint
was already fast (few row opens, 76% of its peak). Spreading the entries only adds longer NoC
paths to far endpoints. From 2k on, distribution wins, and the gain grows with M (up to 2.38×)
because case 1 gets slower while case 2 does not.

## Does it make sense?

Yes. With 16 endpoints the memory side can deliver up to 921 GB/s, far more than one cluster's
64 GB/s port, so the port must become the limit. Measured bandwidth sits just below it, and
the runtime no longer depends on M. The points vary a little (693–767 cycles). The 1k point is
the slowest even though it has the fewest row opens. I have not isolated why. It is not
endpoint imbalance: the busiest endpoint holds 14 entries at 1k and 13 at 32k. Treat ±5% as
noise from where the entries happen to fall.

## Take-aways

- **Distribution fixes the DRAM row-locality problem of case 1**, as long as one cluster cannot
  use all the endpoints' bandwidth.
- **One cluster reading a well-distributed context is DMA-port-bound (~46 GB/s here).** More
  bandwidth needs more clusters reading in parallel, which is what cases 3a–3c test.

Plots: `sweep.png`, `compare_vs_case_1.png`, `M_<k>k/indices.png` (colour = endpoint holding each
entry), `M_<k>k/noc_*.png`, `M_<k>k/hbm_nodes.png`.
