# Case 1 — analysis (1 cluster, 1 HBM endpoint, context 1k–32k)

All 12 runs passed every check (bit-exact data, exact DMA/NoC/HBM addresses, HBM timing).

| M | Inlined loop (cycles) | HW gather (cycles) | HW speedup | HW GB/s (% of W0 peak) | DRAM row opens per entry |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1k | 1750 | 747 | 2.34× | 43.9 (76%) | 2.0 |
| 2k | 1772 | 973 | 1.82× | 33.7 (59%) | 3.6 |
| 4k | 1768 | 1261 | 1.40× | 26.0 (45%) | 5.2 |
| 8k | 1780 | 1477 | 1.21× | 22.2 (39%) | 6.3 |
| 16k | 1774 | 1599 | 1.11× | 20.5 (36%) | 6.9 |
| 32k | 1784 | 1681 | 1.06× | 19.5 (34%) | 7.4 |

## What the results say

**1. The inlined loop does not care about the context length.** It always needs ~1770 cycles,
about 14 cycles per entry. That is the time the core needs to issue one DMA command (three
custom instructions plus loop overhead) and for the DMA to accept it. The memory can deliver
faster than that at every M, so the loop is **limited by issuing**, not by memory. It reaches
only ~18.5 GB/s (32% of W0's peak).

**2. HW gather is limited by the memory, and the memory gets slower as the context grows.**
HW gather hands the whole list to the DMA in one descriptor, so issuing is no longer the limit
(the DMA emits a new row every 3 cycles, i.e. 128 rows in ~380 cycles). What remains is how fast W0 can deliver 128
*scattered* 256-byte entries — and that depends on the gaps between them:

- A DRAM can only read from a row that is "open". Opening a row costs time (activate, and
  closing the previous row). Reading more data from an already open row is cheap.
- In this HBM address mapping, one 256 B entry is spread over **8 banks** (32 B each), so an
  entry needs at most 8 row opens.
- With M = 1k, 128 entries out of 1024 are close together (median gap 6 entries = 1.5 KiB).
  Neighbouring entries often sit in rows that are already open: **2 row opens per entry**.
- With M = 32k the median gap is 166 entries (≈ 42 KiB; mean 256): almost every burst lands in a new
  row: **7.4 of the possible 8 row opens per entry**.

The last column tracks the runtime almost perfectly. More row opens → lower bandwidth
(43.9 → 19.5 GB/s) → HW gather slows from 747 to 1681 cycles.

**3. The speedup of HW gather shrinks with context length (2.34× → 1.06×).** At short contexts
the DRAM is fast and the issue cost of the loop dominates, so removing it pays off. At long
contexts both variants end up waiting for the same slow, row-missing DRAM, and the two lines
almost meet.

**4. This explains the "~20 GB/s per HBM node" seen in earlier runs.** An HBM2E node serving
random 256 B entries with ~8 row opens each delivers only about 19–20 GB/s (a third of its
57.5 GB/s peak). The earlier 16-cluster sparse-attention runs with a 131k-entry context were
in exactly this regime.

## Does it make sense?

Yes. The inlined loop is flat (issue-bound) and HW gather follows the DRAM row-open count
(memory-bound); both are what the model structure predicts. The absolute cycle counts are
from GVSoC with an uncalibrated SoftHier DMA model, so trust the trends and ratios more than
the exact numbers.

## Take-aways for the next cases

- For long contexts the bottleneck on a single endpoint is **DRAM row locality**, not the DMA.
- Case 2 spreads the same entries over 16 endpoints: each endpoint then sees only ~8 entries,
  and 16 DRAMs open rows in parallel. We expect HW gather to become much faster and to hit the
  next limit — the 64 GB/s DMA port of C0.

Plots: `sweep.png` (all points), `M_<k>k/indices.png` (which entries are gathered and the hop
sizes), `M_<k>k/noc_*.png` (NoC traffic: all traffic is C0 ↔ W0), `M_<k>k/hbm_nodes.png`.
