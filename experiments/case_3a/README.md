# Case 3a — contention (16 clusters, disjoint private slices, 16 endpoints)

**Question.** Each of the 16 clusters does exactly the case-2 job at the same time. Any
slow-down against case 2 is caused by the other clusters (contention in the NoC and HBM).

| Setting | Value |
| --- | --- |
| Active clusters | all 16, simultaneously |
| Data placement | one global context of **16·M** entries, interleaved over 16 endpoints (g mod 16); cluster c owns the slice [c·M, (c+1)·M) |
| Per-cluster context M | 1k … 32k entries → global context 16k, 32k, 64k, 128k, 256k, 512k entries (4 MiB … 128 MiB) |
| Gathered | 128 sorted entries per cluster from its own slice (2048 in total). C0 uses exactly case 2's list; clusters 1–15 draw their own lists (seed (42, c)) so they are not lock-stepped |
| Variants | inlined loop vs HW gather |
| Bounds | 16 DMA ports × 64 = 1024 GB/s; 16 HBM nodes × 57.55 = 921 GB/s |
| Comparison | `compare_vs_case_2.png` at equal per-cluster M (difference = contention only) |

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
