# Case 1 — context length (1 cluster, 1 HBM endpoint)

**Question.** Does a longer context make the same 128-entry gather slower when everything sits in
one memory?

| Setting | Value |
| --- | --- |
| Active clusters | C0 only (the other 15 clusters idle) |
| Data placement | private context of M entries, **contiguous in HBM endpoint W0** (neighbour of C0) |
| Context length M | 1k, 2k, 4k, 8k, 16k, 32k entries (256 KiB … 8 MiB) |
| Gathered | 128 entries, sorted, random gaps, seed 42 (same list as case 2 for each M) |
| Variants | inlined loop (128 DMA commands) vs HW gather (1 descriptor) |
| Bounds | one HBM node = 57.55 GB/s; the C0 DMA port = 64 GB/s |
| Common settings | see [../README.md](../README.md) |

The gap between gathered entries grows with M (on average M/128 entries). Larger gaps mean the
128 reads hit more different DRAM rows, so DRAM efficiency is expected to drop with M.

Reproduce: `bash scripts/run.sh`. Outputs: `results.csv`, `sweep.png`, `M_<k>k/*.png`,
discussion in [analysis.md](analysis.md).
