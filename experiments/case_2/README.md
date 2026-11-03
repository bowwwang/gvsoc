# Case 2 — context distribution (1 cluster, 16 HBM endpoints)

**Question.** Same gather as case 1, but the context is spread over all 16 endpoints. How much
does distribution help, and what becomes the limit?

| Setting | Value |
| --- | --- |
| Active clusters | C0 only |
| Data placement | private context of M entries, **interleaved**: entry g on endpoint g mod 16 (slot g div 16) |
| Context length M | 1k … 32k entries |
| Gathered | 128 entries — **the same index list as case 1** for each M |
| Variants | inlined loop vs HW gather |
| Bounds | 16 × 57.55 = 921 GB/s of HBM, but the C0 DMA port is **64 GB/s** — the expected ceiling |
| Comparison | `compare_vs_case_1.png` (same indices, different placement) |

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
