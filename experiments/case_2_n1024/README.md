# Case 2, N = 1024 — single-cluster reference for the larger splits

**Purpose.** Reference for [case_3b_n1024](../case_3b_n1024/README.md) and
[case_3c_n1024](../case_3c_n1024/README.md): one cluster gathers the same 1024 entries that the
16 clusters share there.

| Setting | Value |
| --- | --- |
| Active clusters | C0 only |
| Data placement | private context of M entries, interleaved over 16 endpoints (as case 2) |
| Context length M | 1k … 32k entries. **At M = 1k all 1024 entries are gathered** (a full, dense read, not a sparse gather) |
| Gathered | N = 1024 entries (256 KiB), sorted, random gaps, seed 42 |
| Variants | inlined loop (1024 commands) vs HW gather (8 descriptors of 128 rows, one wait after each) |
| Bound | C0 DMA port 64 GB/s → ≥ 4096 cycles for 256 KiB |

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).

> **Status (2026-09-30): stopped by user decision** in favour of the serving experiment (`../serving/`). Finished points (raw data in `soft_hier_sdk/implementation/build/sparse_sweep/case_2_n1024/`): M=1k inlined 14164 / HW 5842 cycles, 2k 14154 / 5820, 4k 14522 / 5840; 8k–32k not run.
