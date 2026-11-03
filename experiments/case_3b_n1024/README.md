# Case 3b, N = 1024 — one 1024-entry gather split over 16 clusters (64 each)

**Question.** Same as [case_3b](../case_3b/README.md), but with 8× more work per cluster
(64 entries instead of 8). Does HW gather regain its advantage once each cluster has enough entries,
and does the split pattern start to matter?

| Setting | Value |
| --- | --- |
| Active clusters | all 16 |
| Data placement | one shared context of M entries, interleaved over 16 endpoints |
| Context length M | 1k … 32k entries (at M = 1k the 1024 entries are the whole context) |
| Gathered | the 1024-entry list of [case_2_n1024](../case_2_n1024/README.md), split as positions [64c, 64c+64) of the sorted list (contiguous chunks) |
| Variants | inlined loop (64 commands per cluster) vs HW gather (one 64-row descriptor per cluster) |
| Comparison | `compare_vs_case_2_n1024.png` |

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).

> **Status (2026-09-30): stopped by user decision** in favour of the serving experiment (`../serving/`). Not run.
