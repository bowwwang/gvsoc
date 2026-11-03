# Case 3b — parallelising one gather, contiguous split (16 clusters, 16 endpoints)

**Question.** Case 2's 128-entry gather is shared by all 16 clusters (8 entries each). How much
faster is it than one cluster doing all 128?

| Setting | Value |
| --- | --- |
| Active clusters | all 16 |
| Data placement | one shared context of M entries, interleaved over 16 endpoints (identical to case 2) |
| Context length M | 1k … 32k entries |
| Gathered | case 2's sorted 128-entry list; cluster c takes positions **[8c, 8c+8)** (a contiguous chunk, so each cluster works in a narrow address range) |
| Variants | inlined loop (8 commands per cluster) vs HW gather (one 8-row descriptor per cluster) |
| Comparison | `compare_vs_case_2.png` (same 128 reads, 1 vs 16 clusters) |

With only 8 entries per cluster, fixed costs (setup, the first index read, completion wait) are
a large part of each cluster's time. Runtime is measured from the first cluster's start to the
last cluster's finish.

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
