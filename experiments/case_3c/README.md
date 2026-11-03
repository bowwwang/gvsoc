# Case 3c — parallelising one gather, random split (16 clusters, 16 endpoints)

**Question.** Same as case 3b, but the 128 indices are dealt to the clusters at random. Does the
split pattern matter?

| Setting | Value |
| --- | --- |
| Active clusters | all 16 |
| Data placement | shared context of M entries, interleaved over 16 endpoints (identical to case 2/3b) |
| Context length M | 1k … 32k entries |
| Gathered | case 2's 128-entry list, randomly permuted (seed (42, 0x3c)) and dealt 8 per cluster; each cluster re-sorts its 8 so its index stream stays in order |
| Variants | inlined loop vs HW gather |
| Comparison | `compare_vs_case_2.png`, `compare_vs_case_3b.png` |

In 3b each cluster's 8 entries are neighbours in the context; in 3c they are spread over the
whole context, with larger gaps.

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
