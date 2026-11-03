# Case 3c — analysis (one 128-entry gather split at random over 16 clusters)

All 12 runs passed every check. The same 128 entries as cases 2 and 3b, but dealt to the
clusters at random (8 each, re-sorted per cluster).

| M | 3b inlined | 3c inlined | 3b HW gather | 3c HW gather | 3c HW speedup | row opens / entry (3b → 3c, HW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 214 | 204 | 217 | 213 | 0.96× | 2.0 → 2.0 |
| 2k | 239 | 217 | 230 | 235 | 0.92× | 3.9 → 3.8 |
| 4k | 252 | 235 | 299 | 277 | 0.85× | 5.4 → 5.3 |
| 8k | 245 | 258 | 247 | 255 | 1.01× | 6.6 → 6.4 |
| 16k | 259 | 271 | 241 | 269 | 1.01× | 7.2 → 7.2 |
| 32k | 251 | 240 | 250 | 249 | 0.96× | 7.5 → 7.5 |

(cycles; 1 cycle = 1 ns)

## What the results say

**1. The split pattern does not matter here.** Random and contiguous splits give the same
runtime within ±10%, and the sign of the difference changes from point to point. For the
inlined loop 3c is faster at 1k, 2k, 4k and 32k but slower at 8k and 16k; for HW gather the sign
alternates. That is noise, not a trend.

**2. Why not? The DRAM sees the same thing in both cases.**
- In 3c each cluster's 8 entries are far apart. The median gap inside a cluster is 80 entries
  at 1k and ~2600 at 32k, against 5 and ~160 in 3b. So a single cluster's stream has much worse
  locality.
- But the context is interleaved entry by entry over 16 endpoints. Even in 3b, a cluster's 8
  neighbouring entries land on 5–8 different endpoints (7 on average at 1k). So a cluster's
  own locality mostly never reaches a single DRAM.
- What a DRAM sees is the set of all 128 addresses, which is identical in 3b and 3c. All 16
  clusters start within 5 ns of each other, so the requests arrive at nearly the same time in
  both cases. The row-open counts are therefore the same (last column), and so is the request
  latency (median 85–86 ns at 1k, 108 ns at 32k in both cases).

**3. Everything else from case 3b holds.** About 200–280 cycles in total, about 3× faster than one
cluster's HW gather (case 2) and ~7× faster than one cluster's inlined loop. The runtime is one
memory round trip plus fixed overhead, and HW gather gives no gain with 8 entries per cluster
(0.85–1.01×).

## Does it make sense?

Yes. With fine-grained (per-entry) interleaving over endpoints, *which* cluster asks for an
entry only changes the NoC path, and at 11–15% port load the NoC is not a bottleneck. The
split would start to matter when a cluster's entries share endpoints and DRAM rows. That
happens with coarser interleaving (e.g. blocks of consecutive entries per endpoint) or with
much more work per cluster than 8 entries.

## Take-aways (for cases 3b and 3c together)

- When a gather is split over clusters on an entry-interleaved memory, **you can assign
  indices to clusters in any convenient way**. Contiguous chunks are as good as a random deal.
- To see the split matter, a follow-up would need coarser placement or larger per-cluster
  shares (e.g. 1024 entries split 64 per cluster). This was not run.

Plots: `sweep.png`, `compare_vs_case_2.png`, `compare_vs_case_3b.png`, `M_<k>k/indices.png`
(each cluster's 8 randomly assigned entries), `M_<k>k/noc_*.png`, `M_<k>k/hbm_nodes.png`.
