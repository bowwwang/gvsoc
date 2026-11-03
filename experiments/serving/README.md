# Serving 16 sparse attentions — one cluster per request vs all clusters per request

**Question.** We have 16 sparse-attention requests. Each gathers 512 KV entries from its own
context. What is the best way to serve them on 16 clusters, **measured by HBM bandwidth
utilization**? And why does utilization change between strategies?

## Strategies (k = requests served at a time)

| k | Clusters per request | Rounds | Entries per cluster per round | Meaning |
| ---: | ---: | ---: | ---: | --- |
| 16 | 1 | 1 | 512 | **Strategy 1**: each cluster serves one request, all 16 together |
| 8 | 2 | 2 | 256 | |
| 4 | 4 | 4 | 128 | |
| 2 | 8 | 8 | 64 | |
| 1 | 16 | 16 | 32 | **Strategy 2**: all clusters serve one request, 16 requests one after another |

In every strategy each cluster gathers 512 entries (128 KiB) in total, and the **same 8192 DRAM
addresses** are read. Only the order and grouping change. Request q in round r is served by
cluster group q mod k. Each cluster in the group takes a contiguous chunk of the request's
sorted index list. A global barrier separates rounds: the next k requests start only when
every cluster has finished the current ones.

## Settings

| Setting | Value |
| --- | --- |
| Requests | 16, each gathers N = 512 unique entries (sorted, random gaps, seed (42, request)) |
| Context per request | M ∈ {4k, 8k, 16k, 32k} entries; 16 contexts form a global context of 16·M entries |
| Placement | global context interleaved entry by entry over the 16 HBM endpoints (entry g on node g mod 16) |
| Chip | 4 × 4 clusters, 512-bit FlooNoC v2 (64 GB/s per link and per DMA port), 16 × HBM2E-3600 (57.55 GB/s each, 921 GB/s total), 1 GHz |
| Variants | inlined loop vs HW gather (≤128 rows per descriptor, wait after each) |
| Main metric | **HBM utilization** = 2 MiB read / makespan / 921 GB/s |
| Supporting metrics | in-round utilization (time inside rounds only), share of makespan inside rounds (rest = barriers), DRAM row opens per entry, makespan, request completion times (first, mean, last) |

The kernel checks the output by a checksum over all gathered bytes, outside the timed windows.
Traffic, index reads and HBM bursts are audited against the generated workload, as in the
other experiments.

## Outputs

- `results.csv`: one row per (M, k, variant).
- `utilization_vs_k.png`: the main result.
- `utilization_breakdown.png`: utilization while rounds run, time share of rounds (vs
  barriers), and DRAM row opens per entry.
- `makespan_latency.png`: total time, and when requests complete.
- `M_<m>k/k<k>/`: `hbm_timeline.png` (HBM bandwidth over time with the rounds shaded),
  `noc_*.png`, `hbm_nodes.png`.

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
