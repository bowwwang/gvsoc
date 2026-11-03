# Case 3b — analysis (one 128-entry gather split contiguously over 16 clusters)

All 12 runs passed every check. The same 128 entries as case 2 are read; each cluster
reads 8 of them (a contiguous piece of the sorted list).

| M | Inlined (cycles) | HW gather (cycles) | HW speedup | case 2 HW (cycles) | 3b HW vs case 2 HW | 3b inlined vs case 2 inlined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 214 | 217 | 0.99× | 767 | 3.5× faster | 8.3× faster |
| 2k | 239 | 230 | 1.04× | 727 | 3.2× | 7.4× |
| 4k | 252 | 299 | 0.84× | 693 | 2.3× | 7.0× |
| 8k | 245 | 247 | 0.99× | 701 | 2.8× | 7.2× |
| 16k | 259 | 241 | 1.08× | 709 | 2.9× | 6.9× |
| 32k | 251 | 250 | 1.00× | 705 | 2.8× | 7.0× |

## What the results say

**1. Splitting one gather over 16 clusters makes it much faster:** ~250 cycles instead of ~700
(HW gather) or ~1770 (inlined loop) for a single cluster. The single-cluster limits of case 2
disappear:
- the 64 GB/s DMA port of one cluster: now 16 ports share the 32 KiB;
- the issue cost of the loop: each core now issues only 8 commands instead of 128.

**2. The runtime is now set by latency, not bandwidth.** Aggregate bandwidth is only 110–150 GB/s
(11–15% of the 16 ports, 12–17% of the HBM peak), so nothing is saturated. Each cluster's job is
short (160–300 cycles). The trace shows that one request needs 68–191 ns (median 86–108 ns)
just to travel to its HBM endpoint, be served by the DRAM, and have its first data sent back.
The return trip and the DMA start/finish come on top of that. In other words, **a cluster's
time is about one memory round trip plus fixed overhead**, and moving 8 × 256 B (2 KiB)
through its port takes only ~32 cycles of that.

**3. That is why HW gather no longer helps (0.84–1.08×).** HW gather removes issue work, but
with 8 entries the inlined loop issues its 8 commands in ~110 cycles, overlapping with the
first memory round trip. Both variants wait for the same slowest reply. Worse, HW gather first
has to read its index word from L1 before its first request, and keeps only one index read in
flight, which can add a few cycles. The 4k point, where HW gather is 0.84×, is an outlier:
the window is set by its slowest cluster (C12, 295 cycles). I have not traced why that
cluster was slow, and the neighbouring points show no trend.

**4. Context length hardly matters (214–259 cycles for the inlined loop).** Row opens per
entry still grow with M (2.0 → 7.5, as in case 2), but with only 8 reads per endpoint the DRAMs
are lightly loaded. A row miss costs latency on individual reads, not throughput. The small
growth from 1k to 32k (median request latency 86 → 108 ns) is consistent with that extra row-open
latency.

## Does it make sense?

Yes. With 16 DMA ports and 16 endpoints available, a 32 KiB gather is too small to fill any of
them, so what remains is the latency of one request. It also agrees with case 2, where we
estimated ~190 cycles of start-up/finish latency on top of the port-limited 512 cycles.
The absolute latency (~100 ns per request) comes from the SoftHier NoC and DRAMSys models,
which are not calibrated against RTL.

## Take-aways

- **Parallelising a gather across clusters is the most effective option at this size.** It
  beats any single-cluster HW gather by ~3× because it multiplies the DMA ports.
- Once the work per cluster is small, the HW gather's saving (issue cost) is hidden behind
  memory latency. HW gather matters when each cluster has many entries to fetch (cases 1–2),
  not when each has 8.
- The comparison with case 3c shows whether *which* 8 entries a cluster gets matters.

Plots: `sweep.png`, `compare_vs_case_2.png`, `M_<k>k/indices.png` (each cluster's 8 neighbouring
entries), `M_<k>k/noc_*.png`, `M_<k>k/hbm_nodes.png`.
