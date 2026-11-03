# Experiment 2C — endpoint striping granularity

**Question.** At what granularity should KV data be spread over HBM endpoints, so that work is
balanced across endpoints *and* each endpoint keeps the locality (L32) it needs?

## Placement as one address function

Entry g of the context goes to endpoint (g div G) mod E, at local slot
(g div (G·E))·G + g mod G. Three granularities:

| Placement | G | What it does |
| --- | --- | --- |
| 256 B entry striping | 1 entry | neighbouring entries go to different endpoints |
| 8 KiB region striping | 32 entries | each 8 KiB DRAM locality region stays whole on one endpoint |
| chunk (whole cluster) | N / E entries | the context is cut into E contiguous chunks; a spatial cluster stays on one endpoint unless it crosses a chunk boundary |

Load imbalance comes out of the address map: nothing is mapped by hand.

## Settings

| Parameter | Value |
| --- | --- |
| Gather | one gather of K_total = 1,024 · E sorted entries, global L32 = 4 (built exactly, as in 2A) |
| Fragmentation | C ∈ {1, 32} spatial clusters |
| Endpoints | E ∈ {4, 16}, with the 2B compute-cluster pairs (E = 16 includes the four 3-hop pairs) |
| Who gathers what (primary) | **owner-computes**: each entry is gathered by the compute cluster paired with its endpoint. Traffic stays on the pair's link, so only placement is measured |
| Check | **index-chunk**: each requester takes a contiguous 1/E slice of the sorted index list, wherever the entries live (all-to-all traffic); run for 8 KiB striping only, 1 trial |
| Context | 262,144 entries |
| Trials | 2 (owner-computes) |
| Everything else | as 2A/2B (HW gather, two descriptors in flight, ring destination, FlooNoC v2 512-bit, HBM2E-3600) |

## Metrics

Aggregate useful bandwidth; **η_load** = (K_total / E) / max K_e; **L32,eff** and per-endpoint
**L32,e** (from the endpoint-local addresses); per-endpoint bandwidth and entry counts
(`endpoints.csv`); endpoints actually used; requesters' finish spread.

## Plots

- `placement_summary.png`: aggregate bandwidth, η_load and L32,eff per placement (dotted: E × 52.1 GB/s, 2B isolated pair at L32 = 4).
- `per_endpoint_load.png`: entries per endpoint for each placement.
- `points/<config>/t<t>/`: `indices.png` (entries coloured by endpoint), `noc_hw_gather.png`
  (traffic; index-chunk runs show the all-to-all pattern), `hbm_nodes.png`.
- `system_bound_check.csv`: measured vs system two-bus bound (slowest endpoint) per run (`../common/system_bound.py`).

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
