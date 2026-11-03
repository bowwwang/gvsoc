# Experiment 2B — analysis

All 39 runs passed every check.

**Answer: endpoints scale linearly.** When each endpoint has its own requester, aggregate
bandwidth is E times the single-pair bandwidth, with scaling efficiency η_E ≥ 0.997 at every
point. That includes the 16-endpoint full-system point, which reaches **840 GB/s, 91% of the 921 GB/s
total HBM peak**. Every endpoint keeps its isolated speed, which is set only by its own L32.

| E | L32 = 1 | L32 = 4 | L32 = 8 | η_E (worst) |
| ---: | ---: | ---: | ---: | ---: |
| 1 (C0–W0, isolated) | 18.9 | 52.1 | 52.6 | 1 |
| 2 | 37.7 | 104.1 | 105.2 | 0.999 |
| 4 | 75.4 | 208.3 | 210.4 | 0.999 |
| 8 | 150.7 | 416.3 | 420.6 | 0.999 |
| 12 | 226.0 | 624.5 | 631.4 | 0.999 |
| 16 (full system, 4 pairs at 3 hops) | 301.3 | 831.7 | 840.2 | 0.997 |

(Aggregate useful GB/s; the two trials differ by < 0.1%. Per-endpoint values are in `endpoints.csv`.)

## What the results say

**1. Each endpoint behaves exactly as when alone.** Per-endpoint bandwidth is 18.8, 52.0–52.1 and
52.5–52.6 GB/s at every E, the same as the isolated C0–W0 pair. The corner pair C15–E3 alone gives
the same numbers (18.85, 52.10, 52.62 GB/s), so pair position does not matter. All requesters
finish within 13 ns of each other.

**2. Nothing above the endpoints is shared enough to matter.** With one-hop pairs, each pair uses
only its own endpoint-to-cluster link, so pairs share no NoC links at all. Even the E = 16 point
stays at η_E = 0.997–0.999. Its four 3-hop pairs (C5–S0, C6–E0, C9–W3, C10–N3) cross the mesh,
but every link carries at most one pair's traffic (≤ 52 GB/s of the 64 GB/s link capacity;
`points/L8_E16/t0/noc_hw_gather.png`). The tiny 0.1–0.3% loss at E = 16 is the longer path of
those four pairs.

**3. So multi-endpoint bandwidth = sum of per-endpoint bandwidths, each set by its own L32.** With
balanced work and requesters that do not share links, the system model is simply the sum of
Experiment 1's (or the two-bus) per-endpoint values. η_E ≈ 1, so no extra term is needed.
Measured bandwidth is 0.90–0.98 of the system two-bus bound at every point
(`system_bound_check.csv`, made with `../common/system_bound.py`), the same factor as for single
endpoints in 2A.

**4. L32 = 1 gives 18.9 GB/s, slightly below Experiment 1's 19.8 GB/s at L32 = 1.06.** That fits
the two-bus model: exactly one entry per region is the worst case, with bound 19.2 GB/s;
18.9 GB/s is 98% of it.

## Does it make sense?

Yes. The HBM endpoints are independent DRAMs, each pair has its own DMA port (64 GB/s) and its
own link, and every per-pair rate stays below the port and link capacity. Nothing is shared, so
nothing degrades. This is the expected clean baseline. NoC sharing only appears when one
requester's data comes from several endpoints, which is what 2C introduces.

## Scope

These are weak-scaling numbers with perfect balance and no shared links. They show that the
memory system *can* deliver ~91% of its total peak to sparse gathers with good locality. Whether a
real placement achieves this depends on balance and on NoC sharing; see 2C.
