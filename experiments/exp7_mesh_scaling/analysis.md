# Experiment 7 — analysis

## Results (GB/s; share of HBM peak = 57.6 GB/s × channels)
| mesh | clusters / channels | local 1:1 | A2A-C (paired clusters) | A2A-all (all clusters) |
| --- | --- | ---: | ---: | ---: |
| 4 × 4 | 16 / 16 | 832 (90%) | 307 (33%) | 318 (34%) |
| 8 × 8 | 64 / 32 | 1,660 (90%) | 295 (16%) | 432 (23%) |
| 16 × 16 | 256 / 64 | 3,310 (90%) | 289 (8%) | 505 (14%) |
| 8 × 8, ideal VOQ | 64 / 32 | — | 336 (18%) | 490 (27%) |
4 × 4 and 8 × 8: mean of 2 trials (trial spread: A2A-C 2.4% at 4 × 4, 7.4% at 8 × 8; A2A-all ≤ 2.5%). 16 × 16 and VOQ: 1 trial.
The 4 × 4 A2A-C trial 0 reproduces Experiment 4 exactly (303.4 GB/s).

## Detail
| mesh | org | share of link limit (XY, ideal router) | channel idle | different-cluster switches / split regions | row opens per entry | mean latency |
| --- | --- | --- | ---: | --- | ---: | ---: |
| 4 × 4 | A2A-C | 45% of 683 | 45% | 1.7% / 0.4% | 2.00 | 1.8 µs |
| 8 × 8 | A2A-C | 38% of 780 | 70% | 7.5% / 7.1% | 2.01 | 3.0 µs |
| 16 × 16 | A2A-C | 34% of 840 | 81% | 13.8% / 12.5% | 2.04 | 6.0 µs |
| 4 × 4 | A2A-all | 47% of 683 | 42% | 1.7% / 0.5% | 2.00 | 1.8 µs |
| 8 × 8 | A2A-all | 53% of 819 | 50% | 31% / 40% | 2.11 | 3.4 µs |
| 16 × 16 | A2A-all | 55% of 910 | 64% | 56% / 65% | 2.42 | 10.8 µs |
Local 1:1: mean latency 620 ns at every size, no switches, 2.00 row opens per entry.

## Findings
1. **Local 1:1 scales linearly with the channels.** 52 GB/s per channel and 90% of HBM peak at every
   size (99.5–100% of the 52 GB/s × channels prediction). The mesh is not a limit when each channel is
   read by a near cluster.
2. **A2A-C does not scale at all.** About 290–310 GB/s at every size: the added channels add no
   all-to-all bandwidth, so the share of HBM peak halves at each step (33% → 16% → 8%). The channels are
   idle more and more of the time (45% → 81%). The per-step hot spots get worse with N (worst link per
   step: on average 2.6 / 4.6 / 8.6 pairs share it), and the measured value falls further below the
   lock-step model (388 / 442 / 475 GB/s).
3. **A2A-all scales weakly.** 318 → 432 → 505 GB/s (× 1.36, × 1.17) and holds about half of its link
   limit. It does better than A2A-C at large meshes because many requesters spread the load over more
   links at the same time. But each channel now serves many clusters at once: at 16 × 16, 56% of
   consecutive requests come from a different cluster, 65% of the regions are split, and row opens per
   entry rise 2.00 → 2.42. DRAM row locality starts to cost on top of the network hot spots.
4. **Even an ideal router does not fix the scaling.** The XY link limits (683 / 780–819 / 840–910 GB/s)
   grow much slower than the channels: at 16 × 16 they are only 23–25% of HBM peak. Ideal VOQ at 8 × 8
   recovers +14% for A2A-C (295 → 336) and +13% for A2A-all (432 → 490), less than at 4 × 4 (+31%,
   Experiment 6). With more pairs per hot link, link oversubscription dominates over head-of-line
   blocking. Open: A2A-C with VOQ at 8 × 8 (336) stays 24% below the lock-step model (442); at 4 × 4 VOQ
   reached the model. Not explained yet.
5. **Consequence.** With HBM on the perimeter, all-to-all KV access uses a shrinking share of HBM as the
   mesh grows (8–14% at 16 × 16). Only owner-computes (local access) scales. Routing and router
   improvements can at best approach the link limits, which themselves grow far slower than the channels.

## Cost
Wall time per run: 4 × 4 ≈ 110 s, 8 × 8 ≈ 730 s alone (≈ 2,300 s with 4 in parallel), 16 × 16 ≈ 6.2 h
(3 in parallel, ≈ 6 GB RSS each, after removing the per-hop NoC signal traces).
