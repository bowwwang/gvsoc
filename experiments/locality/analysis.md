# Locality — analysis

All 24 HW-gather runs (8 widths × 3 trials) and 6 inlined-loop reference runs passed every check.
The checks cover the bit-exact checksum and exact DMA, NoC and HBM addresses and byte counts.

**Result: the hypothesis holds.** Row opens per entry follow 8 / L32 *exactly* at every point.
Useful bandwidth is a smooth function of L32 alone, with two regimes. Trials at the same width
agree within 3.6%.

| W/K | L32 (measured) | HW gather GB/s | % of W0 peak | ACT per entry (8 / L32) | Data-bus busy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 31.0 | 54.1 | 94% | 0.26 (0.26) | 94% |
| 2 | 15.8–16.0 | 52.8–53.1 | 92% | 0.51 (0.51) | 92% |
| 4 | 7.9 | 52.0–52.2 | 90% | 1.01 (1.01) | 91% |
| 8 | 4.0–4.05 | 48.0–48.3 | 84% | 2.0 (2.0) | 84% |
| 16 | 2.28–2.33 | 37.3–37.8 | 65% | 3.4–3.5 (same) | 65% |
| 32 | 1.56–1.60 | 28.2–28.7 | 49% | 5.0–5.1 (same) | 49% |
| 64 | 1.22–1.27 | 22.4–23.2 | 39% | 6.3–6.5 (same) | 40% |
| 256 | 1.05–1.07 | 19.7–20.0 | 35% | 7.5–7.6 (same) | 35% |

Inlined loop (reference): 18.7 GB/s at L32 = 31 and 18.3 GB/s at L32 = 1.07, flat. The core issuing
one DMA command per entry caps it, so it never sees the locality effect. HW gather is 2.9× faster
than the inlined loop at the contiguous end and only 1.09× faster at the uniform end.

## What the results say

**1. Row opens are set by L32 alone: 8 / L32, exactly.** Each newly touched 32-entry region opens
8 rows (one per pseudo-channel × bank-group pair of a 256 B entry), and every further useful entry
in that region is a row hit (`act_vs_L32.png`). Measured and predicted values agree to two decimals
at all 24 points, from 0.26 to 7.6 row opens per entry. Controller scheduling, refresh and initial
row state do not change this count here.

**2. Bandwidth has two regimes (`transfer_curve.png`).**
- **High locality, L32 ≥ ~8: limited by the data bus.** HW gather reaches 52–54 GB/s (90–94% of
  the 57.55 GB/s peak). Extra locality beyond L32 ≈ 8 buys only 4%. The timeline
  (`timeline_ends.png`, top) shows the bus at peak with short dips, where the next region's
  rows are being opened.
- **Low locality, L32 ≲ 2: limited by row opens.** Each row open costs about 1.7–1.8 ns of
  runtime, so bandwidth ≈ 256 B / (1.7 ns × 8 / L32) ≈ 18.8 GB/s × L32. That predicts 20.1 GB/s
  at L32 = 1.07 (measured 20.0) and 29.4 GB/s at L32 = 1.56 (measured 28.2).
- **The knee lies between L32 ≈ 2 and 8.** At L32 = 4 the gather still gets 84% of peak; at
  L32 = 2.3 it drops to 65%.

**3. Answers to the questions in the design doc.**
- *How much locality is needed?* About **4 useful entries per 8 KiB region** for 84% of peak, and
  about **8** for 90%. Uniformly random sparse gathers (L32 ≈ 1) get only 35%.
- *Where does it saturate?* Above L32 ≈ 8 the curve is flat; contiguous (L32 = 31) adds 4 points.
- *Does ACT follow 8 / L32?* Yes, exactly. At low locality each row open costs ~1.7 ns, not a
  full tRC (25 ns): the limit is the shared row-command bus (point 4), not the banks.

**4. The cost per row open (~1.7 ns) is the HBM row-command bus.** *(Corrected 2026-10-02.
An earlier version guessed bank parallelism; the 2A fragmentation runs ruled that out.)*
In this HBM2 model each channel has **one row-command bus shared by both pseudo-channels**. An
ACT occupies it for 2 cycles and the precharge (PRE) that closes the old row for 1 cycle
(DRAMSys `CheckerHBM2.cpp:523-563`, `MemSpecHBM2.cpp:94`). So the channel can open at most one
row every 3 tCK = 1.67 ns, whatever the bank. The column bus carries the 8 reads of an entry,
1 cycle each. Together:

    time per entry ≥ tCK × max(8 reads, 3 × 8 / L32 row-bus cycles)
    bandwidth ≤ 256 B / (0.556 ns × max(8, 24 / L32))

That is 57.5 GB/s for L32 ≥ 3, and 19.2 GB/s × L32 below that (dashed line in
`transfer_curve.png`). The measured low-locality slope is 18.8 GB/s × L32. In a 2A trace with
L32 = 2, ACT + PRE fill 95% of the row-bus cycles. Near the knee (L32 ≈ 2–8) both buses are
partly busy and the measured bandwidth lies 10–20% under the bound.

**5. Gather length matters a little, L32 a lot.** At the same L32 = 4, the earlier 128-entry
gather (case 1) reached 43.9 GB/s, against 48.2 GB/s here with 1,024 entries and two descriptors
in flight. At L32 ≈ 1.07 the two agree (19.5 vs 20.0 GB/s). Start-up and drain costs amortize over
longer gathers; this shows only where the DRAM is fast. So L32 parameterizes the curve
*primarily*, with a second-order dependence on gather length.

## Does it make sense?

Yes. The row-open count follows directly from the address map, and the two regimes are the usual
bandwidth-bound and activation-bound behaviour of an open-page DRAM. All trials are reproducible
within 3.6%. Caveats:
- **Refresh.** DRAMSys postponed all refreshes during these 5–14 µs windows (`RefreshMaxPostponed
  = 8`, about 17 µs at tREFI = 2.17 µs). A long-running workload would pay them.
- **Model accuracy.** These are cycle-approximate GVSoC results with an uncalibrated SoftHier DMA
  model. The L32 thresholds and the curve shape are the result, not the exact GB/s.

## Take-away

To serve sparse KV gathers efficiently from HBM, the selected entries need **at least ~4
(better ~8) useful entries per 8 KiB DRAM region**. Below L32 ≈ 2 every row open is exposed and an
endpoint delivers only about a third of its peak, no matter how the gather is issued. This curve
can now be used as a lookup for real traces: compute L32 of the trace, read off the expected
bandwidth.

Plots: `transfer_curve.png`, `act_vs_L32.png`, `timeline_ends.png`; per point
`WK_<r>/trial_<t>/indices.png` and `noc_hw_gather.png`. Data: `results.csv`.
