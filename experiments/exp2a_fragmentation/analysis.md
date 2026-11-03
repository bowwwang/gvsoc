# Experiment 2A — analysis

All 54 runs passed every check: bit-exact ring checksum, and exact DMA, NoC and HBM addresses
and byte counts.

**Answer: fragmentation does not matter.** At a fixed L32, splitting the occupied regions into
1 or 32 separate clusters changes bandwidth by at most 1.6%, and row opens per entry stay exactly
8 / L32. **L32 is enough**, and bank-set spread is not a second KPI on this system. The reason is a
single serial resource, the channel's row-command bus, explained below.

| L32 | C = 1 | C = 2 | C = 4 | C = 8 | C = 16 | C = 32 | ACT per entry (8 / L32) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 36.7 | 36.7 | 36.7 | 36.7 | 36.7 | 36.6–36.8 | 4.000 at every point |
| 4 | 52.1 | 52.1 | 51.9–52.1 | 51.9–52.1 | 51.7–52.1 | 51.2–51.9 | 2.000 |
| 8 | 52.6 | 52.5–52.6 | 52.5–52.6 | 52.3–52.6 | 52.2–52.7 | 51.9–52.1 | 1.000 |

(GB/s, min–max of 3 trials; full data in `results.csv`.)

## What the results say

**1. H2A-1 holds: row opens = 8 / L32 for every C.** Exactly 4.000, 2.000 and 1.000 row opens per
entry at all 54 points.

**2. H2A-2 is rejected: fragmentation does not raise bandwidth at low L32.** At L32 = 2, the
contiguous trace (C = 1) and the 32-piece trace give the same bandwidth, to within 0.3%. In the
first trials they even finish in the same nanosecond, although their traces differ (1 run vs
32 runs).

**3. Bank-set spread changes, bandwidth does not (`bw_vs_bankset_spread.png`).** D_B(8) grows from
3.5 (C = 1) to 3.75–4.5 (C = 32): fragmented traces do use more bank sets. Bandwidth does not
follow. The same-bank recurrence is the same too: a bank is reopened after a median of 15 other
row opens (31–40 ns at L32 = 2–4) for every C (`act_recurrence.png`).

**4. Why: the row-command bus, not the banks, limits row opens.** In this HBM2 model one channel
has **one row-command bus, shared by both pseudo-channels**. Each row open uses it for 3 cycles:
ACT 2 + PRE 1, so at most one row per 1.67 ns, whatever the bank (DRAMSys `CheckerHBM2.cpp:523-563`).
At L32 = 2, ACT + PRE fill 95% of all row-bus cycles. A single serial bus does not care which
banks the row opens go to, so bank-set spread and fragmentation cannot help. The banks are never
the bottleneck: each bank is only reopened every ~31 ns, longer than its 25 ns cycle time (tRC).

**5. The two-bus model predicts every single-endpoint trace (`bus_model_check.png`).** Per 8 KiB
region holding n useful entries: the column bus needs 8n cycles (8 reads per entry) and the row
bus needs 24 cycles (8 row opens × 3). The buses run in parallel, so

    bandwidth bound = 256 B × K / (0.556 ns × Σ over regions of max(8n, 24))

Across all 78 single-endpoint runs (Experiment 1 and 2A), measured / bound = 0.89–0.97. The
missing 3–11% is start-up, drain, and interference between the two buses near the knee.

**6. Why exact L32 = 4 beats random L32 = 4 (52.1 vs 48.2 GB/s).** Experiment 1's trace at mean
L32 = 4 had a *spread* of entries per region: some regions held 1–2 entries. Those regions are
row-bus limited (24 cycles for only 8–16 cycles of data). The per-region model captures this:
bound 53.4 GB/s for the random trace vs 57.6 for the exact one, and both runs reach about 90% of
their bound. So for real traces, L32 is a good first summary, but the per-region distribution is
what the hardware sees. **Regions holding fewer than 3 entries are the expensive ones.**

**7. C = 32 is slightly slower at L32 = 4 and 8 (up to 1.6%).** 32 runs means 32 run ends, where
the first region of the next run starts cold. This is a small edge effect, not a trend.

## Does it make sense?

Yes. The result is fully explained by a mechanism read from the DRAMSys source and confirmed in
the trace: ACT + PRE fill 95% of the row-bus cycles at L32 = 2. It also corrects Experiment 1's
earlier guess that bank parallelism limited row opens; `../locality/analysis.md` has been updated.

**Caveat:** the conclusion depends on how the memory model shares the command bus. DRAMSys
models one row-command bus per HBM2 channel, shared by the two pseudo-channels. A memory system
with more independent row-command paths per endpoint (e.g. more channels per node) would raise
the row-open limit, and could make bank-level effects visible again.

## Consequence for 2B and 2C

Use C = 1 traces in 2B (fragmentation is irrelevant). Judge per-endpoint efficiency in 2B and 2C
against the two-bus bound, computed per endpoint from its own regions.
