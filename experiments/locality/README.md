# Locality — how the spatial locality of a sparse gather sets HBM efficiency

**Hypothesis.** For a fixed number of useful KV entries, the locality transfer curve (DRAM row
opens and useful HBM bandwidth) can be parameterized primarily by **L32**: the number of
useful entries per touched 32-entry (8 KiB) region. This experiment tests that over the full
range L32 ≈ 1–32. Design document: "Sparse-gather locality experiment (refined)" (shared doc).

**Why 32 entries.** In the HBM2E address map, entry index bits 0–4 (address bits 8–12) are
all column bits. 32 consecutive 256 B entries therefore sit in the same 8 banks (2
pseudo-channels × 4 bank groups) and the same rows. The first useful entry of a region opens up
to 8 rows; further entries in that region are row hits. Simple model: ACT per entry ≈ 8 / L32.

## Settings

| Parameter | Value |
| --- | --- |
| Gather | K = 1,024 unique entries of 256 B (256 KiB), sorted ascending before issue |
| Context | N = 262,144 entries (64 MiB), contiguous in HBM endpoint **W0** |
| Spatial cluster | one cluster of width W = (W/K) × K at a random start s ∈ [0, N − W]; the K entries are drawn uniformly from [s, s+W) |
| Sweep | W/K ∈ {1, 2, 4, 8, 16, 32, 64, 256} → expected L32 from 32 to 1.06 |
| Trials | 3 per width (seed (42, 0x10c, W, trial)); L32 is measured per trial from the actual index list |
| Requester | cluster C0 only (one hop to W0); the other 15 clusters idle |
| Variants | **HW gather** at every point: 8 descriptors of 128 rows, **two in flight**. Inlined loop (1 DMA command per entry) only at W/K = 1 and 256, as a reference |
| System | 4 × 4 SoftHier, FlooNoC v2 512-bit (C0 DMA port 64 GB/s), HBM2E-3600 (57.55 GB/s per endpoint), open-page FR-FCFS controller, address map `am_hbm2e_16Gb_pc_brc`, 1 GHz |
| Output check | checksum over all 256 KiB gathered (bit-exact), outside the measured window; DMA/NoC/HBM traffic audited as in the other experiments |

Each run uses a fixed arch file (`config/arch/sparse_sweep_hbm16_noc512.py`). Only W changes
between widths, and only the start position s and the random draw change between trials.

## Metrics (`results.csv`, one row per trial and variant)

`U32`, `L32` (from the index list) · `gbps` (useful bandwidth = 256 KiB / gather window) ·
`util_pct_of_W0` · `cycles` · `act`, `act_per_entry`, and `model_act_per_entry` = 8 / L32 ·
`burst_miss_rate` (ACT / read bursts; a 256 B entry = 8 bursts of 32 B) · `data_bus_util_pct`
(read data-strobe time / window, both pseudo-channels) · `refreshes` (in the window) ·
`banks_touched`.

## Outputs

- `transfer_curve.png`: useful bandwidth vs measured L32 (the main result).
- `act_vs_L32.png`: row opens per entry vs L32, with the 8 / L32 model line.
- `timeline_ends.png`: W0 read bandwidth over time at the two ends of the sweep.
- `WK_<r>/trial_<t>/indices.png` (which entries are gathered, and the hop sizes) and
  `noc_hw_gather.png` (NoC traffic) per point.

Reproduce: `bash scripts/run.sh` (finished points are skipped). Discussion: [analysis.md](analysis.md).
