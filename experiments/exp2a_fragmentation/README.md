# Experiment 2A — fragmentation at fixed L32 (one HBM endpoint)

**Question.** Keep the gather size K, the number of touched 8 KiB regions U32, and therefore
L32 and the number of row opens, exactly fixed. Does splitting the occupied regions into more
separate spatial clusters (C) change bandwidth?

**Why it might.** Fixed L32 fixes *how many* rows must be opened, not *which banks* they are
in. A contiguous run of regions keeps returning to the same few bank sets (B(r) = region bits
3–4 and 0), while scattered runs may spread over more of the 8 bank sets.

## Settings

| Parameter | Value |
| --- | --- |
| Gather | K = 1,024 sorted 256 B entries, HW gather, two descriptors in flight |
| Requester → endpoint | C0 → W0 (one hop) |
| Context | 262,144 entries (8,192 regions) in W0 |
| Locality | L32 ∈ {2, 4, 8}, built exactly: U32 = K / L32 regions, exactly L32 random entries per region |
| Fragmentation | C ∈ {1, 2, 4, 8, 16, 32} equal contiguous runs of regions, random positions, ≥ 1 empty region between runs |
| Trials | 3 per (L32, C); seeds change run positions and in-region picks |
| Destination | 2-slot ring buffer in TCDM (does not affect DRAM); bit-exact checksum of the ring + full traffic audit |
| System | FlooNoC v2 512-bit, HBM2E-3600 (57.55 GB/s), open-page FR-FCFS, map `am_hbm2e_16Gb_pc_brc` |

## Metrics (`results.csv`; per-endpoint details in `endpoints.csv`)

Bandwidth (`agg_gbps`), `L32_eff`, `act_per_entry` (model 8 / L32), data-bus utilization,
**bank-set spread** `D_B4/8/16` (mean distinct bank sets among 4/8/16 consecutive occupied
regions, from the trace), and **same-bank row-open recurrence** (median time and median number
of other row opens between two opens of the same bank, from DRAMSys).

## Plots

- `bw_vs_fragments.png`: bandwidth and row opens per entry vs C, one curve per L32.
- `bw_vs_bankset_spread.png`: bandwidth vs D_B(8), one point per trace.
- `act_recurrence.png`: distribution of same-bank row-open recurrence, C = 1 vs C = 32.
- `points/L<l>_C<c>/t<t>/`: `indices.png` (which entries are gathered) and `noc_hw_gather.png`.
- `bus_model_check.png`, `bus_model_check.csv`: measured vs per-region two-bus bound for every single-endpoint trace (Experiment 1 and 2A), made with `../common/bus_model.py`.

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
