# Experiment 2B — clean endpoint scaling (weak scaling)

**Question.** If every HBM endpoint gets its own requester, does aggregate sparse-gather
bandwidth add up as endpoints are added?

**Why one requester per endpoint.** One compute cluster has a 64 GB/s DMA port, and one endpoint
already delivers ~52 GB/s at L32 = 8. Driving several endpoints from C0 alone would measure
C0's port, not endpoint scaling.

## Settings

| Parameter | Value |
| --- | --- |
| Pairs (compute cluster – endpoint), nested | E = 1: C0–W0 · E = 2: + C15–E3 · E = 4: + C3–S3, C12–N0 · E = 8: + C4–W1, C13–N1, C11–E2, C2–S2 · E = 12: + C8–W2, C14–N2, C7–E1, C1–S1 |
| Full-system point | E = 16: + C5–S0, C6–E0, C9–W3, C10–N3. These four pairs are 3 hops apart and share links with the others, so this point is labelled separately (star in the plots) |
| Work per endpoint | K_e = 1,024 sorted 256 B entries; **the same trace on every endpoint** for a given (L32, trial) |
| Locality | L32 ∈ {1, 4, 8}, built exactly as in 2A with C = 1 (2A showed fragmentation does not matter) |
| Trials | 2 per (L32, E) |
| Isolated reference | E = 1 (C0–W0) for each (L32, trial); check: corner pair C15–E3 alone (`*_iso_pair1`) |
| Everything else | as 2A: HW gather, two descriptors in flight, 2-slot ring destination, FlooNoC v2 512-bit, HBM2E-3600 |

## Metrics

- Aggregate useful bandwidth (all bytes / time from the first start to the last finish).
- Scaling efficiency η_E = aggregate / (E × isolated C0–W0 bandwidth).
- Per-endpoint bandwidth, L32,e, row opens per entry, and data-bus utilization (`endpoints.csv`).
- Spread of the requesters' finish times.

## Plots

- `scaling.png`: aggregate bandwidth vs E (dotted: ideal E × isolated) and η_E.
- `per_endpoint_bw.png`: every endpoint's bandwidth when all pairs run together.
- `points/L<l>_E<e>/t<t>/noc_hw_gather.png`: NoC traffic. The one-hop pairs should show no
  shared links; E = 16 shows the 3-hop pairs crossing the mesh.
- `system_bound_check.csv`: measured vs system two-bus bound per run (`../common/system_bound.py`).

Reproduce: `bash scripts/run.sh`. Discussion: [analysis.md](analysis.md).
