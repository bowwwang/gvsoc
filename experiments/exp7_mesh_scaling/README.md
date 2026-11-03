# Experiment 7 — mesh scaling (4×4 → 8×8 → 16×16)

**Question.** HBM channels sit on the mesh perimeter, so channels grow with N (16 → 32 → 64) while
clusters grow with N² (16 → 64 → 256). Does local 1:1 keep the per-channel bandwidth? How does
all-to-all scale?

**Setup.** SoftHier GVSoC (branch `bowwang/exp4-noc`, uncommitted), FlooNoC v2 512-bit, XY routing,
router FIFO 2, NI 64 outstanding, HBM2E-3600 (57.6 GB/s peak per channel), HW gather 2 × 128 rows.
Work fixed per channel: K_e = 1,024 entries, exact L32 = 4, 8 KiB striping, context 16,384 entries per
channel. Organizations:
- `A` local 1:1 — one cluster per channel, minimum-total-distance pairing (4×4 uses the Experiment 2 table).
- `C2` A2A-C — all-to-all among the paired clusters, rotating schedule (one requester per channel at a time).
- `CA` A2A-all — all-to-all among all N² clusters, whole regions, staggered start.
Configs `m4`, `m8`, `m16` (FIFO router), `m8_voq1` (ideal shared-capacity VOQ, Experiment 6).

**Files.**
- `results.csv` — one row per run (bandwidth, link/HBM bounds, channel idle, request order, row opens, latency, wall time).
- `scaling_bandwidth.png` — bandwidth vs mesh, measured vs predictions; `scaling_share.png` — share of HBM peak.
- `analysis.md` — results and interpretation.
- `scripts/run.sh` — full reproduction. Driver `../common/exp7_sweep.py`, plots `../common/plot_exp7_scaling.py`,
  predictions `../common/scale_predict.py`, geometry `../common/meshgeom.py`.
Raw runs: `soft_hier_sdk/implementation/build/sparse_sweep/exp7/<config>/3/<org>_N<n>/t<trial>/`.
All 17 runs pass the address audit.
