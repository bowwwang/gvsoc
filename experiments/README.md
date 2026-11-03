# Sparse-gather DMA experiments on SoftHier (GVSoC)

Five experiments that study how a sparse **gather** of KV-cache entries behaves on the
SoftHier many-cluster chip, comparing the software way (an *inlined loop* issuing one DMA per
entry) with the hardware way (*HW gather*: one `DMIDX` descriptor that walks an index list).

| Case | Clusters | HBM endpoints holding data | Context per cluster | What it studies |
| --- | --- | --- | --- | --- |
| [case_1](case_1/README.md) | 1 (C0) | 1 (W0) | M, private | impact of **context length** |
| [case_2](case_2/README.md) | 1 (C0) | 16, interleaved | M, private | impact of **context distribution** |
| [case_3a](case_3a/README.md) | 16 | 16, interleaved | M, private slice of a 16·M context | **contention** between clusters |
| [case_3b](case_3b/README.md) | 16 | 16, interleaved | one shared M context, one 128-entry list split contiguously (8 each) | **parallelising** one gather |
| [case_3c](case_3c/README.md) | 16 | 16, interleaved | as 3b, split at random | split pattern / locality |

M ∈ {1k, 2k, 4k, 8k, 16k, 32k} entries (k = 1024) in every case.

**Locality experiment** ([locality/](locality/README.md)): one cluster gathers 1,024 sorted entries from
one spatial cluster of width W in one HBM endpoint, with W/K = 1…256 and 3 trials each. Result: row opens
per entry = 8 / L32 exactly; bandwidth is 90–94% of peak for L32 ≥ 8, 84% at L32 = 4, and 35% for
uniform gathers (L32 ≈ 1). See [locality/analysis.md](locality/analysis.md).

**Experiment 2** (multi-cluster, multi-endpoint; design in the KB note "Experiment 2 design"):
- [exp2a_fragmentation/](exp2a_fragmentation/analysis.md): at fixed L32, splitting into 1–32 spatial clusters changes
  bandwidth by < 2%. One endpoint is limited by two command buses: the row bus (ACT 2 + PRE 1 cycles per row open) and
  the column bus (8 reads per entry). The bound 256 B·K / (tCK·Σ_regions max(8n, 24)) predicts every single-endpoint
  run within 0.89–0.97.
- [exp2b_endpoint_scaling/](exp2b_endpoint_scaling/analysis.md): one requester per endpoint scales linearly
  (η_E ≥ 0.997), up to 840 GB/s on 16 endpoints (91% of peak).
- [exp2c_striping/](exp2c_striping/analysis.md): stripe at 8 KiB regions (locality and balance kept; 832 GB/s).
  256 B striping costs ~10%, chunk placement up to 72%. All-to-all gathering (index slices) costs 2–3×.

**Serving experiment** ([serving/](serving/README.md)): 16 sparse attentions (512 of M entries each,
M = 4k–32k), served k ∈ {16, 8, 4, 2, 1} at a time by 16/k clusters per request; main metric HBM
utilization. Result: k = 16/8 give the highest utilization (35–38%), k = 1 the lowest (22–25%);
k = 4 gives the best mean request latency. See [serving/analysis.md](serving/analysis.md).

`case_2_n1024`, `case_3b_n1024`, `case_3c_n1024` (64 entries per cluster) were stopped in favour of
the serving experiment (partial reference data only).

## Common settings

| Parameter | Value |
| --- | --- |
| Chip | 4 × 4 clusters, 5 cores/cluster, 384 KiB TCDM, 1 GHz, SDK fast cores |
| NoC | FlooNoC v2 (`floonoc_v2`), **512-bit** links → each link and each cluster DMA port = 64 GB/s |
| HBM | 16 endpoints (W0–3, N0–3, E0–3, S0–3), HBM2E-3600 in DRAMSys, 57.55 GB/s each |
| Architecture file | `soft_hier_sdk/implementation/config/arch/sparse_sweep_hbm16_noc512.py` (same for all cases) |
| KV entry | FP16 × 128 = 256 B |
| Index stream | sorted (in order), random hop size, unique, seed 42; 32-bit indices = physical address / 256 |
| Variants | `inlined-loop` (1 DMA command per entry), `hw-gather` (1 gather descriptor per ≤128 entries) |
| Measured window | from the first active cluster's start to the last active cluster's finish (cluster annotation registers); index preload and result checking excluded |

"Interleaved" means entry *g* of the context is stored on HBM node *g* mod 16, at slot *g* div 16.

## Results at a glance (cycles at 1 GHz; details in each case's analysis.md)

| M | case 1 inl / HW | case 2 inl / HW | case 3a inl / HW | case 3b inl / HW | case 3c inl / HW |
| --- | --- | --- | --- | --- | --- |
| 1k | 1750 / 747 | 1766 / 767 | 1851 / 1558 | 214 / 217 | 204 / 213 |
| 4k | 1768 / 1261 | 1772 / 693 | 1848 / 1521 | 252 / 299 | 235 / 277 |
| 32k | 1784 / 1681 | 1764 / 705 | 2098 / 2024 | 251 / 250 | 240 / 249 |

- **Case 1:** the inlined loop is issue-bound (~14 cycles/entry). HW gather is bound by DRAM row
  locality in one endpoint, so its gain falls from 2.34× to 1.06× as the context grows.
- **Case 2:** interleaving over 16 endpoints hides the row-open cost. HW gather is then bound by
  the cluster's 64 GB/s DMA port, at ~700 cycles and a steady ~2.5× gain.
- **Case 3a:** 16 clusters at once saturate the endpoints (~20 GB/s each for random 256 B
  reads). HW gather becomes 2–3× slower than alone, and its gain drops to 1.04–1.22×.
- **Cases 3b/3c:** splitting one gather over 16 clusters is ~3× faster than one cluster's HW
  gather. It is latency-bound (about one memory round trip), so HW gather adds nothing with 8
  entries per cluster. Contiguous or random split makes no difference.

## Layout of this directory

```
experiments/
├── README.md            this file
├── common/sweep.py      driver shared by all cases (runs the points, copies plots, draws sweep plots)
└── case_X/
    ├── scripts/run.sh   exact command used; rerun to reproduce (finished points are skipped)
    ├── README.md        what the experiment is and its settings
    ├── analysis.md      short discussion of the results
    ├── results.csv      one row per (context length, variant)
    ├── sweep.png        runtime, bandwidth, speedup, DRAM row opens vs context length
    ├── compare_vs_*.png comparison with the reference case (where meaningful)
    └── M_<k>k/          per-point plots: indices.png, noc_inlined_loop.png, noc_hw_gather.png, hbm_nodes.png
```

Raw simulation data (logs, DRAMSys databases, binaries, full `results.json`) stays in
`soft_hier_sdk/implementation/build/sparse_sweep/<case>/M_<k>k/` (not version controlled, ~0.3–1 GB per case).

## Code (branch `bowwang/sparse-sweep` in gvsoc and in `soft_hier_sdk`, local only)

- `soft_hier_sdk/implementation/sw/SparseSweep/` — the kernel (generalised copy of `SparseAttnAccess`).
- `soft_hier_sdk/implementation/scripts/sparse_sweep/workload.py` — builds each case's index lists,
  data placement and preload ELFs; `analyze.py` — audits every run and draws the per-point plots;
  `run.py`, `step.sh` — one simulation step.
- Every run is audited: bit-exact output, DMA/NoC/HBM addresses and byte counts, index reads,
  gather rows, and HBM burst timing must all match the generated workload.

Environment: see the KB note `notes/sparse-dma/SKILL_softhier-sparse-benchmarks.md`
(`build/reproduce_dramsys/env.sh`, which `scripts/run.sh` sources).
