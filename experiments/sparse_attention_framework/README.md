# Sparse-attention framework on SoftHier

File names in this tree follow `{stage}_{purpose}_{system config}_{dataflow}_{benchmark}_{other}.type`; the vocabulary and the
old-to-new table of the 2026-11-16 renaming are in `NAMING.md`.

Experiment series started 2026-11-06. The question: how should sparse-attention traffic be organised on a
SoftHier chip with one HBM channel stacked on every compute cluster, so that the memory, not the mesh, sets
the speed. The benchmark has two stages joined by one interface, the selection list: an **indexer stage**
(which positions to read; a plugin per algorithm, Latent Sparse Attention first) and an **attention stage**
(reading the rows and computing the attention, either requester-gathers or owner-computes). The agreed
assumption set, the dataflows and the seven-step plan are in the handoff document "Sparse-Attention Traffic
on SoftHier: Dataflow and Plan" and mirrored in the knowledge base
(`notes/qs3d-3d-model/DISCUSSION_2026-11-05_sparse-attention-serving-dataflow.md`).

Terminology: *compute cluster* (never "tile"), *channel* (one stacked HBM2E channel), *owner* (the compute
cluster whose channel holds part of a sequence's cache), *requester* (the compute cluster holding a
sequence's query at the start of a step and receiving the result).

## Step 1 — decode-step selection traces (`step1_lsa_traces/`)

Tool: `soft_hier_sdk/implementation/scripts/sparse_attention_framework/lsa_trace.py` (venv
`build/lsa_venv`, CPU PyTorch). It runs LSA's own selection code, vendored unmodified from
github.com/Prefrontal-AI/latent-sparse-attention at commit 5ebea732 (Apache-2.0, see `lsa_ref/NOTICE.md`),
on synthetic latent keys from a topic model (`synth.py`): G topic centres, a topic chain along the
positions with expected run length `run_length` (the skew knob), and a within-topic `spread` (same-topic
cosine about 0.70). LSA parameters as served in the paper: pools of 4, buckets of 8 (cap 16), cluster blocks
of 512, top-p 1,024 buckets, top-k 4,096 keys, 4 sinks, window 512. Queries are the S = 32 tokens following
the context, each carrying its own token's topic.

Per trace the tool stores the selected positions of every step and the query's score against every
bucket centroid, so the per-owner view of any placement (`placement.py`: striped, chunked, random over N
channels) is derived offline: selected keys per owner, the global top-p per owner, how much of an owner's
local top-p survives the exact merge, index bytes per channel, run lengths of the selected positions and
step-to-step reuse.

```
build/lsa_venv/bin/python soft_hier_sdk/implementation/scripts/sparse_attention_framework/lsa_trace.py \
    sweep --out soft_hier_sdk/implementation/build/traces/lsa --records experiments/sparse_attention_framework/step1_lsa_traces \
    --contexts 131072 262144 1048576 --run-lengths 1 64 512 --steps 32 --channels 16 64 --modes striped chunked
```

Records here: `step1_lsa_traces/summary.csv` (one row per trace) and, per trace, `manifest.json`,
`stats.json`, `stats.png`. The bulk trace data (centroids, members, selections, scores) stays under
`soft_hier_sdk/implementation/build/traces/lsa/<trace>/` and is regenerable from the manifest's seed and knobs.
Gates: the vendored upstream tests pass (26), bucket sizes are 8 on average and 16 at most, every step
reads exactly 4,096 + 512 + 4 keys, the same seed reproduces the same files, 128 k tokens take 2 s and 1 M
tokens well under a minute on one CPU.

## Round 1 scope: top-k rows only (agreed 2026-11-07)

LSA's served list per decode step is the top-k expansion (4,096 rows) plus a sliding window (512) and sinks
(4). The sink and window rows are a dense read that every query performs on the same rows; in a real system
they are served by a different mechanism than the sparse gather, and mixed into it they produced a hot spot
that was a benchmark artifact. **Round 1 (steps 2 and 3 below) benchmarks the top-k selection only**; the
window and sinks return in a later iteration. The round-0 records (window included) are kept under
`results/round0_with_window.csv`, `step3_measure/round0_with_window/` and `step2_import/round0_with_window/`.

## Step 2 — traces in the harness, dataflow A (`step2_import/`)

Experiment type `lsa` in `scripts/sparse_sweep/exp2.py` imports a step 1 trace: positions are placed by
512-token cluster block over the channels of the layout (`placement`: striped, chunked, random), with one
256 B key row per token or key + value rows side by side (`rows`), each query's list sorted by position or
kept in LSA's best-first order (`order`); query t is gathered by requester compute cluster t mod
`requesters`; `window` = none (round 1 default) | owner | striped selects whether and where the sink + window
rows are gathered. The existing gather kernel then runs the attention stage in dataflow A, requester
gathers, on the 4x4 chip with the stacked channels (`memory mem3d`, 3D) or the edge channels (`hbm`, 2D, same
chip, the other memory silent). Driver: `experiments/common/saf_sweep.py step2`; records in
`results/results.csv` (one CSV for the whole series).

Round-1 results (32 queries over 16 requesters, 4,096 rows each): with independent key topics the gather runs
at all-to-all speed (3D 456 GB/s = 49 % of the channel peak vs 54 % for the earlier all-to-all; 2D 380); with
clustered keys and independent query topics 416 (2D 348); with near-duplicate topic queries 246 / 228 over
two seeds (2D 199), because 32 near-identical sorted lists sweep the owners in lockstep and one channel
serves 11–15 % of the rows. Chunked placement 203; K+V rows 187 (one-topic queries). Details and reading in
the knowledge base note `DISCUSSION_2026-11-07_round1-topk-only.md`.

## Step 3 — what step 1 predicted, measured in the simulator (`step3_measure/`)

Switches in the `lsa` experiment: `window` (see above) and `order` (position | score | window_first |
staggered start per requester); a latency tool (`latency_by_owner.py`: request latency per owner channel and
per requester-to-owner distance from the iDMA trace); single-requester, four-queries-per-requester and
second-seed runs. Driver: `experiments/common/saf_sweep.py step3`; summary chart
`experiments/common/plot_saf_step3.py`; timelines `plot_channel_timeline.py`.

Round-1 findings: an uncontended request costs 0.45 µs plus about 15 ns per hop and one requester alone drives
98 % of its own 64 GB/s link; the requester's DMA keeps 110–150 rows in flight, so its rate is in-flight over
latency (63 GB/s at 0.45 µs, 28 at 0.9, 15 at 2.5), and all latency above 0.45 µs is queueing at owners whose
instantaneous load is unbalanced. Staggered start is worth +11 %; queries per requester change nothing in
dataflow A. The run with the window at its owner (167 GB/s, 21 % of the rows on one channel) is kept as the
round-0 reference. Decisions for steps 4 and 5 (both query models in every stage, two seeds for hot-owner
numbers, the dataflow-B bound = busiest owner's rows at 52 GB/s) in the same knowledge base note.

## Step 4 — the attention arithmetic charged to the gather (`step4_compute/`)

The gather kernel gained the attention stage of dataflow A (`compute` = none | scores | full, `heads` = 8
query heads per KV head, d = 128, fp16): per 128-row batch the transpose engine turns K into K^T, RedMule
computes S = Q.K^T, Spatz core 0 runs the online softmax (row max, exp, row sum, rescale), RedMule accumulates
O += P.V; a 3-slot destination ring (`ndesc`) keeps two descriptors in flight while the third slot is
computed. In `kv` mode a batch is [64 K rows | 64 V rows]. The generator preloads Q and computes an fp32
reference per query; `analyze.py` gates on running max, normaliser and output sums per head (2 %). Driver:
`experiments/common/saf_sweep.py step4`; summary chart `plot_saf_step4.py`. Bring-up found and fixed four
simulator defects (Spatz port width, fp16 subnormals, an iDMA stall at 256 rows in flight, uninitialised
RedMule/transpose model buffers), all recorded in the knowledge base gvsoc skill note.

Round-1 findings: the attention arithmetic costs 2,708 cycles per 128-row batch (RedMule 1,468 on 32-row tiles
for 8 real rows, Spatz 1,030, transpose 211), i.e. 12 GB/s per requester and 194 GB/s for the chip. With
independent query topics the run is compute-bound (185 GB/s, 96 % of the window in compute, the 91 us gather
fully hidden) and 3D equals 2D within 1 %; with near-duplicate topic queries 114 GB/s (gather 179 us plus 64 %
of the compute, the 2-slot ring under 1 % slower). Scores-only is 5 % cheaper than full. Every point passes the
reference check (output sums within 0.9 %). Reading and the
consequence for step 5 (dataflow B cannot beat a compute-bound A; the compute kernel is the lever) in the
knowledge base note `DISCUSSION_2026-11-07_step4-results.md`.

## Step 4b — feeding the array: the P0 kernel (`step4b_kernel/`)

Why step 4 came out compute-bound: the traces are decode traces (one token per step, 8 query heads per KV head,
fp16 rows), 4 MAC/B against a cluster ridge of 8 MAC/B, so a perfectly fed cluster is gather-bound by 2x; the
step 4 kernel spent 5x the link time because the 32 x 32 RedMule output tile had 8 useful rows and the softmax
ran on one core. The light RedMule model charges n x 2 cycles per 32 x 32 tile regardless of the columns used,
so a single 8-head query runs the array at 25 % in either orientation (knowledge base
`DISCUSSION_2026-11-09_step4b-kernel-plan.md`). Kernel `sw/SparseSweep/include/ssw_attention_v2.h` (`attn` = v2):
S^T = K . Q^T with the keys as rows (no K transpose), the online softmax column-wise on the four Spatz cores,
O += P . V with V as gathered (no V transpose); driver stage `step4b`; chart `plot_saf_step4b.py`.

Findings: 1,974 cycles per 128-row batch (RedMule 1,429, softmax 545, transpose 0) vs 2,708, i.e. 1.37x, with the
same reference agreement; independent query topics reach 249 GB/s (v1 185), 94 % of the new compute bound, 3D
equal to 2D within 1 %, while the gather alone delivers 368; topic convoys gain 7-13 % (gather-bound by the hot
owner); scores-only 277 GB/s. Dataflow A stays compute-bound at this GQA ratio until the RedMule part shrinks:
the next experiment is P1 (a taller array, `redmule_ce_height` = 64, with P.V in the O^T = V^T . P^T form).
Details in the knowledge base note `DISCUSSION_2026-11-09_step4b-results.md`.

## Step 4c — the RedMule array shape for decode (`step4c_array_shape/`)

Step 1 of the compute-scaling plan: both GEMMs with the keys / d as the array's row dimension (`attn` = v2t:
O^T = V^T . P^T, V transposed under the K . Q^T GEMM, P^T by strided stores), then three arrays by one arch line
each (`exp8_sweep.variant_arch(rh, rw)`): 32x16 (today), 64x16 (tall), 64x8 (reshaped, the same MAC count as
today). Driver stage `step4c`; chart `plot_saf_step4c.py`.

Findings: the array width is free at 8 heads per KV head, so the shape is the lever: 64x8 matches 64x16 within 3 %
(RedMule 1,114 vs 1,150 cycles per batch, 1,429 on 32x16), 1,710 cycles per batch in all, iid queries 280 GB/s
(P0 249) against 368 for the gather alone, so dataflow A is still compute-bound and the softmax (587) is now a
third of the batch. The light RedMule charges one TCDM access per row whatever its width, so its tall tiles are
access-bound (494 / 528 cycles per GEMM against 256 / 128 of array time); that accounting has to become
byte-based before a second-array experiment is interpreted. Knowledge base note
`DISCUSSION_2026-11-10_step4c-array-shape.md`.

## Step 4d — the compute-scaled cluster (`step4d_final_cluster/`)

The cluster is fixed so that the attention arithmetic is not the limiter, and stated as a budget rather than a
design result: byte-based TCDM accounting in the light RedMule (one port width per cycle instead of one row),
a decode-shaped 128 x 8 array with one pass per W row (1,024 MAC/cycle, `exp8_sweep.variant_arch(rh=128, rw=8,
rp=0)`), and kernel `attn` = v3 (both GEMMs tall, the two heads of a core interleaved, K . Q^T of the next batch
under the softmax). Driver stage `step4d`; chart `plot_saf_step4d.py`.

Findings: the two GEMMs cost 399 cycles per batch on the new array and 138 exposed with the overlap; the Spatz
softmax stays at ~600 cycles (the online-softmax dependency chain at ~20 cycles per vector instruction), so one
requester computes a batch in ~900 cycles, 1.8x the link time. With 16 requesters the shared memory delivers a
batch per requester only every ~1,400 cycles, so the stage is memory-bound: 356 GB/s with iid queries in 3D =
97 % of the gather-only rate, and 3D is ahead of 2D again on every point (iid full 356 vs 320, topic 158 vs 148,
iid scores 382 vs 346, topic scores 225 vs 193). Knowledge base note
`DISCUSSION_2026-11-10_step4d-final-cluster.md`.

## Step 5 — dataflow B: the owner of the rows computes (`step5_dataflow_b/`)

The alternative to gathering: the requester sends its query (2 KB) and a 32 B header into a mailbox slot in
every owner's TCDM; the owner pulls the row list of its segment, streams its own rows from its own channel
through the step-4d pipelined attention and returns the partial (fp16 m, l and the unnormalised O^T, 2.1 KB);
the requester merges the partials with log-sum-exp on the vector unit and 17 small RedMule GEMMs (1,702 cycles
per query). Every cluster is a requester for its own queries and an owner for everybody's, no global barrier
inside the window, every merged result checked against the fp32 reference. Driver stages `step5` (4x4) and
`step5m8` (8x8, `variant_arch(mesh=8)`); chart `plot_saf_step5.py`; owner-side table `saf_step5_owners.py`.

Findings (4x4, 16 requesters, GB/s of rows read; A = step 4d): B cuts the latency of one query 4x (15.6k vs
61.9k cycles, 16 owners working on it) but on the fixed cluster B is bound by its busiest owner's compute
while A is memory-bound and perfectly balanced: iid queries 3D 288 vs A 356, 2D 291 vs 320; convoy queries
3D 169 vs 158, 2D 171 vs 148 (B avoids the hot channel but inherits the same skew as owner load); scores mode
252 / 261 vs 382 / 346 (iid) and 216 / 224 vs 225 / 193 (topic). Per owner job (~512 rows) 5,800 cycles =
1,475 fixed (list pull, Q^T, the first gather and GEMM not overlapped, the partial DMA) + 8.3 per row, so the
fixed part is 23 % and the row imbalance another 22 % of the busiest owner's time; a second query in flight
does not help (owners serve one job at a time). B's traffic is 0.04 mesh-link bytes per useful byte in 3D
(A: 2.5). Three more defects fixed on the way: the iDMA model never completed concurrent remote writes, the
runtime's RedMule trigger could issue X = W, and the generator's segment offsets were relative to the query.
8x8 (64 clusters, 64 stacked channels, 32 requesters, 3D full; the owners pull Q with the list): iid A 558
vs B 550, convoy A 267 vs B 250: A is no longer memory-bound but bound by its requesters' kernel plus a longer
gather wait (5.2-5.7 mesh-link bytes per useful byte), B by its busiest owner whose jobs are now 2 batches each
(the 1,475-cycle prologue is half of a job). Knowledge base note
`DISCUSSION_2026-11-10_step5-results-dataflow-b.md`.

## Step 5b — dataflow B pushed to its channel bound (`step5_dataflow_b/stage5b_bar_4x4-3D_both_uniform-convoy_16req-eight-cores.png`)

Eight Spatz cores per cluster (one head each, `variant_arch(spatz=8)`, suffix `_s8`) and the fp16 bookkeeping of
the online softmax, the partial return and the merge on the FPU (`flh/fsh/fcvt`; the runtime's software
conversions cost ~25 cycles each on the critical path). Driver stage `step5b`; points `step5/s8_*` (8 Spatz) and
`step5/hw16_*` (4 Spatz with the FPU conversions only).

Findings (4x4, 3D, full, GB/s): B 16 requesters iid 281 -> 342 (FPU fp16) -> 368 (8 Spatz), convoy 171 -> 205 ->
228; A stays memory-bound (348 vs 356 iid). The busiest owner's batch after the first: 916 -> 714 -> 634 cycles
against the channel's 585 (softmax phase 721 -> 514 -> 411), so the 8-Spatz owner is at 92 % of its channel and
memory-bound at 16 requesters (steady batch 601-624). B is now ahead of A on both query models; what separates
it from its channel bound (~730 iid) is the per-job fixed cost (prologue ~1,300 + return ~410-750, 33-40 % of
the busiest owner at 16 jobs). Knowledge base note `DISCUSSION_2026-11-11_step5b-plan-eight-spatz.md`.

## Step 5c — per-job prefetch in dataflow B (`step5_dataflow_b/stage5c_*`, stage `step5pre`)
The owner takes the next job (mailbox, list and Q pulls, Q^T, first two descriptors) during the current job's last
batches and returns the partial without waiting; one global batch stream keeps the 3-slot ring full across jobs
(kernel `ssw_dataflow_b.h`, SDK a8ddc59). The 16-requester runs first deadlocked on an iDMA model defect (pulp
a11f5d9: a transfer parked behind a source conflict was forwarded over the current one, losing its remaining bursts;
only kernels that issue DMAs behind an in-flight write reach it). Results on the fixed model, 4x4, 3D, full, 8-Spatz
cluster, all passing the reference check (`results/results.csv` rows `step5/pre_*`):

| point | step 5b | prefetch | busiest owner per batch (5b -> prefetch) |
|---|---|---|---|
| iid, 16 requesters | 368.5 GB/s | 388.8 GB/s (+5.5 %) | 1,018 -> 952 cycles |
| convoy (topic), 16 requesters | 228.3 GB/s | 224.8 GB/s (-1.5 %) | 788 -> 828 cycles |
| one requester | 183 GB/s | 165 GB/s | 791 -> 941 cycles |

Timeline (`stage5c_gantt_4x4-3D_MulticastQuery_uniform_16req-prefetch.png`, `stage5c_table_4x4-3D_MulticastQuery_uniform_16req-prefetch-gantt-summary.txt`,
`stage5c_trace_4x4-3D_MulticastQuery_uniform_16req-prefetch.json.gz` vs the step-5b `stage5b_gantt_4x4-3D_MulticastQuery_uniform_16req-eight-cores.png`): the per-job fixed parts fell
from 2.22 to 0.55 us per job (prologue 21 % -> 1.4 % of the window, return 8-15 % -> 2.9 %, gather wait 15 % -> 2.5 %),
but the busiest owner's steady batch period rose from 605 to 930 ns: the job management (Q pull wait ~325 ns, Q^T on
core 0's vector unit ~330 ns, descriptor issue and bookkeeping ~100 ns per batch with the spills of the larger loop)
now runs on core 0 inside the batch loop, and the eight softmax cores wait for it at the barriers. Hidden from the DMA
latency, not from the critical path. Next lever (proposed, not implemented): core 0 control-only with softmax on cores
1-8 (the 8-Spatz variant already builds nine cores, core 8 plain and idle) and Q^T on the transpose engine, so that the
job management runs beside the softmax instead of before it.

## Step 5d — core 0 as the owner's control core (`step5_dataflow_b/stage5d_*`, stage `step5cc`, variant `_s9p0`)
Option A of the plan (user's choice): nine Spatz cores and no plain core (`variant_arch(spatz=9, plain=0)`), core 0 runs
no softmax but the owner's control (mailbox, pulls, Q^T, descriptors, waits, both GEMM triggers, partial return) and the
requester role; cores 1-8 run the softmax, one head each. The next job's state machine (take: mailbox scan + pulls;
open: Q^T, O = 0) advances in one non-blocking slice per batch under the back GEMM; K.Q^T(g+1) is triggered first;
softmax(g+1) is released right after the V^T.P^T(g) trigger (P^T double-buffered, S^T pre-zeroed under the back GEMM);
four-slot ring (kernel `ssw_dataflow_b.h`, cfg `control_core=1`, SDK 7784db0 + 5972694). Five kernel iterations, each
decided by the trace, are logged in the knowledge-base note `DISCUSSION_2026-11-11_step5d-plan-control-core.md` §6; the
no-barrier variant (counters in TCDM) was slower because nine spinning cores slow the RedMule, the barrier register is
free. The 16-requester runs found a job-start defect (a job opened during the previous job's last batch had no K.Q^T in
flight); the four-requester point `cc_pf_s9_b_3d_qiid_r4` now tests the prefetch paths in minutes.

| 4x4, 3D, full | step 5b (8 Spatz) | step 5c prefetch | step 5d control core | busiest owner, cycles per batch (5b / 5c / 5d) |
|---|---|---|---|---|
| iid, 16 requesters | 368.5 GB/s | 388.8 | **441.3 (+20 %)** | 1,018 / 952 / 839 |
| convoy, 16 requesters | 228.3 | 224.8 | **247.4 (+8 %)** | 788 / 828 / 753 |
| one requester | 183.2 | 165 | **191.5** | 791 / 941 / 785 (605 per steady batch = the gather stream) |

All pass the reference check. Timeline of the busiest owner at 16 requesters iid (`stage5d_gantt_4x4-3D_MulticastQuery_uniform_16req-control-core.png`,
`stage5d_table_4x4-3D_MulticastQuery_uniform_16req-control-core-gantt-summary.txt`, `stage5d_trace_4x4-3D_MulticastQuery_uniform_16req-control-core.json.gz`; 5b: `stage5b_gantt_4x4-3D_MulticastQuery_uniform_16req-eight-cores.png`): window 74.9 us
(5b 97.8), fixed parts 0.64 us per job (2.22), gather DMA busy 71 % (54 %), cluster-to-cluster DMA 25 % (15 %;
80 transfers of 450 ns mean, queued behind gathers on the one engine), RedMule 38 % (27 %). The owner is now bound by
its one DMA engine: gathers (~51 us) plus the list and Q pulls and the partial returns (~19 us) fill its 70.6 us of
jobs. Next lever (not implemented): take the pulls off the owner's engine (the requester pushes list and Q, as in the
step-5 `pq` protocol) and/or a second engine for cluster-to-cluster transfers; then the imbalance (1.13-1.16).
Caveat: dataflow A on `_s9p0` runs at 304.8 GB/s against 348.5 on `_s8` with the same kernel (gather wait 810 vs 760
cycles per batch): the ninth vector core costs the memory side in the model; to be checked with option B's variant
(eight Spatz on cores 1-8, plain core 0).

## Step 5e — the owner's DMA engine: two-leg iDMA model and a second engine (`step5_dataflow_b/stage5e_*two-leg-dma*` two legs, `stage5e_*second-engine*` second engine; pulp 6e76f7e, 5a0f986)
The user relaxed the model's source-conflict rule as a microarchitectural matter. The back-end now has two legs:
transfers are forwarded in issue order, the read legs run ahead (read and write AXI bursts in separate queues; a
backend as a source is empty when no read burst is pending), the write leg keeps the transfers' data in order (a
backend pushes a chunk only when its transfer is the oldest with data pending, with a wake-up when the queue
advances). A first version deadlocked (a correct hold on the partial's TCDM read line, never re-armed): found with
the blocked-path trace messages and the converter's `--state` dump, fixed. Every run is now watched by a progress
watchdog (`scratchpad/watchdog_sims.sh` through the Monitor tool) and capped by `SSW_TIMEOUT`.

| 4x4, 3D, full, control-core kernel | step 5d (serialising model) | step 1 (acks don't block) | two legs |
|---|---|---|---|
| iid, 16 requesters | 441.3 GB/s | 451.9 | 445.8 |
| convoy, 16 requesters | 247.4 | 250.9 | 251.0 |
| iid with markers | 437.8 | 436.0 | 432.7 |
| one / four requesters | 187.6 / 373.6 | 187.6 / 373.5 | 187.6 / 378.0 |

No gain: the write serialisation was not what cut the gather stream. On the busiest owner (`stage5e_gantt_…_16req-two-leg-dma.png`,
`stage5e_table_…_16req-two-leg-dma-gantt-summary.txt`, `stage5e_trace_…_16req-two-leg-dma.json.gz`) the gaps in the gather stream are still 18.4 us (18.1):
a remote pull issued ahead of channel rows holds the rows' data in the in-order reorder buffer of the read leg for
its ~450 ns round trip (one AXI id), twice per job, and the ring drains at job boundaries because the next job's
first descriptor needs its list. The out-of-order-retirement variant (`_o1`, points `o1_*`) deadlocks in the
model's tagged data path with mixed traffic (one- requester point passes; four- and sixteen-requester points freeze
with three transfers outstanding per cluster): not pursued further tonight. Open: early take of the next job (the
ring drain, software), the second engine for cluster-to-cluster traffic (option D), or a repaired out-of-order
read leg; knowledge-base note `DISCUSSION_2026-11-11_step5e-plan-owner-dma.md`.

**Option D, a second DMA engine for the cluster-to-cluster traffic (2026-11-12; variant `_d2` = `variant_arch(dma2=1)`,
arch attribute `idma_c2c_enable` -> `ARCH_IDMA_C2C_ENABLE`, stage `step5d2`, points `d2_*`; pulp 5a0f986, SDK 3af8b38).**
Model: a second `SnitchDma` instance `idma2` per cluster (plain copies only, no gather port), on the same TCDM arbiter and
NoC router; driven by the same xDMA instructions with funct7 bit 6 set (`dmsrc2`, `dmdst2`, `dmstr2`, `dmrep2`, `dmcpyi2`,
`dmstati2`), which the offload decoder routes to `idma2` and clears. Runtime `bare_dma2_*` / `flex_dma2_async_1d`. Kernel:
headers, list and Q pulls and partial returns on engine 2 with their own sequence counter (`tx2`), gather descriptors on
engine 1; the window waits both. Converter track `iDMA2 c2c`. All five points pass the reference check.

| 4x4, 3D, full, control-core kernel | step 5d | two legs | two legs + second engine (`_d2`) |
|---|---|---|---|
| iid, 16 requesters | 441.3 GB/s | 445.8 | **477.4** (+8.2 % vs 5d, +7.1 % vs two legs) |
| convoy, 16 requesters | 247.4 | 251.0 | **258.3** (+4.4 %, +2.9 %) |
| iid with markers | 437.8 | 432.7 | **458.2** (+4.7 %, +5.9 %) |
| one / four requesters | 187.6 / 373.6 | 187.6 / 378.0 | 188.1 / 373.1 (no change, as expected: latency-bound) |

Busiest owner (cluster 9, markers run; `stage5e_gantt_4x4-3D_MulticastQuery_uniform_16req-second-engine.png`, `stage5e_table_…-second-engine-gantt-summary.txt`,
`stage5e_trace_…-second-engine.json.gz`): window 75.8 -> 71.6 us; engine 1 now carries gathers only (73 % of the window, 52.0 us),
engine 2 the cluster-to-cluster transfers (19 %, 13.9 us). Off the gather queue the transfers themselves got faster:
pull list 466 -> 294 ns, pull Q 474 -> 350, partial return 870 -> 470; core 0's gather wait 99 -> 64 ns per batch;
the batch period 681 -> 672 ns, which is the K+V stream of a 64-row batch (~660 ns), so the batch chain and the
gather stream are at parity. The gaps in the gather stream fell only from 18.4 to 15.6 us (22 % of the window),
and at every remaining gap the descriptor ring is *empty* (nothing queued, nothing streaming): the engine is starved
by core 0's descriptor issue, not held by the reorder buffer any more. By cause: 7.1 us in three gaps of 1.9-3.3 us
after short jobs (one batch, three batches plus the owner's own merge on core 0, no rows), where the next job's take
and open (list + Q pull ~0.9 us, Q^T 0.34 us, first descriptor) cannot hide under the current job; 4.2 us in five
gaps of 0.6-1.2 us at jobs whose last batch is small (4-20 rows); 3.0 us in seven gaps of 0.3-0.5 us during the
`open next job (Q^T)` slice; 1.3 us in seven ~200 ns gaps at the first batch of a job. Owner imbalance 1.14 (max 67.3,
mean 59.2 us of jobs); clusters 12-15 idle for the last 6-14 us. Next lever is software: issue the next job's
descriptors from its list before Q^T (the descriptors need the list only), take two jobs ahead (three contexts) so a
short job does not expose the take, and move the owner's own merge off core 0; closing the 15.6 us would put this
owner at ~56 us (~580 GB/s on the chip), after which the imbalance is the bound.

## Step 5f — A and B on the same cluster settings, 4x4 and 8x8, channel maps, single-requester traces (stage `step5x8`, 2026-11-13)
The step-5e comparison mixed clusters and model versions: A was quoted from the 8-Spatz cluster `_s8` on the step-5b
iDMA model (348.5 iid / 173.1 convoy), B from `_s9p0_d2` on the two-leg model. Here both run on `_s9p0_d2` (nine Spatz
cores, no plain core, second DMA engine, the two-leg iDMA model) with the same traces. A's kernel is unchanged (it uses
cores 0-7 for the softmax on either cluster and does not touch the second engine). Points `d2_*_a_*` (4x4) and
`m8d2_*` (8x8, `variant_arch(mesh=8, spatz=9, plain=0, dma2=1)` = `_m8_s9p0_d2`, 32 requesters, `ctx_mult=64`).

**4x4, 3D, full attention, 16 requesters, same settings:**

| | A | B | B / A |
|---|---|---|---|
| iid queries | 378.7 GB/s (window 89 us) | 477.4 (70 us) | 1.26 |
| topic convoy | 166.6 (201 us) | 258.3 (130 us) | 1.55 |
| one requester, markers | 45.0 (46.6 us for 8,192 rows) | 188.1 (11 us) | 4.2 |

A's iid figure moved with the iDMA model: 304.8 on `_s9p0` with the serialising back-end (step 5d), 378.7 on `_s9p0_d2`
with the two-leg back-end; so the step-5e statement "B 1.37x A" compared across models and overstated B's lead on iid
(same model, same cluster: 1.26x) while the convoy ratio grew (1.55x). A run of A on `_s9p0` with the current model
(no second engine) is queued after the 8x8 phase to separate the model effect from the ninth core.

**Per-channel load maps** (`stage5f_heatmap_4x4-3D_both_uniform-convoy_16req-same-settings.png`, plotter `experiments/common/plot_saf_channels.py`; top row: rows x
bytes / chip window per channel on the fixed 0..64 GB/s scale, bottom row: the span of the channel's own activity /
chip window; the same trace gives A and B the same rows per channel). iid: rows 6.6k-10.0k per channel (owner 9 the
heaviest, 1.22x the mean). A keeps all 16 channels at 19-29 GB/s for 93-98 % of its window (every requester's
position-ordered list visits every channel throughout); B runs them at 24-36.5 GB/s, the heaviest owner for 92 % of the
window and the lightest for 69 %. Convoy: 21.7k rows on owner 15 (16.6 % of all), under 2k on owners 3, 5, 12. A drains
the hot channel at 27.5 GB/s for 90 % of its window (requesters queue there: latency 2,973 ns, queue depth 5.4), B at
42.7 GB/s for 96 % of its window, i.e. ~44 GB/s while active = the owner's channel-and-compute parity rate of step 5e,
with the other owners idle for 44-82 % of the window. In the convoy both dataflows are bound by the hot channel; B
drains it 1.55x faster because the rows do not leave it.

**Single-requester traces** (`stage5f_trace_4x4-3D_SparseGather_single_same-settings.json.gz`, `stage5f_gantt_4x4-3D_SparseGather_single_same-settings.png`, summary txt; B:
`stage5e_trace_4x4-3D_MulticastQuery_single_second-engine.json.gz`, `stage5d_gantt_4x4-3D_MulticastQuery_single_control-core.png`). A: one continuous gather stream on the requester's
engine (64 K rows then 64 V rows per batch, 333 ns each = 49 GB/s, the engine's port rate), K.Q^T 215 ns, softmax
188-242 ns on eight cores, V^T.P^T 123 ns, all under the stream; 64 batches in 46.6 us, gather 92 % of the window: A
alone is bound by its one DMA port. B: 16 owners stream their own channel in parallel, 11 us.

## Step 5g — K/V split descriptors, and a race in the control-core design found and fixed (stage `step5ks`, SDK bd71f55 + 097fdaf, 2026-11-13)
**The observation** (the user, on `stage5e_trace_4x4-3D_MulticastQuery_single_second-engine.json`): the K rows of batch 0 stream at +592..942 ns but the first
K.Q^T starts at +1,422. A batch was one descriptor ([K rows | V rows], one in-order sequence number), so K.Q^T waited for the
V rows too. **The split** (kernel cfg `kv_split=1`): two descriptors per batch with their own sequence numbers; K.Q^T from the
K rows alone; V -> V^T started by the control core once the V rows are there (checked before the barrier, waited under the
back GEMM only if missing); the back GEMM waits for the transpose; stage 16 `V wait`; the converter pairs two descriptors per
gather wait. Three placements were measured on one requester (`stage5g_trace_4x4-3D_MulticastQuery_single_kv-split-v{1,2,3}.json`): v1 put the V wait, the
V^T start and the second issue under the back GEMM (batch +44 ns), v2 before the barrier (a blocking V wait costs ~200 ns per
job start), v3 checks once and defers: the first K.Q^T 323 ns earlier, prologue −240 ns, batch +11 ns.

**The race.** The split kernel passed every run with trace markers and failed the reference check without them (O off by 4–9 %,
m and l exact, per head). A five-minute reproducer (`ks_s9_b_3d_qiid_r4`, no markers) and a bisect (`kv_split` 2–6: V^T
deferred, issue under the back GEMM, both, a P^T readback drain, the transpose never under the back GEMM) all failed, so
neither the placement nor store visibility (the model copies a vector store at issue and stalls scalar loads behind pending
stores). Root cause: at the end of its softmax each core rescaled its head's column of O (`O *= e`, the online-softmax factor,
a strided load-multiply-store) while the RedMule's back GEMM of the previous batch may still accumulate into O; the step-5d
design overlaps softmax(g+1) with back(g), so the two were only apart by timing (the baseline kernel's timing kept them apart,
the markers restored it). **Fix** (`SSW_O_BY_CONTROL`, on for every control-core B kernel): the softmax cores record e per head,
the control core applies the rescale after the P^T barrier and before the back trigger (stage 17 `O rescale`). A RedMule-side
variant (in-place O^T += O^T·diag(e−1), `o_rescale_rm=1`) fails the reference check in the model and is parked.

**Numbers with the fix** (4x4, 3D, full, all pass; the pre-fix runs are kept as `t0_prefix`):

| | one descriptor per batch (step 5e kernel) | K/V split (v3) |
|---|---|---|
| iid, 16 requesters | 462.4 GB/s (477.4 with the race in place) | 457.2 |
| convoy, 16 requesters | 257.9 (258.3) | 262.3 |
| iid with markers | 438.7 (458.2) | 435.9 |
| four requesters, no markers | – | 386.4 (373.1 with markers, pre-fix) |
| one requester, markers | 185.0 (188.1 pre-fix) | 183.9 (191.6 pre-fix) |

The rescale costs 127 ns in every batch of the busiest owner (some head's maximum moves in almost every 64-key batch) but
overlaps the next K.Q^T: its batch period grew 672 -> 693 ns and its gaps 15.6 -> 18.2 us (`stage5g_gantt_…_16req-second-engine-race-fix.png`,
`stage5g_gantt_…_16req-kv-split-race-fix.png`). The split is a wash at 16 requesters, as predicted in step 5e: the holes in the gather stream are core 0's
job slices, not the first GEMM. Kernel of record: split + control-core rescale. Headline at 4x4 with it: **457 GB/s iid (1.21x A on
the same settings), 262 convoy (1.57x A)**. Every control-core number of steps 5d–5f was measured with the race in place.
Next: step 5h, a cluster-wide scoreboard (knowledge-base plan note `DISCUSSION_2026-11-13_step5h-plan-scoreboard.md`).


## Step 5h — the cluster-wide scoreboard: the owner's units chain themselves (stage `step5sb`, variant `_sb`, 2026-11-13)
**Why.** With the step-5g kernel the busiest owner's core 0 is saturated: every per-batch step is a wait-then-start hop on
core 0 between units (DMA(K) → K.Q^T → softmax → O rescale → V^T.P^T; DMA(V) → V^T; back GEMM → ring slot → next descriptor),
and the gather stream stops whenever core 0 is in a long slice (plan note `DISCUSSION_2026-11-13_step5h-plan-scoreboard.md`).
**The unit** (`pulp/chips/soft_hier_old/scoreboard.{py,cpp}`, arch `scoreboard_enable`): eight monotonic counters per cluster
(0 DMA transfers retired, 1 second-engine transfers retired, 2 RedMule ops done, 3 transposes done, 4–7 software: SM = softmax
cores, +1 per core per batch; BT = batch-table entries), each engine pulsing its counter on completion; per-core condition
registers (three (counter ≥ threshold) pairs) with a blocking WAIT read answered when they hold (a core sleeps, no polling);
every counter change broadcast to the engines. **Start-on-event engines**: the RedMule and the transpose engine hold command
queues (MMIO: staged M/N/K/X/W/Y, three conditions, a Y = 0 flag and a tag, an enqueue register) and start the head when its
conditions hold; the iDMA front-end takes per-transfer conditions from two new xDMA instructions (`dmcnda` cond 0/1, `dmcndc`
cond 2, engine-2 forms) and holds a conditioned transfer in an in-order queue without stalling the core.
**The kernel** (`ssw_dataflow_b_sb.h`, cfg `scoreboard=1`): core 0 opens a job (waits for its list and Q, and for the context's
previous partial to have left), enqueues Q^T, then in one burst every K and V descriptor (cond: the ring slot's previous back
GEMM), K.Q^T (cond: K landed, Q^T done, softmax(g−2) left S^T; Y = 0), V^T (cond: V landed, back(g−2) left vt), V^T.P^T (cond:
softmax(g) done, V^T done), the batch-table entry, and the partial return on engine 2 (cond: the last back GEMM). The softmax
cores wait for the table entry, then for K.Q^T(g) and back(g−2) (P^T buffer free), run the softmax with the O rescale gated on
back(g−1), write m/l of a job's last batch into the partial head, and count themselves in. Core 0 does no per-batch work; the
requester's merge goes through the RedMule queue with one wait. Thresholds are absolute (counter base at the window start +
the kernel's own count); the RedMule queue is in order and the conditions have no cycle (K(g) ← back(g−NDESC) ← softmax ←
K.Q^T ← K).

**Model defects found on the way** (all three in the engine queues, none in the scoreboard): (1) the enqueue captured the
engines' live configuration registers, which a queued op overwrites when it starts between the core's config stores and its
enqueue store → staging copies; (2) the MMIO configuration stores still wrote the live registers as well, and the engines read
them during an op (tile addressing), so every running transpose and GEMM switched operands mid-way to the last enqueued
command's (a queued transpose started as 64x128 at one address and finished as 4x128 at another) → the MMIO registers are
staging only, the immediate MMIO triggers load them; (3) the harness log filter dropped the new trace lines. Plus two kernel
mistakes: the scoreboard path had skipped the old kernel's window initialisation (the TCDM is not zeroed by the loader) and
the global barrier before the sends, and the rescale gate lived in a plain static instead of the shared attention state.
A third kernel change came from the four-requester timeline: the partial return, issued at open time on engine 2 conditioned
on the job's last back GEMM, held the engine's in-order queue and with it the next job's list and Q pulls, so an owner's jobs
did not overlap (~2 us of idle stream per job boundary; a monotonic per-engine counter encodes in-order retirement, so an
out-of-order DMA queue is not the answer). Now core 0's idle loop issues the return as two unconditioned transfers once the
RedMule counter reaches the job's last back GEMM (`ssw_b_flush_returns_sb`): per job, not per batch. That in turn exposed a
fourth one: core 0 now runs a job ahead, and taking the next job on a context pulled its list and Q into the context's buffers
and overwrote its job record while the previous job on that context still had held descriptors (they read the index list when
released), a queued Q^T and an unissued return; the return went to the wrong requester, whose merge then waited forever (the
in-order queue had hidden this by delaying the pulls). The return's target is now captured at open, and take-job refuses a
context until its previous job's last descriptor and Q^T are retired (a non-blocking check; the header stays in the mailbox).

**One requester** (`sb_pf_s9_b_single`, `stage5h_gantt_4x4-3D_MulticastQuery_single_with-scoreboard.png`, `stage5h_trace_4x4-3D_MulticastQuery_single_with-scoreboard.json`): passes the reference
check at **200.9 GB/s** (step-5g kernel on the same hardware 186.7; the 4x4 single of record 183.9/185.0; +8 %). The busiest
owner's gather stream is continuous from the first K descriptor to the last V descriptor (13 batches, 7.0 us, 59 GB/s = the
stacked channel's peak); core 0's only work is the open burst (4 us for the 13 batches: ~270 ns per batch of posted MMIO
stores for two descriptors, two GEMMs, one transpose and the table entry); the softmax cores sleep on the scoreboard ~75 % of
the job. The converter (`perfetto_stages.py`) names the engine slices from the tags, adds a `transpose` track, synthetic job
spans and the scoreboard waits (stage 18).

**Numbers** (4x4, 3D, full attention; every point passes the reference check; `results.csv` rows `step5/sb_*`):

| | step-5g kernel (control core, split + rescale fix) | step-5h kernel (scoreboard) | |
|---|---|---|---|
| iid, 16 requesters | 457.2 GB/s | **534.6** | +17 % (1.41x A on the same settings, 378.7) |
| convoy, 16 requesters | 262.3 | **275.6** | +5 % (1.65x A, 166.6) |
| iid, 16 requesters, with markers | 435.9 | 530.6 | the markers cost < 1 % now (22 % before) |
| four requesters, no markers | 386.4 | 441.1 | +14 % |
| four requesters, markers | 373.1 (pre-fix) | 443.1 | |
| one requester, markers | 183.9 | 197.5 | +7 % (200.9 with the return conditioned at open) |

**Where the time goes now** (`stage5h_gantt_4x4-3D_MulticastQuery_uniform_16req-scoreboard.png`, `stage5h_table_…-gantt-summary.txt`, busiest owner = cluster 9, 16 jobs):
the gather engine is busy 84 % of the window (69 % with the step-5g kernel); the gaps in its stream shrank from 18.8 us (9.5 us at
seven job boundaries + 9.4 us inside jobs) to 7.4 us (2.8 us at three job boundaries + 4.6 us in ten intra-job gaps); the
descriptor interval fell from 679 to 621 ns median (the pure channel time of 64 rows is ~580 ns). What remains: (1) the job
boundary: the next job's pulls wait for the context's previous job to drain its descriptors, then the pull (~0.3 us) and the
first enqueue — and when the owner is also a requester, its merge (through the RedMule queue, behind the owner's queued ops)
blocks core 0 for ~1.5 us and no job is opened meanwhile (the 45 us hole on cluster 9); (2) the open burst itself: ~270 ns per
batch of posted MMIO stores (two descriptors, two GEMMs with 13 stores each, a transpose, the table entry) — a job of 13 batches
takes 3.5 us to enqueue, which is hidden only when the previous job is long enough; (3) engine 2 serialises the pulls behind
the returns (its queue is in order; 46 % busy). Per-channel map `stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-control-core-vs-scoreboard.png` (used/available over the window:
iid max 0.71 / mean 0.58 vs 0.61 / 0.50; over each channel's active span 0.76 / 0.72 vs 0.66 / 0.62; convoy 0.79 / 0.30 vs 0.75 /
0.28, the hottest channel at 0.82 of its active span). Progression chart `stage5h_bar_4x4-3D_MulticastQuery_uniform-convoy_16req-progression.png`.
The two designs are kept as two stages for the design justification (user, 2026-11-14): the same two-panel map per stage,
`stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-without-scoreboard.png` (step-5g kernel on the hardware without the unit, variant `_s9p0_d2`, kernel cfg
`scoreboard=0`, points `ks_s9_b_3d_{qiid,topic}_full` of stage `step5ks`) and `stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-with-scoreboard.png` (variant
`_s9p0_d2_sb`, `scoreboard=1`, points `sb_s9_b_3d_{qiid,topic}_full` of stage `step5sb`); both on the fixed 0..1 scale.
Reproduce: `python3 experiments/common/saf_sweep.py step5ks --only ks_s9_b_3d_qiid_full ks_s9_b_3d_topic_full` and
`... step5sb --only sb_s9_b_3d_qiid_full sb_s9_b_3d_topic_full`, then `plot_saf_channels.py --mesh 4 ... label=saf.json`.

**One requester, with and without the unit** (2026-11-16, same sources, same converter; the user's first question on the
scoreboard): `stage5h_trace_4x4-3D_MulticastQuery_single_without-scoreboard.json` (step-5g kernel, `ks_pf_s9_b_single`,
184.0 GB/s, window 11.4 us) and `stage5h_trace_4x4-3D_MulticastQuery_single_with-scoreboard.json` (`sb_pf_s9_b_single`,
202.6 GB/s, 10.4 us), with their gantts and tables. The benefit is +10 % and it sits entirely in the fixed parts of the busiest
owner's job (cluster 15, 11 batches, 7.90 vs 8.84 us): the first K descriptor goes out 0.17 us earlier (no Q^T on core 0's path
before the issue), the first K.Q^T starts the moment the K rows land instead of 0.11 us later, the tail from the last row landed
to the last back GEMM done is 0.31 us instead of 0.85 (V^T, softmax, back GEMM and the return chain on the counters instead of
core-0 hops), and the requester's merge is 1.20 instead of 1.35 us (17 GEMMs through the queue with one wait). The stream itself
is identical, 6.82 us for 22 descriptors with no gap in either case: with one requester the owner's channel is the bound, and
core 0 of the old kernel, although busy the whole job (prologue 1.69 us, rescales 1.05 us, per-batch waits), was never the
bottleneck. Core 0 with the unit: 3.8 us of enqueue stores, then 4.4 us asleep on the scoreboard.

**Core 0 without the unit, at fine grain** (2026-11-16, kernel cfg `trace_stages=2`, point `ks_pf2_s9_b_single`; records
`stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_without-scoreboard-core0-fine.*`): the coarse per-batch spans are
replaced by work / wait spans with the job and batch they belong to (`pull list`, `pull Q`, `Q^T (open)`, `issue K rows`,
`issue V rows`, `prep GEMM1`, `release softmax`, `wait softmax`, `O rescale`, `prep GEMM2`, `wait GEMM2`, `V^T trigger`,
`zero S^T`, `issue partial`, `wait K rows`, `wait V rows`, `wait GEMM1`, `wait list+Q`), and the converter fills every
remaining gap inside a job with `bookkeeping`. Busiest owner (cluster 15, 11 batches, job 10.08 us): O rescale 1.05 us (96 ns
per batch), zero S^T 0.78 (65), V^T trigger 0.45 (41), prep GEMM2 0.36 (33), issue K / V rows 0.31 / 0.25 (28 / 23 each),
prep GEMM1 0.31 (28), release softmax 0.16 (15), the per-job pull wait 0.49, Q^T 0.27 and the partial 0.18; the waits are small
(K rows 26 ns, GEMM2 20, softmax 15, GEMM1 15 per batch: the ring keeps three descriptors ahead and the engines are never
late), and `bookkeeping` is 3.70 us in 83 gaps (45 ns each). Steady-state batch, in order: zero S^T(g) 70 ns, wait GEMM2(g−2)
22, loop top 78, wait K rows(g) 15, prep GEMM1(g) 22, V^T trigger(g) 29, issue K/V rows(g+2) 52, wait softmax(g−1) 15,
O rescale(g−1) 84–138, wait GEMM1(g) 6, prep GEMM2(g−1) 31, release softmax(g) 14, plus ~280 ns of gaps.
**The markers are not free at this grain**: 165.3 GB/s and a 12.7 us window against 184.0 and 11.4 us with the coarse set
(−10 %); the busiest owner's job grew 8.84 -> 10.08 us for 290 marker stores, ~4 ns each on average and ~12 ns when
back-to-back (each is a store to the cluster register over the narrow AXI), and most of the `bookkeeping` is that cost.
In this single-requester case the overhead even flips the bottleneck: the batch period becomes 777 ns against the gather's
620, whereas without markers core 0's 653 ns period only just trails the channel. The fine trace therefore showed what core 0
does and in which order, with per-span durations right to ~10 ns, but not the budget; the next paragraph removes the cost.

**Zero-cost markers** (2026-11-16, `annot` instruction): a marker is now one instruction (custom-1 opcode, funct3 001,
I-type: stage, track and begin/end in the immediate, the batch or query argument in a register), printed by the core model
itself through its `annot` trace (`/chip/cluster_N/peM/annot`) with no bus transaction, and the ISS handler executes the
following instruction in the same cycle, so the marker takes no cycle at all (`annot_exec` in
`pulp/chips/soft_hier_old/snitch/xdma_legacy.cpp`; the legacy whole-word form is imm −2048; the store path stays under
`FLEX_ANNOT_INSN 0`). Two dead ends on the way: building the marker word in software cost 6–8 instructions per marker (the
compiler rebuilt the word and reloaded spilled values around each one), and giving the issue cycle back as a stall credit
distorted the register-timestamp bookkeeping on cores that sleep on the scoreboard (the scoreboard single lost 2 %).
Validation (same sources): no-scoreboard single without markers 191.9 GB/s / window 10.93 us, coarse markers 193.3 / 10.85,
fine markers 191.0 / 10.98 (within ±0.7 %, code placement; the store markers cost 4 % and 12 %); scoreboard single with its
coarse markers 202.7 / 10.35 against 202.6 / 10.35 with the store markers. The single-requester records are re-filed from
these runs (same names). Fine breakdown of record: busiest owner job 8.63 us, 153 spans, `bookkeeping` 2.1 us in 33 gaps
(64 ns each: the loop top and the descriptor-ring prelude, no marker cost left), span means within ~10 ns of the
store-marker run. Note the marker-free single is 191.9 GB/s, not the 184.0 measured with the store markers: the
single-requester numbers of record carried a 4 % marker penalty until now.

**Core 0 with the unit, at fine grain** (2026-11-16, `trace_stages=2` on the scoreboard kernel, point `sb_pf2_s9_b_single`,
records `stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_with-scoreboard-core0-fine.*`; 199.4 GB/s, the same
workload and settings as the no-scoreboard fine trace): the open burst is split per batch into `issue K rows`, `issue V
rows`, `enqueue K.Q^T`, `enqueue V^T`, `enqueue V^T.P^T` and `publish batch`, with `reset context` and `enqueue Q^T` at the
job start; the waits are the scoreboard model's own, now labelled by the counter they wait on (`scoreboard wait:
DMA2>=2` = the list and Q pulls, `RedMule>=22` = the job's last back GEMM). Busiest owner (cluster 15, 11 batches, job 7.94 us):
the burst takes 3.95 us (360 ns per batch: issue K / V rows 26 + 26 ns, enqueue K.Q^T 46, enqueue V^T 30, enqueue V^T.P^T 51,
publish 16, and ~165 ns of condition arithmetic between them), preceded by the 0.52 us pull wait, the 116 ns context reset
and the 25 ns Q^T enqueue, and followed by 3.82 us asleep on the scoreboard until the last back GEMM, then the 60 ns partial
issue. Against the no-scoreboard kernel's 650 ns of work and glue per batch spread over the job, core 0 here spends 360 ns per
batch up front and nothing afterwards; the stream (6.8 us, channel-bound) is the same in both. The per-enqueue cost is the
posted-store count (13 stores for a RedMule command, 9 for a transpose, ~7 per descriptor): a command block in TCDM would
cut the burst to roughly a third.

**8x8 with the scoreboard kernel** (stage `step5m8sb`, 2026-11-16/17, complete): both dataflows on the same 8x8 hardware
(variant `_m8_s9p0_d2_sb`; the unit is idle for A), 64-query traces `T1024k_rl64_{qrl1_,}s1_q64` (a new world sample, not an
extension of the 32-query traces), position-striped 512-token blocks, 1 / 16 / 32 / 64 requesters. On the traces a query's
4,096 top-k rows touch 46 of the 64 owners with 88 rows each (1.4 batches); the convoy imbalance over all queries is 4.0x.
Results (all pass the reference check; `results.csv` rows `step5/m8sb_*`; chart
`stage5h_bar_8x8-3D_both_uniform-convoy_1-16-32-64req-same-hardware.png`):

| 8x8, same hardware | A | B (scoreboard) | B/A |
|---|---|---|---|
| one requester (one query) | 49.8 GB/s (42 us) | 192.3 (10.9 us) | 3.9x (step-5f B single: 115) |
| iid, 16 requesters | 422.1 (79 us) | 863.5 (39 us) | 2.05x |
| convoy, 16 requesters | 248.5 (135 us) | 696.2 (48 us) | 2.80x |
| iid, 32 requesters | 546.7 (123 us) | 1041.2 (64 us) | 1.90x |
| convoy, 32 requesters | 424.0 (158 us) | 765.5 (88 us) | 1.81x |
| iid, 64 requesters | 857.9 (156 us) | 1191.6 (113 us) | 1.39x |
| convoy, 64 requesters | 412.9 (325 us) | 580.2 (231 us) | 1.41x |

The iid series keeps scaling for both dataflows: A 422 → 547 → 858, B 864 → 1041 → 1192 (1.39x at 64 requesters, window 113 us,
hot channel 24.7 GB/s). B's convoy rate falls from 32 to 64 requesters as the hot owner's channel saturates (34.7 → 36.4 GB/s over
the window, 63 % of its peak) with twice the queries on it, while A stays flat. Per-channel maps `stage5h_heatmap_8x8-3D_both_uniform-convoy_32req-same-hardware.png`
(over the window: A iid 0.23 max / 0.15 mean, B iid 0.44 / 0.28; convoy A 0.33 / 0.12, B 0.60 / 0.21) and
`..._64req-same-hardware.png` (64 requesters: A iid 0.31 / 0.23, B iid 0.43 / 0.32; A convoy 0.45 / 0.11, B convoy 0.63 / 0.16).
Even B is far from channel-bound at 8x8: the headroom is the per-job overhead and the merge.
Run anatomy: the iid 64-requester preload (64 x 8,192 distinct rows, 134 MB through the simulated NoC) alone took over 6 h; the
pair took 6.3 h (A) and 7.5 h (B) of wall time under a 16 h cap; convoy preloads in minutes (shared rows); the result phase is ~2.5 min per query.

**Backdoor preload (harness, 2026-11-17)**: the preload images are now written through a timing-free backdoor bus straight into the
stacked channels and the cluster TCDMs (`flex_cluster.py --preload-backdoor`, default 1, passed by `run.py` from
`SSW_PRELOAD_BACKDOOR`; 0 restores the NoC preload); nothing of the preload crosses the data NoC, so it costs no simulated time
and no trace lines. The points above were run with the NoC preload and are left as they are. Validation (stage `step5bd`, filed
points rerun; every rerun passes the reference check with identical numerics and request counts):

| point | NoC preload | backdoor | wall time |
|---|---|---|---|
| 4x4, one requester, B | 202.7 GB/s (10.3 us) | 201.8 (10.4 us) | 114 → 97 s |
| 4x4, iid 16 requesters, B | 534.6 (62.8 us) | 528.3 (63.5 us) | 1165 → 328 s |
| 8x8, iid 16 requesters, A | 422.1 (79.5 us) | 449.1 (74.7 us) | 3.2 h → 50 min |
| 8x8, iid 16 requesters, B | 863.5 (38.9 us) | 847.5 (39.6 us) | 2.9 h → 53 min |

B moves by 0.4–1.9 %; A at 8x8 by +6.4 %. A's rate is set by the per-request latency under contention at 64 open-page channels, and
the different initial DRAM state (no preload writes: closed rows, another refresh phase) changes the request interleaving: the
per-requester mean latencies move between −26 % and +10 %, the activates per channel by up to 729 of ~1,250, with no uniform
direction. So the numbers of a series are comparable only within one preload mode (the 8x8 series above is NoC-preload throughout),
and A's 8x8 numbers carry an initial-state sensitivity of several per cent that B does not have.

**Second realisation of the 8x8 series (backdoor preload, 2026-11-18; stage `step5m8bd`, points `m8bd_*`)**: all 14 points rerun
with the backdoor preload, all pass; the two 16-requester iid points reproduce the validation reruns bit for bit (the model is
deterministic: the only difference to the NoC-preload series is the initial DRAM state). Chart
`stage5h_bar_8x8-3D_both_uniform-convoy_1-16-32-64req-same-hardware-two-preload-realisations.png` (filled = NoC preload, hatched =
backdoor), maps `stage5h_heatmap_8x8-3D_both_uniform-convoy_{16,32,64}req-same-hardware-backdoor-preload.png`:

| 8x8, same hardware | A, NoC preload | A, backdoor | B, NoC preload | B, backdoor | B/A, NoC / backdoor |
|---|---|---|---|---|---|
| one requester (one query) | 49.8 | 50.3 (+1.0 %) | 192.3 | 192.2 (−0.1 %) | 3.9x / 3.8x |
| iid, 16 requesters | 422.1 | 449.1 (+6.4 %) | 863.5 | 847.5 (−1.9 %) | 2.05x / 1.89x |
| convoy, 16 requesters | 248.5 | 264.5 (+6.4 %) | 696.2 | 698.0 (+0.3 %) | 2.80x / 2.64x |
| iid, 32 requesters | 546.7 | 582.4 (+6.5 %) | 1041.2 | 1066.7 (+2.4 %) | 1.90x / 1.83x |
| convoy, 32 requesters | 424.0 | 409.6 (−3.4 %) | 765.5 | 769.1 (+0.5 %) | 1.81x / 1.88x |
| iid, 64 requesters | 857.9 | 845.4 (−1.5 %) | 1191.6 | 1196.8 (+0.4 %) | 1.39x / 1.42x |
| convoy, 64 requesters | 412.9 | 413.7 (+0.2 %) | 580.2 | 577.8 (−0.4 %) | 1.41x / 1.40x |

B moves within ±2.4 % and A within −3.4 … +6.5 % (the three +6.4 % points are A at 16 requesters and A iid at 32; at 64 requesters
A is within 1.5 %), so the per-point uncertainty from the initial state is about ±3 % for B and ±6 % for A, and the B/A ratios hold
within 0.16x. Every conclusion of the series (iid scaling for both dataflows, convoy B saturating from 32 to 64, A flat on convoy)
holds in both realisations. The per-channel maps are indistinguishable (same hot channels, same window maxima within 0.02). Wall time
of the 14 points: 46 h summed with the NoC preload, 26 h with the backdoor (the 64-requester points 2.9–3.4 h each). From here on
new series use the backdoor preload; the NoC-preload series stays the one of record for the numbers quoted above.

**Cost of the unit in the model** (for the hardware discussion): eight 32-bit counters, three condition registers per core,
one held read per core, three condition registers plus a flag/tag register per engine command, a 64-deep wait queue per DMA
engine in the plan (unbounded in the model; the busiest owner's queues never exceeded a job's worth), and the broadcast of
counter changes to four engines. The kernel uses six counters and never more than three conditions per command.
Next: shorten the open burst (a descriptor/command block the engines read from TCDM instead of per-register stores), let the
merge GEMMs bypass the owner's queue (a second queue or a priority bit), and the 8x8 runs with this kernel.

## Step 6 — KV selection distribution sweep (2026-11-18 → , plan: KB `DISCUSSION_2026-11-18_skew-sweep-plan.md`)

Instead of two named query sets, the selection distribution is described by three numbers **measured on the selection
list** for the queries actually run (`experiments/common/saf_selection_metrics.py`, `results/selection_metrics.csv`; striped
512-token blocks, owner = block mod N, window and sinks excluded): the **load skew** (busiest owner's rows / mean over the query
set), the **owners per query** (rows per owner job = 4,096 / owners) and the **query peak** (busiest owner of one query / that
query's mean over its owners). Lists are made by a direct generator with one settable factor per number
(`scripts/sparse_attention_framework/synthetic_selection.py`: hot-owner share p on a quarter of the owners spread over the mesh →
load skew; owners per query; a Zipf rank split → query peak), with the row locality sampled from a real trace's run-length
histogram (the stage-1 lists come in long runs: mean 23–28 positions, 94–95 % of rows in runs of 8 or more) and sorted by
position. The stage-1 LSA traces are the real-world reference points on the same axes. Records in `step6_selection_distribution/`
(`stage6_line_{mesh}-3D_both_{hot-share|owners-per-query|query-peak}-sweep_{n}req-backdoor-preload.png`: rate vs the measured
factor for A, B and the static link bound, B/A below, real traces hollow). "Bound" in the tables below is the harness's static
link bound: dataflow A's read-return traffic over the busiest mesh link at 64 GB/s (`meshgeom.static_bound`), the roofline of A.
B moves no rows over the mesh; its roofline is its busiest owner's stacked channel at 57.6 GB/s, and its distance from it is
that channel's utilisation over the window, given as "B hot channel"; points `step6/{4x4|8x8}_{A|B}_share{p}_owners{F}_peak{S_q}_seed{n}_r{requesters}`
in `results.csv`; all with the backdoor preload.

**Phase 0 — 4x4 flow validation (16 owners, 16 requesters), DONE 2026-11-18.** Base = the real 4x4 iid trace's shape (all 16
owners per query, query peak 2.4, uniform share); every point passes the reference check:

| 4x4, 16 requesters | load skew | query peak | A | B | B/A | link bound | A / link bound | B / link bound | B hot channel |
|---|---|---|---|---|---|---|---|---|---|
| synthetic base (share 0.25, peak 2.4) | 1.08 | 2.4 | 344.4 | 568.3 | 1.65x | 852 | 0.40 | 0.67 | 66 % |
| real iid trace (reference) | 1.23 | 2.2 | 369.9 | 528.3 | 1.43x | 894 | 0.41 | 0.59 | 70 % |
| hot-owner share 0.7 (4 of 16 owners) | 3.22 | 4.8 | 146.6 | 226.9 | 1.55x | 424 | 0.35 | 0.53 | 79 % |
| query peak 6 | 1.56 | 5.9 | 342.2 | 429.7 | 1.26x | 609 | 0.56 | 0.71 | 73 % |

Readings: (1) the flow holds end to end (generator → metrics → harness audits → plotter), and the synthetic base reproduces the
real trace within the per-point sensitivity found in step 5h (A −7 %, B +8 %; both at 40 % / 59–67 % of the link bound). (2) The
hot-owner share moves both dataflows alike: from skew 1.08 to 3.22 A and B both fall 2.4x while the bound halves, so both lose
efficiency against the bound and B/A stays 1.55–1.65x. (3) The query peak is B's lever and not A's: from peak 2.4 to 5.9 A is
unchanged (344 → 342) while B loses 24 % (568 → 430) and B/A falls to 1.26x — the requester's merge waits for the slowest owner
of each query. Wall time 6–9 min per point.

**Phase 1 — 8x8, 64 requesters (64 owners), DONE 2026-11-19.** Base = the real 8x8 iid trace's shape (46 owners per query, query
peak 4.1, uniform share); one factor at a time, three levels each; every point passes; 2.6–3.5 h per point, 15 h for the 14 runs
with three in parallel. Charts `stage6_line_8x8-3D_both_{hot-share,owners-per-query,query-peak}-sweep_64req-backdoor-preload.png`
(the real traces hollow, from the step-5 backdoor series):

| 8x8, 64 requesters | load skew | owners/query | query peak | A | B | B/A | link bound | A / link bound | B / link bound | B hot channel |
|---|---|---|---|---|---|---|---|---|---|---|
| base (share 0.25, 46 owners, peak 4) | 1.26 | 46 | 4.0 | 886 | 1305 | 1.47x | 1824 | 0.49 | 0.72 | 45 % |
| hot-owner share 0.55 | 2.87 | 46 | 5.2 | 535 | 825 | 1.54x | 1488 | 0.36 | 0.55 | 64 % |
| hot-owner share 0.85 | 3.79 | 46 | 6.7 | 397 | 663 | 1.67x | 1238 | 0.32 | 0.54 | 68 % |
| 16 owners per query | 2.62 | 16 | 4.0 | 721 | 1042 | 1.45x | 1488 | 0.48 | 0.70 | 74 % |
| 64 owners per query | 1.26 | 64 | 3.9 | 842 | 998 | 1.19x | 1899 | 0.44 | 0.53 | 34 % |
| query peak 1 | 1.15 | 46 | 1.0 | 861 | 1346 | 1.56x | 1900 | 0.45 | 0.71 | 42 % |
| query peak 16 | 1.82 | 46 | 15.3 | 788 | 1087 | 1.38x | 1289 | 0.61 | 0.84 | 54 % |
| real iid trace | 1.33 | 46 | 4.1 | 845 | 1197 | 1.42x | 1657 | 0.51 | 0.72 | 43 % |
| real convoy trace | 4.02 | 43 | 3.5 | 414 | 578 | 1.40x | 1098 | 0.38 | 0.53 | 63 % |

Readings: (1) the real traces sit on the synthetic curves (the iid trace next to the base, the convoy trace just below the
share-0.85 point where its lower fan-out and four idle owners put it). (2) Hot-owner share: both dataflows fall with the bound,
A faster (49 → 32 % of its link bound, mean latency 2.0 → 4.8 us) than B (its hot channel 45 → 68 % busy), so B's lead widens
from 1.47x to 1.67x: the queue at the hot channel hurts the latency-bound requester more than the streaming owner. (3) Owners per
query is job size, and job size sets how busy B keeps its busiest channel: 74 % at 16 owners per query (four batches per job),
45 % at 46 (1.4 batches), 34 % at 64 (one batch per job); B's lead is 1.45x, 1.47x and only 1.19x, because with short jobs the
per-job chain (take the job, pull the list and the query, transpose the query, return the partial, pad the last batch) is longer
than the job's own stream and one job of run-ahead cannot hide it, while A is unchanged. (4) Query peak: at 8x8 it hits both
(at 4x4 A was flat): from peak 1 to 15, A loses 8 % and B 19 % (B/A 1.56 → 1.38x) while the link bound falls 32 % because a
concentrated query loads the busiest link more; B's hot channel goes from 42 % to 54 % busy. Over
the whole explored space at 64 requesters B leads by 1.19–1.67x; the smallest lead is at one-batch jobs, and no axis brings A
level at this requester count. Phase 2 (32 and 16 requesters) measures the requester dependence of the lead.

**Note (2026-11-20):** the B rates of step 6 above were measured with the model's per-beat write path (two wide flits per
64 B of write data); step 7 I0 corrected it (one header per burst) and every B point is re-measured there, the A points
are unchanged (reads untouched). Use the `..._one-header-per-burst.png` charts and the step-7 tables for B from now on.

## Step 7 — pushing dataflow B toward its channel bound in software; I0 the model's write path first (`step7_owner_pipeline/`, plan: KB `DISCUSSION_2026-11-19_step7-plan-owner-pipeline.md`)

**I0, the model's write path (2026-11-19).** The NoC ingress bridge split every plain write into single-beat bursts, so each
64 B of write data cost two wide flits (address header + data); the RTL chimney sends one header per burst. This doubled the
link time of B's partial returns (2 KB each, 45 of them converging on one requester in the single-requester case) and of the
requesters' 32 B headers. Fix (variant `_wb`, arch `noc_write_whole_burst = 1`, bridge property `write_whole_burst`): one
burst per write access (up to the 4 KB page), one header, one data flit per 64 B, one acknowledgement. The DMA hands the
bridge whole transfers (TCDM width 128 banks x 32 B = 4 KB), so a 2 KB partial is one burst. Two defects came with it and
are fixed in the same step: the interface cut data flits every 64 B from the burst start, so a burst starting 32 B into a
line (the single-requester mailbox: a one-header row leaves `ssw_b.res` at +32) made flits straddle a line, which the egress
bridge split into two beats and acknowledged twice — a use-after-free and a simulator crash (KB note §6); data flits are now
cut at 64 B-aligned lines (the first flit of an unaligned burst is narrow, as an AXI beat), the egress bridge stops on a
straddling write beat, and the kernel aligns `qbuf`/`res` to 64 B.

**Validation on the single-requester point** (`step6/8x8_B_single_markers_whole-burst`, backdoor preload; before = the same
point with per-beat bursts, `m8bd_pf_s9_b_single`; records `stage7_{trace,gantt,table}_8x8-3D_MulticastQuery_single_one-header-per-burst.*`):

| | per-beat bursts | one header per burst |
|---|---|---|
| rate over the chip window | 192.2 GB/s | 204.8 GB/s (+6.6 %), reference check passed |
| chip window | 10.78 us | 10.11 us |
| partial return, mean / max over the 45 owners | 1.76 / 3.20 us | 0.39 / 1.09 us |
| last partial lands at | 6.35 us | 5.51 us |
| merge starts at | 6.93 us | 6.26 us |
| the 44 other owners' jobs (mean) | 1.99 us | 1.99 us (identical: reads untouched, deterministic model) |
| the requester's own job (it is owner 0) | 2.91 us | 3.59 us (K gather 0.99 -> 1.61 us) |

The requester's own job is now the last one: its K/V row reads wait at its tile behind the returns, which arrive at twice
the data rate and are served by the egress bridge in arrival order (the RTL has separate AR and AW/W channels and parallel
TCDM/channel targets) — proposed as model item I0b in the plan. The 16-requester base and query-peak-16 marker points had
already passed with the change (+3.0 % and +0.1 %; their mailbox is aligned, so the straddling flit never occurred there);
the 16-requester base point rerun on the fixed models is bit-identical (887.7 GB/s). The 4x4 group (run first, the user's
rule for model edits from now on) passes the reference check on all four B points, with the small gains expected where the
returns do not converge on one tile:

| 4x4, 16 requesters, B | per-beat bursts | one header per burst |
|---|---|---|
| base (share 0.25, 16 owners per query, peak 2.4) | 568.3 GB/s | 573.7 GB/s (+0.9 %) |
| hot-owner share 0.7 | 226.9 GB/s | 227.0 GB/s (+0.0 %) |
| query peak 6 | 429.7 GB/s | 433.5 GB/s (+0.9 %) |
| real iid trace | 528.3 GB/s | 536.7 GB/s (+1.6 %) |

Every step-6 B point is then re-measured with the corrected write path (stages `step6_whole_burst_*`, point names with
`_whole-burst`; the A points stay since reads are untouched). 8x8 at 64 requesters, all nine pass the reference check:

| 8x8, 64 requesters, B | per-beat bursts | one header per burst |
|---|---|---|
| hot-owner share 0.25 (base: 46 owners per query, query peak 4.1) | 1304.6 GB/s | 1335.9 GB/s (+2.4 %) |
| hot-owner share 0.55 | 825.3 GB/s | 845.1 GB/s (+2.4 %) |
| hot-owner share 0.85 | 662.6 GB/s | 665.2 GB/s (+0.4 %) |
| owners per query 16 | 1042.2 GB/s | 1036.6 GB/s (−0.5 %) |
| owners per query 64 | 998.4 GB/s | 1075.3 GB/s (+7.7 %) |
| query peak 1 | 1345.8 GB/s | 1377.7 GB/s (+2.4 %) |
| query peak 16 | 1086.6 GB/s | 1100.5 GB/s (+1.3 %) |
| real iid trace | 1196.8 GB/s | 1229.6 GB/s (+2.7 %) |
| real convoy trace | 577.8 GB/s | 593.4 GB/s (+2.7 %) |

The gain follows the return convergence (64 returns per query gain most) and vanishes where the hot owners' channels bound
the run; with 16 returns per query the faster returns cost half a percent through the sink interference of I0b. The step-6
charts redrawn with the corrected B series: `step6_selection_distribution/stage6_line_8x8-3D_both_{hot-share,owners-per-query,query-peak}-sweep_64req-one-header-per-burst.png`.
The 32- and 16-requester B points (2026-11-20; three points at 32 and the base at 16 had per-beat values, the others are new
baseline values, phase 2 had not reached them):

| 8x8, B, one header per burst | 32 requesters | 16 requesters |
|---|---|---|
| hot-owner share 0.25 (base) | 1121.4 GB/s (per-beat 1109.6, +1.1 %) | 882.7 GB/s |
| hot-owner share 0.55 | 787.1 GB/s (per-beat 772.5, +1.9 %) | 661.6 GB/s |
| hot-owner share 0.85 | 595.7 GB/s (per-beat 588.5, +1.2 %) | 544.1 GB/s |
| owners per query 16 | 1261.4 GB/s | 923.6 GB/s |
| owners per query 64 | 1018.3 GB/s | 832.5 GB/s |
| query peak 1 | 1131.5 GB/s | 834.5 GB/s |
| query peak 16 | 905.6 GB/s | 698.9 GB/s |

Four shapes were killed as hangs at 16 and 32 requesters (simulated time advancing with no event). The marker rerun (stage
`step6_stall_trace`) showed they were not hung: every cluster had finished its window, and the post-window report phase (64
global barriers, one cluster at a time printing ~1300 characters through the remote console register at ~100 ns each, 8.8 ms
of idle simulated time on the 8x8 with the memory recorder sampling all along) crawled for hours. Since 2026-11-20 the result
lines travel over the annotation channel (`SSW_REPORT_ANNOT`, kernel cfg `report_annot`, default on: three characters per
`annot` event on track 15, reassembled by `run.py` and `analyze.py`, no per-cluster barrier loop). With it the four shapes
completed in about twenty minutes each (21:20-21:56, all passing the reference check): at 16 requesters owners per query 64
832.5 GB/s, query peak 1 834.5, query peak 16 698.9; at 32 requesters query peak 16 905.6. The B baseline of step 6 is
complete at 64, 32 and 16 requesters; the 32- and 16-requester charts are redrawn (`stage6_line_8x8-3D_both_*_{32,16}req-one-header-per-burst.png`).
Note (KB `DISCUSSION_2026-11-19_remote-write-serialisation.md` §6, 20:10 and 22:00).

**Where dataflow B's channel time goes on the uniform 4x4 point (2026-11-23, user's question; records
`stage6_linkmap/heatmap/bar_4x4-3D_both_uniform_16req-one-header-per-burst.png` and the marker run
`stage6_{trace,gantt,table}_4x4-3D_MulticastQuery_uniform_16req-markers.*`, stage `step6_trace_4x4`, 532.2 GB/s with markers vs
536.7 without).** Over the whole window the channels are 58 % used (max 71 %), while active 73 % (max 77 %): the loss is not the
final reduction. On the 62.5 us window, the channels start at 2-3 % (header send, first job open); the owners finish their last
job between 67 % (cluster 12, 6.6k rows) and 92 % (cluster 9, 10.0k rows), so the lightly loaded channels idle for up to a third
of the window waiting for the heaviest one: the ±30 % per-channel row imbalance of sixteen independent query footprints (each
query's 4096 tokens come in ~140 runs over 60-190 of the 2048 blocks, busiest channel 1.8-3.1x its mean; summing sixteen
independent footprints leaves 0.70x..1.29x, exactly what a random relabelling of the channels gives; 1.11x at 64 queries). The
tail from the last owner's job to the last merge is ~8 % of the window (~5 us). The requesters' merges complete in a staircase
in cluster order (27, 30, 32, ... 98, 100 % of the window): all headers are sent at time zero and every owner serves its sixteen
jobs in slot order, so requester 0's partials are back first and requester 15's last; throughput is unaffected, the per-query
latency is spread over the window by the job order.

**I1, the incremental merge (2026-11-20, kernel cfg `merge_incremental=1`, SDK `ssw_dataflow_b.h`).** The requester no
longer waits for all partials and then runs a 64-owner pre-pass and 46 GEMMs: it folds each partial in as it arrives (core 0,
between its owner-role steps): on the vector unit, one 8-lane vector per quantity, m' = max(m, m_o), e = exp(m - m'),
e_o = exp(m_o - m'), l' = e l + e_o l_o, then two RedMule commands, Y += Y . diag(e - 1) (in place, = Y . diag(e)) and
Y += O_o^T . diag(e_o); the finalisation after the last partial is diag(1/l) and one GEMM. The poll scans only the owners
still pending (the list shrinks as they fold), the 64 x 17-store slot reset is gone. Tried on the 4x4 first (user's rule),
corrected write path, all points pass the reference check with deviations of 0.2–0.4 % against the 2 % tolerance
(fp16 rescaling in arrival order is harmless):

| 4x4, B | one header per burst, old merge | incremental merge |
|---|---|---|
| single requester, chip window | 202.3 GB/s, 10.23 us | 220.4 GB/s (+8.9 %), 9.39 us |
| base, 16 requesters | 573.7 GB/s | 583.5 GB/s (+1.7 %) |
| query peak 6, 16 requesters | 433.5 GB/s | 436.6 GB/s (+0.7 %) |
| real iid trace, 16 requesters | 536.7 GB/s | 544.4 GB/s (+1.4 %) |

Single-requester tail after the last partial (records `stage7_{trace,gantt,table}_4x4-3D_MulticastQuery_single_{one-header-per-burst,merge-incremental}.*`):
before, last partial 8.73 us -> merge 8.80 +1.20 (pre-pass, 17 GEMMs) -> reset -> window end 10.23 (1.50 us of tail);
after, 16 folds of 0.14 us each during the return wave, last partial 8.91 -> last fold 9.11 -> finalisation 9.13 +0.20 ->
window end 9.39 (0.48 us of tail). The requester's own job ends 0.19 us later than before (its core 0 also folds); at
16 requesters that is inside the gains above. Next (E1): the 8x8 single requester and the five 8x8 B points at 64 requesters.

**I8, the arrival ring (2026-11-20, kernel cfg `arrival_queue=1`, with the incremental merge).** Producer-consumer trigger instead
of flag scanning: after its partial and head are issued, the owner's core 0 takes a ticket with an atomic add on the requester's
sync memory (one word per query slot, over the sync bus) and sends its id into the requester's ring at that ticket on the same
engine, so the word lands after the head; the requester consumes the ring in ticket order (one word read per check) and
finalises at the owner count. 4x4, same four points, all pass: base 583.5 -> 585.3 GB/s, query peak 6 unchanged, real iid
544.4 -> 545.8, single requester 220.4 -> 219.8 (window 9.39 us both). The ticket costs the owner 10–21 ns (sync bus round
trip on the 4x4); folds start on average 0.35 us after their partial lands instead of 0.56 us with the pending-list scan, but
the tail after the last partial was already 0.05 us with 16 owners, so the window does not move. Kept as the trigger from here
on (no scan at all, constant cost per arrival, the form the user asked for); its value shows with more owners per query.
Records `stage7_{trace,gantt,table}_4x4-3D_MulticastQuery_single_arrival-queue.*`.

**I3, heaviest job first (2026-11-20, kernel cfg `heavy_first=1`).** The requester sorts each query's owners by rows (once,
before the window) and sends the headers in that order, so the biggest job starts first. Single requester 4x4: the biggest
job (cluster 15) starts at 0.36 us instead of 0.95 us, ends at 7.88 instead of 8.77, window 9.39 -> 8.46 us, rate 219.8 ->
243.6 GB/s (+10.8 %). At 16 requesters it COSTS 1-2 % (base 585.3 -> 571.9, query peak 6 436.6 -> 431.5, real iid 545.8 ->
536.8): the headers that reach an owner first are now the big jobs of every query, the small pieces of other queries queue
behind them at that owner, and with one query in flight per requester the late small pieces delay the next query. Heavy-first
is therefore an option for the single-query latency, not the default for throughput; the owner-side job order (shortest
piece first, or by requester deadline) is a separate question for later.

**I2, run-ahead depth 4 (2026-11-20, kernel cfg `run_ahead=4`; 2 before, fixed at 4 by the user's decision, no sweep).** The
owner's job contexts (list, query, Q^T, O accumulator, partial head, scoreboard bookkeeping) are a `run_ahead` array, so
core 0 takes, pulls and queues up to three jobs ahead; the engines' command queues hold them (unbounded in the model, see
the note), the DMA issue stalls core 0 when 64 transfers are outstanding. On top of I1 + I8 + I3, 4x4: base 571.9 -> 588.6
GB/s (+2.9 %), query peak 6 431.5 -> 446.8 (+3.5 %), real iid 536.8 -> 546.8 (+1.9 %); the single requester is unchanged
(one job per owner; 243.6 -> 240.2, a layout effect of the larger context arrays). All pass the reference check. The same
depth without heavy-first (points `..._run-ahead-4-no-heavy-first`): base 585.3 -> 583.5 GB/s (−0.3 %), query peak 6 436.6 ->
447.0 (+2.4 %), real iid 545.8 -> 555.7 (+1.8 %), all pass. So at 16 requesters on the 4x4 the run-ahead depth is worth about
+2 % where jobs are short or uneven and nothing at the base, heavy-first costs 1–2 %, and the two together are a wash at the
base: the 4x4 at 16 requesters is bound by the hot owner's channel, and these items only trim the chain around each job.
The stack kept for the next items is I1 + I8 + I2 (run-ahead 4) with heavy-first off (an option for the single-query latency).

**I1 verified in the trace at 16 requesters (2026-11-24, user's request; 4x4, uniform real iid trace; marker runs
`stage6_trace_4x4-3D_MulticastQuery_uniform_16req-markers` = baseline, 532.2 GB/s, and
`step7_owner_pipeline/stage7_trace_4x4-3D_MulticastQuery_uniform_16req-markers-merge-incremental`, 536.4 GB/s, stage
`step7_trace_4x4`; per-requester figure `stage7_gantt_..._requesters6-15-baseline-vs-merge-incremental.png`).** Per requester,
its 16 partials arrive spread over 6-15 us. Baseline: one merge after the last partial, 1.2-3.5 us of core-0 time, and it
starts only when core 0 is between owner jobs: 1.3-7.1 us after the last partial (mean 3.1). Incremental: 16 folds of ~0.2 us
as the partials arrive plus a 0.45 us final step; total core-0 merge time 3.3 us instead of 1.7 (every fold has a fixed cost),
but the step after the last partial shrinks from 1.2-3.5 us to 0.45 us when core 0 is free. Where core 0 is still inside an
owner job when the last partial lands (requesters 0-11), the last fold waits for that job and the tail stays 2-7 us; for the
requesters whose owner role has finished (12-15, the ones that close the window) the tail drops from 1.3-1.4 to 0.4-0.5 us.
Hence +0.8 % on the window at 16 requesters (the last requester's tail) and +9 % for a single query (core 0 always free). The
doubled core-0 merge time is the cost to watch on the 8x8 (46-64 folds per query).

**Job order and the staircase (2026-11-24, user's question; kernel cfg `job_order`, 0 = mailbox slot order, 1 = rotated start;
records `stage7_{trace,gantt,table}_4x4-3D_MulticastQuery_uniform_16req-markers-job-order-rotate.*`).** A requester sends its
headers in owner order, but all sixteen requesters send at time zero and every header lands within 0.6 us; what orders the
work is the owner's mailbox, indexed by requester id and scanned from slot 0 (then round-robin from the last slot served), so
in a closed batch every owner serves requester 0 first and 15 last: queries complete at 13, 19, 22, ... 63 us (mean 40.5 us,
spread 49 us). With each owner starting at its own slot (`job_order=1`) every requester is first at one owner and last at
another: completions 51-63 us (mean 57.2, spread 12), window 63.0 -> 63.3 us (529.3 vs 532.2 GB/s, noise). So the order is a
latency-distribution choice with no throughput effect: the gang order minimises the mean query latency of a batch, the rotated
order equalises it at the cost of +41 % mean; the bias by cluster id only matters across rounds, where the round-robin scan
pointer already serves later rounds in arrival order. Default stays 0.

**I2b, early take (2026-11-24, user's rule "a waiting header and a free context mean the pulls go out now"; kernel cfg
`early_take=1`, SDK `ssw_dataflow_b_sb.h`).** The trace question above showed the owner loop was serial per job: take (issue
the list and Q pulls), open (wait for them, 0.3-1.3 us; issue the descriptors), returns and requester poll, then the next take,
so job k+1's pulls never overlapped job k's open and the channel idled ~1 us after every short job, whatever the run-ahead
depth. Now core 0 takes every waiting header into every free context before opening the current job. On the kept stack
(I1 + I8 + I2), 4x4, 16 requesters, all passing the reference check: base 583.5 -> 650.9 GB/s (+11.6 %), real iid 555.7 ->
593.7 (+6.8 %), query peak 6 447.0 -> 449.5 (+0.6 %, the hot owner's long jobs leave no gaps to close); single requester 220.1
(one job per owner, nothing to take ahead; 220.4 with I1 alone, 240.2 with heavy-first on). The marker run on the iid point
(`stage7_{trace,gantt,table}_4x4-3D_MulticastQuery_uniform_16req-markers-early-take.*`, 582.0 vs 532.2 GB/s with markers):
cluster 15's jobs now open at 1.3, 4.8, 6.1, 8.3, 11.3 us instead of 1.0, 4.8, 7.7, 10.2, 13.8; the waits inside the opens
fall from 12.8 to 4.7 us in total; cluster 15 has no gather gap over 0.3 us left; over the 16 channels the gather engines'
idle time inside their active span drops from 17.4 % to 4.2 % and the window from 63.0 to 57.5 us. Heatmap
`stage7_heatmap_4x4-3D_MulticastQuery_uniform_16req-stack-vs-early-take.png`. The kept stack is now I1 + I8 + I2 + I2b.

**I2c, take first (2026-11-24, user's rule "the owner role has priority over the requester role's reduction"; kernel cfg
`fold_budget=1`, SDK `ssw_dataflow_b.h`).** After early take, 71 % of the remaining gather gaps (18.9 of 26.5 us over the 16
channels) followed requester-role work on core 0: a burst of jobs ending together frees contexts while core 0 is folding its
own query's partials (0.15 us each) or running its final merge, and nothing is taken or opened until it returns to the loop
head. Now the poll folds at most one partial per visit, so the owner loop (take, open) runs between folds. On the kept stack
+ early take, 4x4, 16 requesters, all passing: base 650.9 -> 664.4 GB/s (+2.1 %), query peak 6 449.5 -> 455.8 (+1.4 %), real
iid 593.7 -> 586.1 (−1.3 %; the marker runs say +0.4 %: noise), single requester unchanged. In the iid marker run
(`stage7_{trace,gantt,table}_4x4-3D_MulticastQuery_uniform_16req-markers-take-first.*`) the gaps over 0.3 us fall from 29
(26.5 us) to 14 (8.8 us) and the requester-role ones from 15 (18.9 us) to 3 (2.2 us); the busiest channel's gaps 2.0 -> 0.5 us
in a 53 us span, which is why the window moves little (57.5 -> 57.3 us): the pipeline is now clean on the 4x4 and the
window is the channel imbalance. Kept (the insurance for the 8x8, 46-64 folds per query): stack = I1 + I8 + I2 + I2b + I2c.
The reduction's matrix part (two 128x8x8 RedMule commands per fold, 32 per cluster per query) takes 1.8 % of the RedMule's
time (RedMule 40 % busy, transpose 27 %, softmax cores 25 % each, channel 72 %, busiest 90 %): the cost is the core-0 work
around it, not the tensor work. Beyond I2c: a merge core among the idle softmax cores (software), and a doorbell counter in
the scoreboard bumped by landing partials (hardware) so folds start without polling.

**I7, the pull protocol and row-wise reducers (2026-11-20, kernel cfg `partial_pull=1` and `reduce_tree=1`, 512 KiB TCDM
variant `_tcdm512` for the landing slots and the reducer state, SDK `ssw_dataflow_b_sb.h`).** An owner no longer writes its
partial into the requester: it posts a 64-byte header (m, l, the partial's address, an acknowledge address) into the
receiver's header ring (a ticket by a remote atomic), the receiver pulls the 2 KiB partial into a landing slot when it has
one (one per owner), detects the landing by a trailing 4-byte read behind the data on the same in-order engine, folds it in
(I1) and acknowledges with a 4-byte write; with `reduce_tree=1` the lightest owner of every mesh row is the row's reducer,
folds the row's partials and forwards one to the requester. Four passes of fixes on the 4x4 (reducers deadlocking on a
conditional poll, pulls throttled by slots held until the GEMMs, 0.4 us poll iterations from register reads, a garbage
result from an uninitialised constant, and a runtime-macro defect: `remote_cid(h->flag - 1, ...)` expands without
parentheses into "flag minus one TCDM size", so every third-pass point hung). Fourth pass, all passing the reference check,
against the kept stack I1 + I8 + I2 (GB/s over the chip window):

| shape | I1 + I8 + I2 | partial pull | row reducers |
|---|---|---|---|
| base | 583.5 | 472.3 (−19.1 %) | 501.8 (−14.0 %) |
| query peak 6 | 447.0 | 398.2 (−10.9 %) | 396.5 (−11.3 %) |
| real iid | 555.7 | 487.2 (−12.3 %) | 488.6 (−12.1 %) |
| single requester | 240.2 | 177.7 (−26.0 %) | 167.0 (−30.5 %) |

Why (single-requester traces, records `step7_owner_pipeline/stage7_*_single_{partial-pull,reduce-tree}`): the owners' jobs
are unchanged, but every partial now costs a round trip on the requester's critical path (header lands, pull issued, 2 KiB
read, flag lands, fold, acknowledge): the first fold starts at 4.9 us instead of 2.9, the tail after the last owner's job
is 2.4 us instead of 0.7 (3.0 with the reducers, a second fold stage), the window 8.6 -> 11.7 -> 12.5 us. At 16 requesters
every cluster also serves as a receiver, and that polling competes with its own job stream. The mechanism's target, the
return wave of 46-64 partials converging on each requester through a congested mesh while the merge waits for the slowest
owner (the 8x8 series of step 6), does not exist on the 4x4 (15 partials of 2 KiB per query), so the 4x4 cannot show a
benefit; whether to spend one 8x8 point on it is the user's call (64 landing slots of 2 KiB plus the reducer state must fit
the 512 KiB TCDM: to check first). Not in the kept stack.

## Step 8: the channel imbalance of dataflow B (2026-11-24)

**Why and in which metric.** After step 7 the owner pipeline is clean on the 4x4 (channels at 85-87 % of their bandwidth while
active, gaps 1.3 % of the active spans); what is left over the window (64-71 %) is the imbalance between channels: the busiest
sets the window, the light ones finish early. The user's framing fixes the metric: the attention stage of a layer is a closed
batch, because the dense stages (projections, MLP) run batched across the sequences and the batch moves through the layers
together; the light channels' idle tails cannot be filled by a sequence's next query (it does not exist yet). Assumption of every
step-8 result: one synchronised batch per layer, no micro-batch overlap (85-87 % while active is the most overlap could recover).
Not modelled, stated once: the top-k selection and its index traffic, the projections, the MLP, the K/V append, the weights'
placement. Levers measured on the trace before any run (note KB `DISCUSSION_2026-11-24_step8-channel-balance.md`): hashing the
placement does nothing (sampling noise, 1.30 vs 1.29); finer striping cuts the uniform trace's 16-query skew from 1.29 to 1.12
(64-token blocks) and 1.07 (16); the job split for the heaviest owners (I6) is bounded by the hot channel's headroom; the
selection-side cap is a research direction; replication alone removes a hot channel's wall, at a capacity cost.

**Lever 1, the striping granularity (harness cfg `stripe_block`, the trace's 512-token LSA block by default; stage `step8_4x4`,
records `step8_balance/stage8_line_4x4-3D_MulticastQuery_convoy-uniform-synthetic_16req-striping-block.png`,
`stage8_heatmap_..._{uniform,convoy,peak6}_16req-stripe512-vs-stripe16.png`).** The context is cut into consecutive blocks of
`stripe_block` tokens, block b on channel b mod 16; a token's K and V rows stay together. The kept step-7 stack, 4x4, 16
requesters, GB/s over the chip window (busiest channel / mean rows; chip-level bandwidth used), all passing the reference check:

| trace | 512 tokens | 128 | 64 | 16 | 4 |
|---|---|---|---|---|---|
| convoy (real, queries share topics) | 313.7 (2.33; 34 %) | — | 488.3 (1.51; 53 %) | **634.6 (1.15; 69 %)** | — |
| uniform (real iid) | 586.1 (1.22; 64 %) | 632.9 (1.15; 69 %) | 630.2 (1.14; 68 %) | **670.0 (1.04; 73 %)** | 643.5 (1.02; 70 %) |
| synthetic base (hot share 0.25) | 664.4 (1.08; 72 %) | 575.7 (1.26) | 565.0 (1.28) | 633.9 (1.13; 69 %) | — |
| synthetic query peak 6 | 455.8 (1.56; 50 %) | 457.4 (1.57) | 513.7 (1.40) | 615.6 (1.15; 67 %) | — |

Reading. (1) On the real traces finer striping does what the trace predicted and more: uniform **+14 %** at 16-token blocks
(every channel at 70-76 % over the window instead of 52-78 %), convoy **2.0x** (313.7 -> 634.6: the hot topic segments that put
19.1k rows on cluster 10 and 1.7k on cluster 4 are spread to 5.3k-9.4k; chip-level use 34 -> 69 %). (2) The DRAM pays nothing
down to 16-token blocks (activations per row 0.62 -> 0.53; the runs a channel serves fall from 35 to 12 tokens, still several
pages); at 4-token blocks the activations per row more than double (1.31) and the rate drops 4 %: **the knee is between 16 and 4
tokens**. At 1-token blocks the run fails in the model (the gather engine's index stream must be 64-bit aligned: single-token runs
make odd-length index segments), which is beyond the useful range anyway. (3) The two synthetic shapes cannot be read as
"finer striping against hotness": the generator assigns rows to owners through the 512-token striping, so re-striping scrambles
its owner structure by construction: the base's 512 point is a lucky draw (skew 1.08 against the 1.2-1.3 expected for sixteen
footprints), its 128/64 points re-roll to 1.26-1.28, and query peak 6 dissolves. Lesson: with sixteen queries the per-channel
skew is a random variable with a spread of ~0.1; compare designs on the real traces or on several seeds. (4) What the 8x8 will
add: at 512-token blocks a query touches ~46 of 64 owners, at 16 all 64 with ~64 tokens each (one descriptor batch), so more
partials per query and more, smaller jobs per owner: the per-job costs trimmed in step 7 take part of the gain back there.
Decision pending: 16-token striping as the new default of the framework.

**Sensitivity analysis with one-parameter synthetic batches (2026-11-25, agreed with the user; generator
`sparse_attention_framework/synthetic_positions.py`, chart `step8_balance/stage8_line_4x4-8x8_synthetic_striping-sensitivity.png`,
plotter `plot_saf_step8_sensitivity.py`).** The old generator defines its factors per owner through the 512-token striping, so it
cannot test the striping. The new one takes the system view: the object is the batch of queries served together. Two facts from
the real traces shape it. (1) A query's 4096 tokens sit in ~80 groups of neighbouring positions (one topic each; 40 positions wide
in the median, 140 at the 90th percentile, 88-94 % of a group selected); this is a property of the selection algorithm and the
data, so it is not a knob: group widths come from the real trace's histogram. (2) Queries share whole groups, not single entries,
and how much they share is what distinguishes serving scenarios: the uniform trace's batch of 16 selects 94 % distinct entries
(max multiplicity 2), the convoy trace's 7 % (most entries picked by 9-16 queries). The one parameter is the popularity exponent
s of the groups: a pool of candidate groups (random places, real widths; 15k for a batch of 16, 30k for 64), popularities by a
Zipf law with exponent s, every query drawing groups with probability proportional to popularity until it holds 4096 tokens.
Every batch reports s's measurable face: the distinct fraction, the multiplicity histogram, the per-channel skew per block.
Calibration (16 queries, 16 channels): s = 0 reproduces the uniform trace (distinct 0.95 vs 0.94; skew 1.28 / 1.19 / 1.11 /
1.06 / 1.02 at 512 / 128 / 64 / 16 / 4-token blocks vs 1.29 / 1.13 / 1.12 / 1.07 / 1.03); the convoy trace's 512-block skew
(2.33) is met at s ≈ 1.2, its distinct fraction (0.07) is beyond the Zipf family (0.17 at s = 3: its queries are nearly
identical), so the sweep s = 0 .. 2.2 spans from independent queries to a sharing stronger than the convoy's at every block.
What the surface says: with independent queries (s = 0) 16-token blocks even out both meshes (4x4 ~1.05, 8x8 ~1.1); with
sharing, the 4x4 is even at 16 tokens for every s (the skew at 512 rises to 3.0 at s = 2.2, at 16 tokens it stays 1.1-1.15), the
8x8 is not: 16-token blocks leave 1.3-1.6 for s >= 1.1 and 4-token blocks bring every s to 1.1. The simulated striping points sit
on these curves (rate tracks 1/skew), so balance designs can be compared offline on the surface first and simulated at the corners.

**Default striping block = 16 tokens (user's decision, 2026-11-25).** `saf_sweep.py` sets `stripe_block` to 16 for every stage
defined from step 8 on and keeps 512 for the stages before it, so their records reproduce; the block sizes of the serving
systems were checked first (vLLM 16, TensorRT-LLM 32, SGLang 1, FlashMLA and NSA 64, Quest 16; KB step-8 note §5). The 8x8
run of the kept stack will measure 512, 16 and 4.

**Re-benchmark at the 16-token default (2026-11-25; stage `step8_rebench_4x4`; records
`step8_balance/stage8_{linkmap,heatmap,bar}_4x4-3D_both_uniform_16req-stripe16.png`).** 4x4, 16 requesters, uniform (real iid)
list, all passing the reference check; both dataflows on the `_wb` variant (A has no writes across the mesh):

| | 512-token striping | 16-token striping | gain |
|---|---|---|---|
| A, requester gathers | 369.9 GB/s, 90.7 us | 414.5 GB/s, 81.0 us | +12 % |
| B, owner computes, before step 7 | 536.7, 62.5 us | 579.7, 57.9 us | +8 % |
| B + kept stack (I1, I8, I2, I2b, I2c) | 586.1, 57.3 us | **670.0, 50.1 us** | +14 % |
| B / A (plain B; with the stack) | 1.45x; 1.58x | 1.40x; **1.62x** | |

Reading: the finer striping evens the rows per channel for both dataflows (busiest / mean 1.04 everywhere; chip-level use A
45 %, plain B 63 %, stack 73 %). A gains too, because its owners' channels are evened out, but its wall is unchanged: the
return traffic over the mesh (busiest link 27.5 GB/s, 2.49 B over the mesh per useful byte) and the requester's gather chain,
so B's advantage grows slightly. The step-7 stack is worth +16 % on top of plain B at this placement (579.7 -> 670.0), the
same as at 512 (536.7 -> 586.1 was +9 % before the pipeline fixes landed on the balanced placement; here the pipeline has
more to give once the channels are even).

**The 8x8 at 16 requesters (2026-11-25, stage `step8_8x8`, 512 KiB local memory: at 64 owners the kernel with the five step-7
changes needs 396 KiB, 12 KiB over the 384 KiB variant; records `step8_balance/stage8_heatmap_8x8-3D_MulticastQuery_{convoy,uniform}_16req-stripe*.png`).**
Dataflow B with the five changes, the real iid and convoy lists, 512 / 64 / 16-token striping, all six passing the reference
check. The iid point at 512 tokens first stalled after its window: a defect of the early take (a lone pending header taken
twice when several contexts were free, the owner then dropping one real job; impossible on the 4x4 where all headers land before
the first scan, common on the 8x8 where a requester's 64 headers trickle in over 2.6 us; fixed by marking taken headers, SDK
8b4dbaa, KB step-7 note) and passed on the rerun:

| 8x8, 16 requesters | block | GB/s | window | rows skew | chip-level | busiest channel | owners done at | requesters' last merge at | core-0 merge per requester |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 512 | **902.2** | 37.2 us | 1.85 | 24 % | 45 % | 36-75 % of the window | 79-100 % | 6.7 us |
| uniform | 64 | 810.3 | 41.4 us | 1.32 | 22 % | 29 % | 32-71 % of the window | 78-100 % | 7.9 us |
| uniform | 16 | 768.3 | 43.7 us | 1.21 | 21 % | 25 % | 44-68 % | 92-100 % | 9.0 us |
| convoy | 512 | 740.7 | 45.3 us | 2.43 | 28 % | 68 % | 0-81 % | 62-100 % | 6.2 us |
| convoy | 64 | 785.5 | 42.7 us | 2.82 | 24 % | 66 % | 0-75 % | 60-100 % | 7.9 us |
| convoy | 16 | 731.1 | 45.9 us | 1.93 | 20 % | 38 % | 38-69 % | 83-100 % | 9.0 us |

Reading. (0) On this under-loaded 8x8 the coarse striping wins: the uniform list is fastest at 512 tokens (902 GB/s against
810 and 768), because a query then touches 46 owners instead of 64 and the requester merges 46 partials instead of 64 (6.7 us
against 9.0); the opposite of the 4x4, where the channels were the wall and the finer cut paid +14 %. The best striping depends
on which side is the wall. (1) With 16 queries on 64 channels the 8x8 is far from saturated: the chip uses 20-28 % of its channel bandwidth,
the owners finish between a third and three quarters of the window, and the window is closed by the requesters: their
core 0 spends 6.2-9.0 us merging their own query's partials (46 partials per query at 512-token blocks, 64 at 16), and the
last merges run to the end. The channel balance, which the heatmaps show improving as predicted (convoy's busiest channel
68 -> 38 % of its bandwidth, rows skew 2.43 -> 1.93; the uniform list 1.32 -> 1.21), therefore does not reach the rate here;
what reaches it is the number of partials per query, which finer striping raises (46 -> 64 owners per query) and which costs
the requester 0.15 us of core-0 time each: the rate falls 5 % from 64- to 16-token blocks on both lists. (2) This is the
regime the step-7 trace predicted for the 8x8: the requester role on core 0 is the wall once a query has 64 partials. The
remedy is on the merge side: fold the partials on the eight idle softmax cores in parallel (64 folds over 8 cores, ~1.2 us
instead of 9 us on core 0), or a tree of partial merges; take-first only keeps the folds from blocking the owner role, it
does not shorten them. (3) The balance question of the 8x8 needs the loaded chip, 64 requesters (one query per cluster), where
the channels are the wall (the step-6 series ran there): the same three blocks at 64 requesters are the next measurement, with
the merge-side fix before it so that the two effects are not confounded.

**The 8x8 at 32 and 64 requesters (2026-11-25 evening, stages `step8_8x8_r32`, `step8_8x8_r64`, traces `step8_trace_8x8`; chart
`step8_balance/stage8_line_8x8-3D_MulticastQuery_uniform-convoy_16-32-64req-striping.png`; heatmaps
`stage8_heatmap_8x8-3D_MulticastQuery_{uniform,convoy}_{32,64}req-stripe512-64-16.png`).** Same kernel and settings as the
16-requester series, twelve more points, all passing the reference check. Columns as above; "jobs per owner" is the number of
(query, owner) pairs one owner serves, averaged over the 64 owners (owners per query x requesters / 64).

| 8x8, 32 requesters | block | GB/s | window | jobs per owner | rows skew | chip-level | busiest channel | owners done at | requesters' last merge at | core-0 merge per requester |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 512 | **1173.2** | 57.2 us | 23 | 1.55 | 32 % | 50 % | 43-90 % of the window | 76-100 % | 6.7 us |
| uniform | 64 | 1070.8 | 62.7 us | 32 | 1.37 | 29 % | 40 % | 43-83 % | 80-100 % | 8.1 us |
| uniform | 16 | 1021.6 | 65.7 us | 32 | 1.28 | 28 % | 36 % | 59-85 % | 88-100 % | 9.1 us |
| convoy | 512 | 856.4 | 78.4 us | 23 | 2.54 | 27 % | 67 % | 0-89 % | 52-100 % | 6.3 us |
| convoy | 64 | 905.6 | 74.1 us | 32 | 2.26 | 25 % | 56 % | 9-90 % | 61-100 % | 8.1 us |
| convoy | 16 | **981.1** | 68.4 us | 32 | 1.51 | 27 % | 40 % | 51-86 % | 79-100 % | 9.1 us |

| 8x8, 64 requesters | block | GB/s | window | jobs per owner | rows skew | chip-level | busiest channel | owners done at | requesters' last merge at | core-0 merge per requester |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 512 | **1414.5** | 94.9 us | 46 | 1.33 | 38 % | 51 % | 64-92 % of the window | 65-100 % | 6.7 us |
| uniform | 64 | 1241.8 | 108.1 us | 64 | 1.23 | 34 % | 41 % | 70-94 % | 78-100 % | 8.1 us |
| uniform | 16 | 1241.3 | 108.1 us | 64 | 1.11 | 34 % | 37 % | 79-94 % | 90-100 % | 9.2 us |
| convoy | 512 | 656.9 | 204.3 us | 46 | 3.77 | 19 % | 72 % | 1-93 % | 12-100 % | 6.6 us |
| convoy | 64 | 1021.7 | 131.4 us | 64 | 2.28 | 28 % | 63 % | 12-99 % | 47-100 % | 7.7 us |
| convoy | 16 | **1138.5** | 117.9 us | 64 | 1.65 | 31 % | 51 % | 65-96 % | 78-100 % | 9.1 us |

Traces with the kernel's stage markers at 16-token blocks (Perfetto JSON, a Gantt of the busiest cluster and the chip, and the
per-cluster table of `perfetto_stages.py`): `step8_balance/stage8_{trace,gantt,table}_8x8-3D_MulticastQuery_{uniform,convoy}_{32,64}req-markers-stripe16.*`,
next to the convoy 16-requester one (`..._convoy_16req-markers-stripe16.*`). Their rates (convoy 16 req 696.1, uniform 32 req
1025.5, convoy 32 req 981.4, uniform 64 req 1220.2, convoy 64 req 1118.9 GB/s) are 1-2 % under the unmarked points, the cost of the markers.

Reading. (1) The rate grows with the load (uniform at 512 tokens: 902 -> 1173 -> 1415 GB/s from 16 to 64 requesters) but the
chip never passes 38 % of its channel bandwidth, even at one query per cluster, and the busiest channel of the uniform list sits
at 37-51 %. At 64 requesters neither the channels nor the requesters' merges close the window: the owners finish at 64-94 % of it
and the last merges take the final 6-10 %. (2) What paces the owners is the control core's work per job. In the uniform
64-requester trace (cluster 26, job 30, 990 us after the start) a job holds 64-68 tokens (4096 tokens of a query over 64
owners), served as two batches (64 rows and the remainder). From the job's start, core 0 spends 1.0 us until the last of the
job's commands is enqueued: it waits for the context's previous partial to be issued and for the position list and the query
vector to land, zeroes the running maxima, sums and output, enqueues the query transpose, and then, per batch, issues the K
gather and the V gather, enqueues the front matrix command, the V transpose and the back matrix command, and publishes the
batch to the softmax cores (about 14 commands, each a handful of register writes over the narrow interconnect). It then spends
0.1 us issuing the partial, 0.02 us on the arrival ticket and, in its requester role, 0.15 us per fold (64 folds per window):
about 1.3 us of marked core-0 work per job, against 0.6 us of channel time for the job's rows (32 KiB at 57.6 GB/s; the K and V
gather slices measure 0.34 and 0.27 us) and 0.35 us of RedMule time. The owners therefore serve their jobs one after the other
(1.1-1.3 jobs open at once, averaged over the owners, in all three traces) at a median job span of 1.65 us (uniform) and 1.49 us
(convoy): 64 jobs x 1.7 us is the 108 us window. The scoreboard waits are negligible (0.06 us per job): core 0 is not waiting
for the engines, the engines are waiting for core 0. On the 4x4 the same per-job work hides under the job's channel time, since a
job there holds 256 tokens (2.3 us of rows); the 8x8 jobs are four times smaller. (3) The block size therefore trades channel
balance against the number of jobs. The uniform list is even enough at 512 tokens (skew 1.33, busiest channel 51 %) and is fastest
with 46 jobs per owner (1415 GB/s); with 64 jobs per owner it loses 12 % whether the blocks hold 64 or 16 tokens (1242 and 1241:
same job count, same rate, although 16-token blocks even the channels further, 41 -> 37 %). The convoy list at 512 tokens is
crippled by its imbalance (skew 3.77, busiest channel 72 %, a 204 us window in which the owners finish anywhere between 1 and 93 %)
and gains 1.73x from 16-token blocks (1139 GB/s), 1.15x at 32 requesters (856 -> 981). (4) Against the step-6 B baseline at 64
requesters (one header per burst, 512-token blocks, none of the step-7 changes): uniform 1230 -> 1415 GB/s (+15 %, the five
changes), convoy 593 -> 1139 GB/s (1.92x: 657 from the five changes, 1139 with 16-token blocks). (5) For the 16-token default:
right for the convoy list at every load, 12-15 % dear for the uniform list on the 8x8 (nothing on the 4x4). The cost is the
per-job fixed work of core 0, not the striping itself, so the next lever is that work: (a) one batch per job instead of two
(a 64-68-row job is issued as 64 + 4 rows, and the 4-row batch costs as many commands as the 64-row one), (b) the requester
sends the query already transposed (one transpose per query instead of one per (query, owner) job: 64 enqueues and 64 x 0.14 us
of transpose-engine time per query), (c) a job description prepared by the requester and placed into the owner's queues by its
DMA engine instead of core 0 (the doorbell idea of step 7), (d) the job set-up on an idle softmax core. The merge-side fix
(parallel folds) stays needed for the under-loaded regime (16 requesters), where the requesters' tail is the wall; at 64
requesters it would shorten the last 6-10 % of the window only.

**What core 0 does per job, step by step (2026-11-26, stage `step8_trace_fine`, kernel cfg `trace_stages=2`: the fine control-core
markers; records `step8_balance/stage8_{trace,gantt,table}_8x8-3D_MulticastQuery_uniform_64req-markers-fine-stripe16.*` and
`..._4x4-3D_MulticastQuery_uniform_16req-markers-fine-stripe16.*`; the step tables `..._core0-steps.txt` from
`experiments/common/trace_core0_steps.py`, which also lists one job's events on every track: `--cluster 26 --job 30`).** The
user's question: what the control core does, why, and how long each step takes. The 8x8 point is the uniform list at 64
requesters with 16-token blocks (1203 GB/s with the fine markers, 1241 without); a job there holds 64 tokens on average (1.45
batches of up to 64 rows). Time per job on core 0, averaged over the 4080 jobs of the 64 owners (1 GHz, so 1 ns = 1 cycle):

| role | step | what core 0 does | 8x8, per job | 4x4, per job (4.5 batches) |
|---|---|---|---|---|
| owner, take | pull list, pull Q | scan the mailbox for a header, copy it, start the two DMAs that fetch the job's position list and the query vector (2 KiB) from the requester | 0.03 us | 0.03 us |
| owner, open | reset context | wait until the context's previous partial has been issued and the list and query have landed, free the mailbox slot, zero the running max, sum and the 2 KiB output with the vector unit | 0.12 us | 0.12 us |
| owner, open | enqueue Q^T | put the transpose of the query on the transpose engine (10 register writes) | 0.04 us | 0.03 us |
| owner, open | before the first batch | loop set-up, the first batch's addresses and start conditions (unmarked) | 0.13 us | 0.13 us |
| owner, open, per batch | issue K rows, issue V rows | write the two gather descriptors (the batch's row list, the landing slot, the condition "slot free") | 0.05 us x 1.45 | 0.05 us x 4.5 |
| owner, open, per batch | enqueue K.Q^T, V^T, V^T.P^T | the front matrix command (13 register writes), the transpose of the V rows (10), the back matrix command (13), each with its start conditions on the scoreboard counters | 0.12 us x 1.45 | 0.12 us x 4.5 |
| owner, open, per batch | publish batch | the batch-table entry for the softmax cores, bump their counter | 0.01 us x 1.45 | 0.01 us x 4.5 |
| owner, open, per batch | between the commands | addresses and conditions of the next command, loop control (unmarked) | 0.11 us x 1.45 | 0.10 us x 4.5 |
| owner, return | issue partial, ticket | once the job's last back GEMM is done: start the two DMAs that send the 2 KiB partial and its head to the requester, fetch a ticket from the requester's arrival counter (an atomic add over the sync bus), write the owner id into its ring | 0.12 us | 0.12 us |
| owner | scoreboard waits | blocked on a counter (the list and query not landed, the previous partial not out) | 0.07 us | 0.25 us |
| requester | fold | fold one arrived partial into the query's running result: vector ops on m and l, two 128x8x8 matrix commands | 0.15 us | 0.15 us |
| requester | send, final merge | the query's 64 headers (3.2 us once per query), the final merge | 0.05 us | 0.14 us |
| | **total on core 0** | | **~1.45 us** of a 1.4-1.55 us job pitch (median start-to-start 1.37 us, mean 1.55) | ~3.3 us of a 2.5 us pitch (the open of one job overlaps the previous job's rows) |

The engines in the same job (8x8, cluster 26, job 30): gather engine K rows 0.67 us and V rows 0.33 us (64 rows each, 16 KiB, the
first including its queue wait), RedMule 0.49 us (four matrix commands, two of them for the 4-row second batch), transpose engine
0.47 us (Q^T and two V^T), the cluster-to-cluster engine ~0.3 us for the return. So core 0 is busy about 1.45 us per job and
every engine under 0.7 us: the owner is paced by its control core, as the coarse trace said; the fine trace says by what. Two
thirds of core 0's job time is the open (0.89 us), of which 0.42 us is the per-batch command stream (0.29 us per batch: 2 gather
descriptors, 3 engine commands, 1 table entry, and the arithmetic between them) and 0.47 us is per job (reset, Q^T, loop set-up,
the scan). On the 4x4 the per-batch cost is the same (0.28 us per batch) but a job has 4.5 batches of rows worth 2.3 us of
channel time, so the control core hides under the rows; on the 8x8 a job has 1.45 batches worth 0.6 us, and does not.

What can go, and how far each goes (per job, 8x8; the user's decision): in software, (a) one batch per job (batches of up to 128
rows: a 64-68-row job is issued once instead of as 64 + 4 rows) -0.13 us; (b) the first back GEMM of a job writing the output
instead of accumulating into zeros (the enqueue already carries a from-zero flag, used by the front GEMM) removes the 2 KiB zeroing:
-0.10 us; (c) the requester sending the query already transposed (one transpose per query instead of one per job) -0.04 us on core 0
and 0.14 us on the transpose engine; (d) the fold of the requester role on one of the softmax cores -0.15 us; (e) the arithmetic
between the commands precomputed (the conditions are counter thresholds known at take time) perhaps -0.15 us. Together about
-0.55 us of 1.45, which brings core 0 to ~0.9 us per job: still the pacing resource (the channel's share of a job is 0.6 us), but
the chip's rate would follow (window ~108 -> ~70 us at 64 requesters). The rest only goes by taking the job issue off core 0, which
is the producer-consumer form the user asked about: (f) a second control core for the owner role (core 0 keeps the requester
role; or two owner cores issuing alternate jobs, which needs the engine queues' in-order conditions allocated atomically), or
(g) a job sequencer in hardware: the requester's header already is a complete job description (list address, token count, query
address, result slot); a unit that expands it into the per-batch gathers, matrix commands, transposes and table entries, with the
scoreboard conditions it already uses, leaves core 0 the return and the fold (~0.3 us per job) and makes the engines, at 0.5-0.7 us
per job each, the next wall: up to ~2x on this point (window ~108 -> ~55 us, the chip at ~70 % of its channel bandwidth).

**The software changes to core 0's per-job work (user's go-ahead 2026-11-26; plan KB step-8 note §10; 4x4 stages
`step8_core0_4x4`, `step8_core0_4x4_batch`, `step8_core0_4x4_merge`; the 8x8 comparison `step8_core0_8x8`).** Each change is a
kernel cfg flag, off by default; the 4x4 points are 16 requesters, 16-token blocks, uniform and convoy, against the five step-7
changes, all passing the reference check.

Set 1, three changes local to core 0: `back_from_zero` (a job's first back GEMM writes the output instead of accumulating into
zeros, using the from-zero flag the front GEMM already uses; the open no longer zeroes the 2 KiB output and the softmax cores skip
the rescale on a job's first batch), `qt_from_requester` (the requester transposes its query once on the transpose engine, 0.14 us,
and the header points to Q^T; the owner pulls Q^T straight into its context and skips the transpose enqueue and its condition),
`cheap_take` (the take no longer reads the DMA and transpose counters: a context is free once its previous job's partial has
been issued, which the return flush records in TCDM; the landing slot is a running index instead of a modulo per batch).
Set 2, `batch 192` (96-row batches, so a 64-token job is one batch; the landing slots and the S^T, P^T, V^T buffers grow by 81 KiB
on the 4x4 with its four slots, hence the 512 KiB variant for the 4x4 from here, with set 1 rerun on it as the reference).
Set 3, `merge_core`: Spatz core 8 leaves the softmax (seven cores remain, which puts the softmax on the one-head-per-pass path)
and becomes the merge core: it folds the arrived partials of the queries in flight from the pending list (the arrival ring and its
ticket are dropped) with the RedMule, and it watches the owner's jobs for completion (one RedMule count read per few visits), issues
the finished job's partial return on the second DMA engine and marks the context free for the take. Two cores now enqueue on the
RedMule and issue on engine 2, so a ticket lock in the cluster's sync memory guards them: core 0 takes it once per open burst, once
per take (the two pulls), once per header burst and once per final merge; the merge core per fold and per return. A first version
had core 0 issue the return at the open as a transfer conditioned on the job's last back GEMM; it was correct but 4-6 % slower on
the 4x4 (uniform 636, convoy 584 GB/s): the conditioned transfer holds the engine's in-order queue, and the pulls of later jobs
behind it, until the job ends, which the kernel's own comment had predicted. The merge core issuing the return itself has no such
hold. The lock took four tries, all correct on the 4x4 and only the last one fit for the 8x8: (1) a ticket lock entirely in the
chip's sync memory (the atomic add for the ticket and the spin on the serving counter): the 64 clusters of the 8x8 then poll one
shared memory, which serves them in cluster order, and the owners finish 82-245 us apart (542 GB/s at 64 requesters); (2) the
ticket still taken in the sync memory, the serving counter spun on in the cluster's own memory: the spin is gone but the four
atomic adds per job and cluster still queue at the one memory (owners done 77-153 us apart, 861 GB/s uniform, 822 convoy, the fine
trace showing core 0 idle-polling 0.67 us per job for contexts the merge core frees late); (3) Peterson's two-party lock with a
fence instruction hung (the fence, presumably untrapped); (4) the kept form, kernel cfg `mc_lock=1`: the ticket by an atomic add
on a word in the cluster's own memory, the spin on a local serving counter, nothing remote (4x4: 669.6 GB/s; Peterson without
the fence, `mc_lock=2`, 671.4, both passing). Lesson: on this chip a lock may touch nothing outside the cluster.

| 4x4, 16 requesters, 16-token blocks | uniform | convoy | core 0 per job (uniform, fine markers) |
|---|---|---|---|
| five step-7 changes (reference, 384 KiB variant) | 670.0 | 634.6 | open 1.98 us (4.5 batches), fold 0.15, return 0.12, reset 0.12, Q^T 0.03 |
| + set 1 (384 KiB variant) | 677.6 | 618.2 | reset 0.03, no Q^T enqueue; the rest unchanged |
| + set 1 (512 KiB variant, the reference for sets 2 and 3) | 668.6 | 623.8 | |
| + set 2, 96-row batches | 676.5 | 608.1 | open 2.0 us with 3.1 batches; the open's scoreboard waits grow 0.25 -> 0.77 us |
| + set 3, the merge core | 668.3 | 616.3 | no fold, no return, no ticket on core 0; its open waits 1.07 us on the scoreboard |

The 4x4 is channel-paced (a job holds 256 tokens, 2.3 us of rows), so the changes move its rate only within the run-to-run
band; what they do to core 0 shows in the fine traces (`step8_balance/stage8_table_4x4-3D_MulticastQuery_uniform_16req-markers-fine-{no-zeroing-qt-sent-cheap-take,batch96,merge-core}-stripe16-core0-steps.txt`):
with all three sets core 0's job pitch is 1.85 us for a 2.3 us job, so it now waits for the engines (1.06 us of scoreboard
waits per job) instead of the engines waiting for it. The 8x8 at 64 requesters, where core 0 was the wall, is the test.

**The 8x8 at 64 requesters, sets 1 and 2 (stages `step8_core0_8x8_diag`, `step8_core0_8x8`; records
`step8_balance/stage8_{trace,gantt,table}_8x8-3D_MulticastQuery_uniform_64req-markers-fine-batch96-stripe16.*`).** Uniform
list, 16-token blocks; the marked points carry the coarse markers (1-2 % under the unmarked rate), the fine point the fine ones.

| 8x8, uniform, 16-token blocks | 16 requesters, marked | 64 requesters, marked | 64 requesters, unmarked | core 0 per job at 64 req (fine markers) |
|---|---|---|---|---|
| five step-7 changes (reference) | 768.3 (unmarked) | 1220.2 | 1241.3 | open 0.89 us (1.45 batches), reset 0.12, Q^T 0.04, fold 0.15, return 0.12; pitch 1.37 us, window 108 us |
| + set 1 | 776.7 | 1270.7 | | |
| + set 2, 96-row batches | 788.5 | 1355.8 | **1351.6** (+8.9 %) | open 0.70 us (1.11 batches), reset 0.04, no Q^T, fold 0.15, return 0.10; pitch 1.23 us, window 100.5 us |

Core 0's time per job falls from ~1.45 to ~1.2 us (the open from 0.89 to 0.70 us: 0.08 us from the zeroing, 0.04 from the
transpose, 0.1 from the second batch; the take's counter reads were not measurable on the 8x8 either), the job pitch from 1.37
to 1.23 us, and the chip's rate rises 9 %. Core 0 is still the pacing resource (inside a marked step 70 % of the window, the
channels at ~37 %): the fold and the return, 0.25 us per job, are what set 3 takes off it.

A watchdog lesson on the way (2026-11-26 11:40-12:20): an unmarked 8x8 run writes no trace line during its window, so the
trace-line watchdog raised a false stall and three healthy runs were killed; the watchdog now takes the newest file in the run
directory (the DRAM recorder databases keep growing) as liveness. And two stages must not build at the same time: they share
the generated kernel header, and a point compiled against another point's header fails the preload layout check (seen once).

**The 8x8 at 64 requesters, set 3 (the merge core; records
`step8_balance/stage8_{trace,gantt,table}_8x8-3D_MulticastQuery_uniform_64req-markers-fine-merge-core-stripe16.*`, the step tables
`..._merge-core-stripe16-core0-steps.txt` and, for the rejected form, `..._merge-core-pending-list-stripe16-core0-steps.txt`).**
The merge core needed two more rounds on the 8x8 after the lock. Its first form folded from the pending list (a scan of the
unfolded partials' flags on every visit): 852 GB/s uniform, 823 convoy, the owners done in cluster order 77-153 us apart. The
fine trace showed why: on cluster 40 the merge core returned each finished job 7-9 us after its last back GEMM, one return every
2.7 us, and the owner's next take waited for it (take 0.10 us ahead of its open instead of 1.5 us). The scan's cost grows with the
unfolded partials, up to 64 flag reads per visit, each a few dozen cycles with nine cores fetching from the cluster's one
instruction memory, so the completion watch ran slowest on the clusters whose partials arrive last (every owner serves the
requesters in slot order, so requester k's partials arrive at a time proportional to k). The kept form folds from the arrival
ring again (the merge core's return takes the ticket and writes the owner id into the requester's ring; the requester's merge core
reads one word per visit) and watches completions on every visit:

| 8x8, 64 requesters, 16-token blocks | uniform | convoy | window | chip-level channel use | core 0 per job (uniform, fine markers) |
|---|---|---|---|---|---|
| five step-7 changes (reference) | 1241.3 | 1138.5 | 108 / 118 us | 34 / 31 % | ~1.45 us: open 0.89, fold 0.15, return 0.12, reset 0.12, Q^T 0.04; pitch 1.37 us |
| + sets 1 and 2 | 1351.6 (+8.9 %) | (not run) | 99 us | 37 % | ~1.2 us: open 0.70, fold 0.15, return 0.10; pitch 1.23 us |
| + set 3, merge core, pending list | 852.0 | 823.0 | 158 / 163 us | 23 / 22 % | open 0.78, idle polling 0.67 (contexts freed late); pitch 1.67 us |
| + set 3, merge core, arrival ring, polling | 1600.7 (+29 %) | 1372.4 (+20.5 %) | 84 / 98 us | 43 / 37 % | ~1.1 us: open 0.81, no fold, no return, no ticket; pitch 0.93 us (median), 1.19 (mean) |
| + set 3, merge core, arrival ring, sleeping between job completions (**kept**, `mc_sleep=1`) | **1605.8 (+29 %)** | **1393.1 (+22 %)** | 84 / 96 us | | open 0.79, idle polling 0.12; pitch 0.95 us (median) |

Sleeping instead of polling (the merge core waits on the scoreboard for the next job's last back GEMM and folds between
wake-ups) changes nothing measurable (+0.3 / +1.5 %), so the instruction-fetch load of a spinning core is not what hurt; it is
kept as the quieter form. With the ring form the partial return follows the job's last back GEMM by 0.06-0.08 us on every cluster, a job is taken 1.5-1.8 us
before its open again, core 0 is inside a marked step 74 % of the window (its open grew 0.70 -> 0.81 us: the lock and the shared
instruction memory), the merge core spends 64 x 0.20 us folding and 64 x 0.15 us returning (26 % of the window), the gather
engine is busy 55-60 % and the RedMule 30-32 % (46-52 and 25 % before). Core 0 is still the pacing resource at 1.19 us per job,
and the chip reads at 43 % of its channel bandwidth. The three sets together: uniform 1241 -> 1601 GB/s, convoy 1139 -> 1372, on
the point where core 0 was the wall; against the step-6 baseline at 64 requesters (one header per burst, 512-token blocks) the
uniform list stands at 1230 -> 1601 (1.30x) and the convoy list at 593 -> 1372 (2.31x).

**Owner groups (the user's idea, 2026-11-26 17:30; KB step-8 note §15-16; harness knob `owner_group` 2 or 4; stages
`step8_group_4x4`, `step8_group_8x8`; records `step8_balance/stage8_{trace,gantt,table}_8x8-3D_MulticastQuery_uniform_64req-markers-fine-owner-{pairs,quads}-stripe16.*`).**
G adjacent clusters form a group (pairs: ids 2k and 2k+1; quads: the 2x2 blocks); member m of a group serves the requesters
with id mod G = m, and its job for a query holds the query's tokens on all G channels of the group, the partner channels' rows
crossing one or two mesh hops. The placement, and so the channel balance, is unchanged; a job is G times longer; jobs per owner,
headers per query and partials to fold are divided by G; each owner's rows are the sum over G channels, which also evens the
owners (convoy: rows per owner max/mean 1.65 -> 1.56 pairs -> 1.43 quads). Software only: the gather engine's 32-bit indices
cover the whole 3D region, and the job segmentation is the harness's (`exp2.py`). All six 8x8 points and both 4x4 points pass
the reference check. The 4x4 (16 requesters, gather-bound) loses ~10 % with pairs (uniform 674.8 -> 606.9, convoy 614.4 ->
557.5): half of each job's rows now come over the mesh and the channels are used less well while active (84 -> 74 %).

| 8x8, 64 requesters, 16-token blocks, all three core-0 sets | uniform | window | chip-level | busiest channel | convoy | window | mesh bytes per useful byte |
|---|---|---|---|---|---|---|---|
| no groups (every owner serves every requester) | 1605.8 | 83.6 us | 44 % | 48 % | 1393.1 | 96.3 us | 0.41 |
| owner pairs | **1841.8 (+14.7 %)** | 72.9 us | 50 % | 55 % | **1471.2 (+5.6 %)** | 91.2 us | 0.74 |
| owner quads | 1844.0 (+14.8 %) | 72.8 us | 50 % | 55 % | 1463.2 (+5.0 %) | 91.7 us | 1.16 |

What the fine traces say (uniform): with pairs a job holds 128 tokens (1.8 batches of 96), 32 jobs per owner at a pitch of
1.3-1.4 us; core 0's open is 1.5 us per job but it now waits 0.7 us per job on the scoreboard for the engines, i.e. it has
stopped pacing; the gather engine is busy 68-70 % of the window (55-60 % before) with its slices running at 42-45 GB/s (88-96
rows each), the second DMA engine 70-75 %, the RedMule 30 %. With quads (256-token jobs, 3 batches, 16 jobs per owner at 3.2 us)
core 0 waits 2.0 us per job and the gather engine is busy 79-86 %: the owner's gather engine is the new wall, and it runs below
the channel's peak because three quarters of its rows come over the mesh with 1.4 us average access latency against 0.4 us local
(the engine's outstanding requests cap its throughput at a longer round trip), so quads bring nothing beyond pairs and triple the
mesh bytes. The channels themselves are at 50 % (busiest 55 %). For the convoy list the gain is smaller because its slowest owners
(the groups holding the hot channels) still set the window: owners done at 37-90 % of it with pairs.

Reading. The idea does what it was meant to do: the owner's fixed cost per job is amortised over two to four times the rows,
core 0 is no longer the pacing resource, and the uniform list gains 15 % on top of the core-0 changes (1241 -> 1842 GB/s since
the start of step 8 on this point, 1.48x; convoy 1139 -> 1471, 1.29x). Pairs are the form to keep: quads give the same rate for
three times the mesh traffic. The next wall is the gather engine's throughput on remote rows (a hardware parameter, the
outstanding bursts per engine, or the second gather queue for the remote half), and for the convoy list the per-owner imbalance
(1.56), which lever 2, the job split, or hot-block duplication would address.

**Why a remote row looked 0.5-1 us slower (user's question 2026-11-27; stages `step8_group_8x8_single`, `step8_group_8x8_ni128`;
tools `latency_by_owner.py` (per-row latency by hop distance from the engine's slot trace) and `experiments/common/dram_channel_latency.py`
(per-transaction latency inside the channel from the DRAM recorder databases, to run before the by-products are cleaned)).**
The hop is nearly free and the channel has no serving priority; the latency is a queue on the requesting side.

| 8x8 uniform, 16-token blocks | rows at 0 hops | 1 hop | 2 hops | inside the channel (median) | rows in flight per cluster | rate |
|---|---|---|---|---|---|---|
| 1 requester, no groups | 291 ns | | | 38 ns | 12 | |
| 1 requester, pairs | 376 | 380 | | 37 | 24 | |
| 1 requester, quads | 491 | 530 | 556 | | 21 | |
| 64 requesters, no groups | 408 | | | 42 | 43 | 1587 (rerun; 1606 first) |
| 64 requesters, pairs | 941 | 952 | | 39 | 117 | 1842 |
| 64 requesters, pairs, 128 outstanding per interface | 879 | 898 | | 46 (p90 80) | 108 | 1723 |
| 64 requesters, no groups, 128 outstanding | 355 | | | | | 1590 |

Reading. (1) The DRAM answers in ~40 ns; a row's 290 ns without load is the path through the model (the gather engine treats the
3D window as external, so every row, local or remote, leaves through the tile's network interface, crosses the mesh router (a
local access is a one-hop loopback through its own router), enters the owning tile's interface and reaches the channel through the
cluster's wide arbiter). One hop adds 4-11 ns, two hops ~30 ns, in the single-requester runs and under full load alike (941 at 0
hops against 952 at 1 hop in the pairs run). (2) Under load the per-row latency is the in-flight rows divided by the engine's
throughput (Little's law): 43 rows at 25 GB/s = 0.44 us without groups, 117 rows at 29 GB/s = 1.0 us with pairs, because the
engine issues two to four times longer descriptors while its throughput while busy stays ~43 GB/s; the channel's queue (13) and its
latency are unchanged. (3) The interface's cap of 64 outstanding bursts is not the engine's ceiling: with 128 the per-row latency
falls a little (947 -> 889 ns), the channel queues deepen (13 -> 22-26) and the rate does not rise (pairs 1842 -> 1723, no
groups 1587 -> 1590): more rows in flight only buy more disorder in the reorder buffer (hold 90 -> 138 ns) and a busier
DRAM scheduler (in-channel p90 48 -> 80 ns). The hottest mesh link carries 19 GB/s of 64 with pairs: the links are not it either.
(4) What caps the gather engine at ~43 GB/s while busy on the loaded chip (it reached ~55 GB/s alone) is therefore on the engine
or landing side: the DMA engine's per-row cost and the TCDM bank traffic it shares with the RedMule, the transposer and the
softmax cores. That is the next thing to measure if the gather engine is to be the lever; it is a hardware question, not a
dataflow one. The owner-pairs result stands as measured.

What the 43 GB/s is, and the locality cost of two streams per channel (user's questions, 2026-11-27 11:30). The 43 GB/s is the
gather engine's delivery rate while active (bytes landed per owner over its gather track's busy time; the per-descriptor slices
run at 42-45), not a channel figure: a channel gives 24.7 GB/s averaged over the window without groups and 28.7 with pairs (43 ->
50 % of its 57.6 GB/s bus peak; 54 -> 61 % while active). The user's locality hypothesis holds and is measurable: DRAM row
activations per gathered entry 0.486 (no groups) -> 0.552 (pairs, +14 %) -> 0.649 (quads, +34 %) on the uniform list, because a
channel now sees two owners' jobs for different queries interleaved instead of one job's neighbouring tokens in position order;
with 128 outstanding per interface the controller reorders more and the activations fall back to 0.509. Cross-checks: on the 4x4,
where the channels are the wall, pairs raise the activations 0.575 -> 0.649 (+13 %) and the rate falls 10 %; on the convoy list,
whose selections are long runs already, they do not rise (0.335 -> 0.321) and pairs still gain. On the 8x8 the channels sit at
50 %, so the extra activations are not yet what caps the rate, but they eat margin and grow with the group size: a second
reason to keep pairs. Untested software remedies if the locality is wanted back: 32-token blocks with pairs (longer runs per
channel while the per-owner balance still averages over two channels), or the two owners of a pair taking turns on each channel.

**The pairs loss debugged on the 4x4 (user's request 2026-11-27 12:00; stage `step8_group_4x4_debug`; tool
`experiments/common/row_path_split.py`, which matches every row of the engine's slot trace with its transaction in the DRAM
recorder and splits its life in three: the request's way to the channel, inside the channel, the data's way back).** First the
engines: on the 4x4 an engine keeps 6 descriptors in flight and streams each 96-row descriptor at 53 GB/s; on the 8x8 with pairs
it keeps 3.3 in flight, is busy 87 % of its span and streams at 43 GB/s, with quads 9.5 in flight, 98 % busy, 37 GB/s: the
engines are not starved of work with groups, they get their rows back more slowly. Where, per row (medians; the 90th percentile in
brackets), 4x4 uniform at 16 requesters:

| 4x4, baseline kernel | hops | engine -> channel | inside the channel | channel -> engine | rate | activations per entry | rows skew |
|---|---|---|---|---|---|---|---|
| no groups, 16-token blocks | 0 | 1145 [1248] | 43 [54] | 39 [168] | 674.8 | 0.575 | |
| pairs, 16-token blocks | 0 / 1 | 1075 / 1073 | 41 / 40 | **232 / 233** [449] | 606.9 | 0.649 | 1.07 |
| pairs, 32-token blocks | 0 / 1 | 1125 / 1121 | 40 / 40 | 173 / 179 | 583.9 | 0.635 | 1.04 |
| pairs, 64-token blocks | 0 / 1 | 1261 / 1269 | 41 / 41 | 138 / 140 | 530.3 | 0.698 | 1.14 |

Reading. The request's way to the channel (about 1.1 us on the loaded 4x4: the engine's 256 slots queue behind the tile's
interface, as on the 8x8) and the channel itself (40 ns) are the same with and without pairs, and local and remote rows are
identical to the nanosecond at every stage: the hop costs nothing. What pairs change is the data's way back from the channel into
the engine, 39 -> 232 ns per row, equally for local and remote rows: each engine now receives two response streams, its own
channel's through the loopback and the partner's over the link, merged into its one inbound port, and the reorder buffer holds the
interleaved rows 90 ns longer. On the 4x4 the channels are the wall, so this return-path queue (and the +13 % activations of two
interleaved streams at the controller) costs the 10 %. Coarser blocks do not buy the locality back: 32- and 64-token blocks leave
the activations at 0.635 / 0.698 (a selected group of neighbouring tokens already spans several DRAM rows at 16-token blocks,
so longer blocks add no row hits) and cost balance (skew 1.04 / 1.14) and rate (584 / 530). Two hardware-side probes follow
(stage `step8_group_4x4_noc`): out-of-order retirement of the reorder buffer (variant o1) and a 1024-bit mesh port (variant lw1024),
each with and without pairs.

Probe results (4x4, uniform, 16 requesters, 16-token blocks; the row's life per hop as above):

| 4x4 | rate | engine -> channel | inside | channel -> engine (0 / 1 hop) | activations per entry | channel queue | while active |
|---|---|---|---|---|---|---|---|
| no groups, 512-bit links | 674.8 | 1145 | 43 | 39 | 0.575 | 23 | 84 % |
| pairs, 512-bit links | 606.9 | 1075 | 41 | 232 / 233 | 0.649 | 19 | 74 % |
| pairs, out-of-order retirement (o1) | 610.6 | | | | | 19.5 | (no groups: fails the reference check: the kernel relies on in-order landing) |
| no groups, 1024-bit links | 715.0 | 998 | 91 | 39 | 0.572 | 88 | 92 % |
| pairs, 1024-bit links | **740.2** | 1017 / 1035 | 62 | 38 / 40 | 0.587 | 57 | 91 % |

The pairs loss on the 4x4 is the tile's 64 B/cycle inbound port: without groups an engine receives one response stream (its own
channel's, through the loopback), which fits; with pairs it receives two, its own and the partner's over the link, each arriving
in whole-descriptor bursts at the channel's rate, and when two bursts coincide one waits for the other (a 96-row burst is ~380 ns
of port time; the return path's 90th percentile is 449 ns). With 1024-bit links and ports the return path is 38-40 ns again, local
and remote alike, pairs beat no groups on the same chip (740 against 715), the channels saturate (queue 57-88, 91-92 % while
active, 62-91 ns inside), and the activations per entry fall back to 0.587 because the controller now has deep queues to reorder
in. It is a physical sizing constraint (one 64 B/cycle port cannot carry two 57.6 GB/s streams at once), and the model reproduces
it as such; out-of-order retirement is not the cause and not usable with this kernel. The same probe on the 8x8 at 64 requesters
(stage `step8_group_8x8_link1024`) tests whether the engine's ~43 GB/s ceiling with groups is the same port.

The channel order (user's idea 2026-11-27 12:15; harness knob `group_order=1`, stage `step8_group_4x4_order`): the job's rows
channel by channel, member 0 of a pair reading channel 0 then 1 and member 1 the opposite (one job's 352 rows: 24 channel
alternations in position order, two runs of 172 and 180 rows now). 4x4, pairs, 16-token blocks: uniform 606.9 -> 560.8 GB/s,
convoy 557.5 -> **618.3** (level with no groups). The split explains both: the data's way back falls from 232 to 42-48 ns (runs
longer than the engine's ~200 rows in flight mean one channel answers an engine at a time; the reorder hold 93 -> 11 ns), but
the two members of a pair stay in phase only while their jobs are equal; after a few jobs of +-10 % size they drift, both
engines want the same channel part of the time and the other idles (the request path 1075 -> 1275-1331 ns, p90 2.1 us; the
channels 71 % while active). Measured from the engines' slot traces (scratch tool `pair_phase.py`: per 1-us bin the majority
channel of each engine's issued rows): with the channel order the two engines of a pair are on the **same** channel in 29 %
of the busy bins on the uniform list (10-45 % per pair) and 10 % on the convoy list. The convoy list keeps the cure because
its even and odd requesters select nearly the same entries (7 % distinct), so the two members' jobs have the same rows and
the same length and stay in phase; the uniform list's jobs differ in size and the members drift. What is missing is a per-job
coordination of the pair (core 0 reading which channel the partner is on before opening a job and issuing the other half's
batches first), or an inbound port wide enough for two streams (the hardware fix).

**The 8x8 with 1024-bit links and tile ports** (stage `step8_group_8x8_link1024`, 64 requesters, 16-token blocks, the kept
step-8 software; heatmap `stage8_heatmap_8x8-3D_MulticastQuery_uniform-convoy_64req-link512-vs-link1024.png`, six panels:
the three points at 512-bit links against the same at 1024-bit; path split over clusters 0, 1, 26, 27, 36, 37):

| 8x8, 64 req | rate 512-bit -> 1024-bit | window | request's way to the channel (0 / 1 hop) | inside | data's way back | channels while active (mean / max) | chip over the window | act/entry | requester-view latency | channel queue |
|---|---|---|---|---|---|---|---|---|---|---|
| no groups, uniform | 1587 -> **1661** (+5 %) | 85 -> 81 us | 408 -> 173 ns | 46 | 38 | 54 / 66 -> 56 / 66 % | 43 -> 45 % | 0.486 -> 0.483 | 408 -> 302 ns | 13 -> 28 |
| pairs, uniform | 1842 -> **2381** (+29 %) | 73 -> 56 us | 941 / 952 -> 312 / 323 (p90 ~810) | 60 | 38 / 41 | 61 / 67 -> **80 / 89 %** | 50 -> 65 % | 0.552 -> 0.507 | 947 -> 446 | 13 -> 41 |
| pairs, convoy | 1471 -> **1797** (+22 %) | 91 -> 75 us | 332 / 340 (p90 ~835) | 48-52 | 48 / 53 (p90 ~570) | 62 / 74 -> **76 / 93 %** | 40 -> 49 % | 0.321 -> 0.254 | 1048 -> 638 | 8 -> 26 |

The 8x8 answer is the 4x4's: the engine's ~43 GB/s ceiling with groups was the tile's 64 B/cycle inbound port carrying two
response streams. With the port and links twice as wide the pairs' request path falls from ~950 to ~320 ns, the data's way back
is the bare 40-50 ns again, and the channels are 80 % used while active on the uniform list (89 % at the busiest), 76 % on the
convoy list. Without groups the wide port changes little (+5 %): there every engine reads one stream, and core 0's work per job
paces the chip. The chip-level use over the whole window with pairs is now 65 % (uniform) and 49 % (convoy); what remains is the
window's ramp (channels active 70-85 % of the window), the convoy list's uneven jobs and, for the hardware, the question of
whether a 1024-bit tile port or a second inbound port is the cheaper way to give an owner two streams.

What the 1024-bit probe is and is not (user's remark 2026-11-27 13:00: 1024-bit mesh links are too expensive; agreed): the
model has one width knob for the whole wide NoC, so the probe widened every mesh link, the routers and the tile's network
interface together (the cluster's internal wide path is not rate-limited by it). It is an upper bound for owner pairs, not a
proposal. The mesh links are not what needed widening: the hottest link carried 19 GB/s of 64 (uniform pairs) and 21 (convoy
pairs) at 512 bits, and local rows, which never cross a mesh link, were delayed as much as remote ones. The element that must
take two streams is the tile's inbound path (the router's local output and the network interface into the cluster, 64 B/cycle).
Cheaper forms, to be modelled only after a plan: a second inbound lane at the tile (two local router outputs / two interface
lanes, the two streams landing on two engines), a direct path from the tile's own channel into the cluster that bypasses the
router (natural in a memory-on-logic stack; the router then carries remote traffic only), or the software time-separation (the
channel order with a per-job coordination of the pair).

Schematic (user's request 13:05): `step8_balance/stage8_schematic_8x8-3D_MulticastQuery_uniform_64req-tile-inbound-lane.png` (`experiments/common/plot_saf_step8_port_schematic.py`): one owner
pair drawn three times, today (both response streams enter a cluster through the tile's one inbound lane: router local output,
network interface, the engine's data port, one 512-bit beat per cycle), proposal 1 (a direct local port from the tile's own channel
into the cluster, bypassing the router; the lane carries the partner's stream only), proposal 2 (a second inbound lane: router
local output and interface at two beats per cycle, each stream on its own lane and engine); below, the software way (the channel
order inside a pair) as a timeline, in step and drifted, with the 4x4 numbers; and why one lane is not enough (a 96-row burst
is 427 ns at the channel's rate, two overlapping ones need 768 ns through a 64 GB/s lane). Both hardware forms need the two
streams to land on two engines (one 512-bit data port each). The channel order on the 8x8 (stage `step8_group_8x8_order`, 64 requesters, 512-bit links, 14:00; heatmap
`stage8_heatmap_8x8-3D_MulticastQuery_uniform-convoy_64req-owner-pairs-position-order-vs-channel-order.png`, four panels):

| 8x8, 64 req, pairs | rate | window | both engines of a pair on the same channel | request's way (0 / 1 hop) | data's way back (0 / 1 hop) | act/entry | channels while active (mean / max) | chip over the window |
|---|---|---|---|---|---|---|---|---|
| uniform, position order | 1842 | 73 us | (alternating every block) | 941 / 952 ns | (in the 941) | 0.552 | 61 / 67 % | 50 % |
| uniform, channel order | **1745** (-5 %) | 77 | **48 %** of the busy 1-us bins | 696 / 1078 | 117 / 128 | 0.577 | 59 / 65 % | 47 % |
| convoy, position order | 1471 | 91 | (alternating) | | | 0.321 | 62 / 74 % | 40 % |
| convoy, channel order | **1528** (+4 %) | 88 | **46 %** | 452 / 408 | 148 / 361 | 0.350 | 63 / 76 % | 41 % |

The same sign as on the 4x4, smaller: with 32 jobs per member the phase is lost within the first jobs and the two engines of a
pair sit on the same channel 46-48 % of the time, chance level, so the order neither separates the streams (the data's way
back 117-361 ns, collisions still there) nor costs much. The arrangement needs the per-job coordination to do anything on the
loaded chip; without it, position order stays the kept setting. Both points pass the reference check.

**The user's buffer hypothesis (14:10): deeper buffers in front of the tile's inbound lane.** What the model has (read from the
code): the network interface holds one response beat and stalls the router's local output when the cluster cannot take it
(`floonoc_network_interface_v2.cpp:517`); the engine accepts every beat (its landing slot was reserved at issue). The buffers
are the router's five input FIFOs, one per input port (`router_input_queue_size` = 2, the sender stalled above 2, so 3 flits
of 64 B): the tile's own channel comes back through the local input FIFO (loopback), the partner's through the west or east
one. On the sending side the owning tile's interface queues the channel's data without limit (`enqueue_router_rsp`, a plain
std::queue; `wide_response` always accepts), so in the model the channel never waits for the NoC; the real chimney has finite
buffers, so the model is optimistic there. Probe (stage `step8_group_4x4_fifo`, harness knob `fifo`): pairs on the 4x4, 16-token
blocks, 512-bit links, router input FIFOs of 8 and 64 flits (heatmap `step8_balance/stage8_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-owner-pairs-router-fifo2-8-64.png`, six panels):

| 4x4, 16 req, pairs | rate | request's way (0 / 1 hop) | data's way back (0 / 1 hop) | reorder hold | slots full | act/entry | channels while active (mean / max) | chip over the window |
|---|---|---|---|---|---|---|---|---|
| uniform, FIFO 2 (kept) | 606.9 | 1075 ns | 232 / 233 ns | 93 ns | 60 % | 0.649 | 74 / 77 % | 66 % |
| uniform, FIFO 8 | 624.3 (+3 %) | 1053 / 1062 | 175 / 177 | 86 | 58 % | 0.643 | 77 / 80 % | 68 % |
| uniform, FIFO 64 | **657.0** (+8 %) | 1047 / 1086 | 103 / 114 | 82 | 57 % | 0.641 | 79 / 82 % | 71 % |
| convoy, FIFO 2 (kept) | 557.5 | | | 117 | 60 % | 0.416 | 74 / 79 % | 61 % |
| convoy, FIFO 8 | 588.1 (+5 %) | 938 / 946 | 309 / 315 | | | 0.437 | 77 / 82 % | 64 % |
| convoy, FIFO 64 | **612.3** (+10 %) | 942 / 991 | 180 / 193 | 102 | 56 % | 0.466 | 79 / 86 % | 66 % |
| (no groups, FIFO 2) | 674.8 / 614.4 | 1145 | 39 | 0 | 64 / 65 % | 0.575 / 0.547 | 84 % | |
| uniform, VOQ shared (3 flits, per output) | 621.7 (+2 %) | 1055 / 1060 | 209 / 207 | 90 | 58 % | 0.647 | 75 / 79 % | 68 % |
| uniform, VOQ large (8 per output) | 639.5 (+5 %) | 1049 / 1072 | 118 / 108 | 97 | 56 % | 0.657 | 78 / 81 % | 69 % |
| convoy, VOQ shared | 567.2 (+2 %) | | | | | 0.430 | 75 / 80 % | 62 % |
| convoy, VOQ large | 603.1 (+8 %) | 928 / 938 | 246 / 213 | 114 | 56 % | 0.443 | 79 / 85 % | 65 % |

The prediction "a deeper FIFO changes nothing, the lane drains at the same rate" was wrong: 64-flit FIFOs recover most of the
pairs loss on the 4x4 (uniform within 3 % of no groups, convoy level with it). The mechanism is not the lane's rate but the
coupling of the two streams in one line: the owning tile's interface queue and the wide router's local input FIFO hold the
flits for the local output (the loopback, congested) and for the partner (east or west) in one FIFO, so when the head waits for
the shared local output the partner-bound flits behind it wait too (head-of-line blocking), and the partner's lane idles. A
3-flit FIFO passes that stall upstream almost at once; 64 flits absorb a burst's worth. The user's channel-side idea (strict order
only per requester, 14:30) names the same mechanism one step too early: the channel itself is never blocked in the model, the
order is enforced in the interface's single injection queue and the router's input FIFO. Virtual output queues at the router inputs (stage
`step8_group_4x4_voq`, heatmap `step8_balance/stage8_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-owner-pairs-router-voq-shared-large.png`): with the kept 3-flit capacity split per output (mode 1) the gain is a
quarter of the 64-flit FIFO's (uniform +2 %, convoy +2 %); with 8 flits per output (mode 2, up to 40 per input) it is most of
it (+5 % / +8 %). So the per-destination order is part of the answer and the capacity that absorbs a burst's overlap is the
larger part: the interface's injection queue is still one line and stalls as a whole when the router input is full. The 64-flit
FIFOs on the 8x8 (stage `step8_group_8x8_fifo`, 15:00; heatmap `step8_balance/stage8_heatmap_8x8-3D_MulticastQuery_uniform-convoy_64req-owner-pairs-router-fifo2-vs-fifo64.png`, four panels):

| 8x8, 64 req, pairs, 512-bit links | rate | window | request's way (0 / 1 hop) | data's way back | slots full | act/entry | requester-view latency | channels while active (mean / max) | chip over the window |
|---|---|---|---|---|---|---|---|---|---|
| uniform, FIFO 2 (kept) | 1842 | 73 us | 941 / 952 ns | (in the 941) | | 0.552 | 947 ns | 61 / 67 % | 50 % |
| uniform, FIFO 64 | **2037** (+11 %) | 66 | 592 / 603 | 130 / 152 | 14 % | 0.559 | 803 | 68 / 74 % | 55 % |
| convoy, FIFO 2 (kept) | 1471 | 91 | | | | 0.321 | 1048 | 62 / 74 % | 40 % |
| convoy, FIFO 64 | **1565** (+6 %) | 86 | 590 / 671 | 174 / 189 | 39 % | 0.322 | 928 | 67 / 78 % | 42 % |
| (uniform / convoy, 1024-bit NoC, upper bound) | 2381 / 1797 | 56 / 75 | 312 / 332 | 38 / 48 | | 0.507 / 0.254 | 446 / 638 | 80 / 76 % | 65 / 49 % |

Verdict on the buffer: it is the cheapest lever found so far and worth about half of the two-stream-port upper bound on the
loaded chip (uniform 1842 -> 2037 of 2381, convoy 1471 -> 1565 of 1797). Cost: 64 flits x 64 B = 4 KiB per router input port on
the wide network; only the local port and the ports facing a pair's partner carry the two streams, so two ports per tile would
do (8 KiB per tile, 512 KiB on the 8x8). With the buffer the pairs' request path falls from ~950 to ~600 ns and the engine's
slots are full 14 % of the time instead of most of it, so the remaining gap to the upper bound is the lane's rate itself.
Since the start of step 8 on this point: uniform 1241 -> 2037 (1.64x) with 512-bit links, 2381 (1.92x) with the wide NoC.

## Step 9: the owner as a producer-consumer pipeline (from 2026-11-30; plan in the KB note `DISCUSSION_2026-11-30_step9-plan-producer-consumer-control.md`)

The user's direction (2026-11-30): stop extending owner groups; make dataflow B a producer-consumer pipeline so that the control
core no longer paces the chip, and find out which hardware that takes without paying for units that only simplify core 0's work.
Phase 1 (the job recipe, what must stay on a core, what AMD's NPU does) and the analytic bound are in the KB note §6. Records
of this step go to `step9_control/`.

**Phase 2, the software floor: the precomputed command block (2026-12-01, kernel flag `precompute=1`, stage `step9_precomp_4x4`).**
The job's command words (two gather descriptors, the three engine commands, the batch-table entry: 40 words per batch) are
computed once at take time, while the list and Q^T are in flight, into a block in local memory (`ssw_b.cmd[ctx]`); the open is a
loop of posted stores from the block, with the op-number bases of the job on each engine read at open (eight small patches per
batch: the engine-1 sequence, the transpose and the RedMule op numbers are not known at take time because the requester role's
sends enqueue transposes and the merge core's folds RedMule ops between bursts). 4x4, 16 requesters, 16-token blocks, no groups,
all points passing the reference check; the fine-marker twins give core 0's time per job (tables
`stage9_table_4x4-3D_MulticastQuery_uniform_16req-markers-fine-{merge-core-sleep,precomputed-block}-stripe16-core0-steps.txt`):

| 4x4, 16 req, no groups | baseline kernel | precomputed block |
|---|---|---|
| uniform GB/s (plain / with fine markers) | 674.8 / 676.1 | **652.0** / 640.7 |
| convoy GB/s | 614.4 | 606.1 |
| job pitch (uniform, fine markers) | 1.84 us | 1.94 us |
| open envelope per job | 2.153 us | 1.787 (-0.37) |
| precompute per job (at take) | - | **0.473** |
| bookkeeping between the commands, per job | 0.525 | 0.359 (-0.17) |
| the posted command writes per job (6 per batch x 3.13 batches) | 0.652 | 0.688 |
| scoreboard waits per job | 1.077 | 0.823 |

The block does not pay: building it costs 0.47 us per job on core 0 (40 stores and the same arithmetic per batch, ~150 cycles
per batch), more than the 0.37 us it takes out of the open; the job pitch grows 1.84 -> 1.94 us and the rate falls 3-5 %. What
the measurement settles is where the floor of software is: the posted register writes themselves. Per batch, 61 stores to the
engines' registers cost 0.21-0.22 us in both kernels (about 3.4 cycles per store), the arithmetic between them only ~0.05 us.
No software rearrangement removes the stores; only fewer writes per command does, which is the command-block fetch of form A
(one pointer write per command, the engine reads its 10-13 words from local memory): 61 -> ~8 writes per batch. The code stays
behind the flag (off by default) as the data structure that fetch would read. A smaller software item remains open: writing
only the registers that change between enqueues (n, k, fmt and the per-job addresses stay), 25 of the 36 engine-register
writes, worth ~0.04 us per batch.

**Phase 3, unit 1: the job FIFO (2026-12-02, the user's proposal; model component `job_fifo`, arch `job_fifo_enable`, variant
knob `jf`, kernel flag `job_fifo=1`, stages `step9_fifo_4x4` / `step9_fifo_8x8`).** The owner's mailbox ring in local memory,
which core 0 scanned, becomes a hardware queue (the common-cells FIFO form: push, pop, empty): the requester's 32-byte header
is one write to a fixed offset at the top of the owner's local-memory window (`remote_cid(owner, TCDM_SIZE - 0x100)`, so the
mesh routers are untouched and only the owner's local decoder maps it), the push pulses scoreboard counter 6 (headers pushed),
the merge core bumps counter 7 when it frees a context (jobs returned, in order). Core 0 takes while the queue has entries and a
context is free (8 head-word reads and a pop on the narrow bus, ~35 cycles, then the two pulls as before), opens what it took,
and otherwise sleeps on "pushed >= taken + 1 AND returned >= taken + 1 - contexts" (an AND of two counter thresholds, which the
scoreboard's wait supports); no mailbox scan, no poll. Depth 128 entries (64 requesters x 2 queries in flight), so it cannot
fill; the agreed spill ring is not built (a full queue drops with a warning; none occurred). The requester role's final merge
stays on core 0 (it runs after an open, or at the end), which is enough while a cluster has one query in flight.

| 4x4, 16 req, no groups, 16-token blocks | mailbox (kept) | job FIFO |
|---|---|---|
| uniform GB/s (plain / with fine markers) | 674.8 / 676.1 | **712.7** (+5.6 %) / 706.8 |
| convoy GB/s | 614.4 | **634.5** (+3.3 %) |
| window, uniform / convoy | 49.7 / 54.6 us | 47.1 / 52.9 us |
| channels used over the window, uniform / convoy (mean) | 73 / 67 % | 77 / 69 % |
| channels used while active, uniform / convoy (mean) | 84 / 84 % | 86 / 86 % |
| channel active span, share of the window (uniform) | 83-92 % | 87-93 % |

All points pass the reference check. On the 4x4 core 0 never had to sleep (16 headers arrive at the start, 3 batches per job
keep it busy), so the gain is not core-0 time: the per-step table (`stage9_table_..._markers-fine-job-fifo-...-core0-steps.txt`)
shows the open and its commands unchanged; the window's tail shrinks (the channels are active a larger share of the window)
because every owner takes jobs in the queue's arrival order and starts them without the scan and the poll visits between jobs.
The 8x8, where core 0 paces the chip, is the real test (running). Heatmap
`step9_control/stage9_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-mailbox-vs-job-fifo.png`.

**Unit 1 on the 8x8 (2026-12-02 14:20, stage `step9_fifo_8x8`, 64 requesters, no groups, 512-bit links; heatmap
`step9_control/stage9_heatmap_8x8-3D_MulticastQuery_uniform-convoy_64req-mailbox-vs-job-fifo.png`, core-0 table
`stage9_table_8x8-3D_MulticastQuery_uniform_64req-markers-fine-job-fifo-stripe16-core0-steps.txt`):**

| 8x8, 64 req, no groups | mailbox (kept) | job FIFO |
|---|---|---|
| uniform GB/s | 1606 (first run) / 1587 (rerun) | **1754.8** (+9-10 %) |
| convoy GB/s | 1393 | **1520.6** (+9 %) |
| window, uniform / convoy | 84.6 / 96.3 us | 76.5 / 88.3 us |
| channels used over the window, uniform / convoy (mean) | 43 / 38 % | 48 / 41 % |
| channel active span, share of the window (uniform) | 71-87 % | 80-91 % |
| core 0 per job (fine twin, uniform): open envelope / between the commands / waits+poll / asleep | 0.785 / 0.368 / 0.234 / - | 0.698 / 0.351 / 0.135 / 0.030 |
| job pitch, median | 0.95 us | 0.93 us |

All points pass. The per-owner pitch moves little (core 0 still issues 61 register writes per batch); the chip gains more
than the pitch because the owners no longer lose time around job boundaries: a header pushed while core 0 would have been in
a poll visit (scan + requester role, 0.1-0.3 us) now wakes it at once, and jobs start in arrival order, so the channels are
active for a larger share of the window. Against the step-8 levers: the FIFO alone (1755 / 1521) is above owner pairs alone
(1842 / 1471 uniform/convoy: below on uniform, above on convoy) with no second stream through the tile; the FIFO and the
pairs are independent and should add. Next: unit 2, the command-block fetch (the 61 writes per batch), which is where the
pitch itself is.

**Unit 2: the command-block fetch (2026-12-02, model component `cmd_fetch`, arch `cmd_block_enable`, variant knob `cb`, kernel
flag `cmd_block=1`, stages `step9_cblk_4x4` / `step9_cblk_8x8`, on top of the job FIFO).** The three engine commands of a batch
(front GEMM 12 register values, V transpose 9, back GEMM 12) live as a 33-word block in local memory; core 0 writes one pointer
to the unit's control window (next to the job FIFO's), and the unit reads the block through the engines' memory port and writes
the three engines' command registers itself, in order, at four words per cycle, each command ending with its enqueue write. The
unit queues up to 16 pointers; core 0 waits for it to be idle before it releases the engine-queue lock at the end of a job's
burst (the merge core's folds share the matrix engine's queue and the op numbering assumes the order). Two forms measured on the
4x4 (uniform, 16 requesters, no groups, fine markers; the job FIFO alone: 0.147 us per batch for the three direct enqueues):
- **the whole block rewritten per batch** (record word `command-block`): 0.129 us per batch on core 0, rates 701.2 / 636.1
  (uniform / convoy). Little gain: core 0 still writes every word, into memory instead of into the engine, and a local-memory
  store costs it nearly as much as a register write.
- **command templates** (record word `command-template`, the kept form): the constant words of each (context, batch index
  mod 4) block are written once at the window start; per batch only the 14 batch-specific words (sizes, addresses, conditions,
  tags) and the pointer: **0.078 us per batch** (half of the direct enqueues), rates 704.2 / 636.5, all passing. On the 4x4
  the rate does not follow (the engines pace: the job pitch falls 1.80 -> 1.66 us but core 0 waits the difference away,
  scoreboard waits 0.97 -> 1.19 us per job); the point of the unit is the 8x8, where the pitch is the chip's rate (running).
  Heatmap `step9_control/stage9_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-job-fifo-vs-command-template.png`, tables
  `stage9_table_4x4-..._markers-fine-job-fifo-command-{block-full-rewrite,template}-stripe16-core0-steps.txt`.

**Unit 2 on the 8x8 (2026-12-02 15:50, stage `step9_cblk_8x8`, 64 requesters, no groups, on top of the job FIFO; heatmap
`step9_control/stage9_heatmap_8x8-3D_MulticastQuery_uniform-convoy_64req-job-fifo-vs-command-template.png`, core-0 table
`stage9_table_8x8-..._markers-fine-job-fifo-command-template-stripe16-core0-steps.txt`):**

| 8x8, 64 req, no groups | kept (mailbox) | job FIFO | job FIFO + command templates |
|---|---|---|---|
| uniform GB/s | 1606 | 1755 | **1835** (+4.5 % over the FIFO, +14 % over kept) |
| convoy GB/s | 1393 | 1521 | 1488 (-2 %) |
| window, uniform / convoy | 84.6 / 96.3 us | 76.5 / 88.3 | 73.2 / 90.2 |
| core 0 per job (uniform, fine twin): open / commands / between | 0.785 / 0.162 / 0.368 | 0.698 / 0.162 / 0.351 | 0.655 / **0.093** / 0.346 |
| job pitch, median | 0.95 us | 0.93 | **0.87** |

All points pass. The templates take 0.07 us per job off core 0 (the three commands 0.162 -> 0.093 us, 1.1 batches per job)
and the pitch follows, 0.93 -> 0.87 us: on the uniform list, where core 0 paces, the chip gains 4.5 %. The convoy list loses
2 %: its window is set by its busiest owners, whose engines are the pacing resource, and there the unit adds latency instead
of removing work (a batch's first command reaches its engine after the block is written, the pointer posted and the block
fetched, ~60-80 ns later than the direct enqueue; and core 0 waits for the unit to drain before it unlocks at every job's end).
Verdict: unit 2 pays where the control core is the limit and costs a little where the engines are; its proper companion is
whatever takes the engine-bound owners of the convoy list off the critical path (the per-owner imbalance, or owner pairs,
which the FIFO and the templates are independent of). Since the start of step 8 on the uniform point without groups:
1241 -> 1835 (1.48x) with no cluster grouping and no change to the mesh; with pairs and the 64-flit router FIFOs the step-8
best was 2037.

**Why the busiest 8x8 channels sit at ~72 % while the 4x4's reach 86 % (2026-12-02 17:00, user's question; traces
`step9_control/stage9_trace_8x8-3D_MulticastQuery_convoy_64req-markers-fine-job-fifo{,-command-template}-stripe16.json.gz`, the
per-cluster tables next to them, the busiest owner's timeline `stage9_gantt_..._convoy_64req-...-busiest-owner-cluster2.png`,
tool `experiments/common/engine_issue_profile.py`).** On the convoy's heavy owners (clusters 0, 1, 2, 22: 12-13.5k rows against
a mean of 8.2k) the gather engine is busy 78-88 % of the window, the matrix engine 37-44 %, core 0 mostly asleep: the gather
engine is the pacing unit. But it is not slot-bound and not issue-bound: it issues a descriptor's rows at 2-3 ns intervals and
then idles, about 90 times per run, for **62-66 % of its active span** (rows in flight 72-102 of 256, round trip 0.42-0.57 us;
Little gives the measured 40-44 GB/s). The one-job event chain says what it waits for: the next batch's gather descriptors sit
in the engine's queue 0.8-1.6 us before they start, on the condition "landing slot free", and a slot is freed only by its
batch's back GEMM, ~1.5 us after the rows were requested (rows land, front GEMM, softmax, V^T, back GEMM). The 8x8 kernel has
three slots (the 4x4 four), so the engine runs at most three batches ahead; and the convoy's heavy jobs (100-200 tokens) are
cut as 96 + a tail of 8-28 tokens, so every second batch holds a slot for the whole chain with 5 KiB of data. Three slots of
mostly full batches would give > 90 GB/s; three slots with tails give ~40, the measured. The 4x4 does not show it: four slots
and jobs of three full batches. Fixes queued on the convoy 8x8 (stage `step9_slots_convoy_8x8`): a fourth slot (52 KiB of
local memory left, a slot is 48), equal batches (kernel flag `even_batch`: 116 -> 58 + 58), both. The helper-owner dataflow
question is reframed by this: the heavy owners are at the slot pipeline's ceiling, not the channel's or the engine's.

**Finer striping for the convoy list (2026-12-02 17:45, user's question; stage `step9_stripe_convoy_8x8`, convoy 8x8, 64 requesters,
no groups, job FIFO + command templates; heatmap `step9_control/stage9_heatmap_8x8-3D_MulticastQuery_convoy_64req-job-fifo-command-template-stripe16-8-4.png`):**

| striping block | rows per owner, busiest / mean (offline) | activations per entry | window | GB/s |
|---|---|---|---|---|
| 16 tokens (default) | 1.65 | 0.363 | 90.2 us | 1488 |
| 8 tokens | 1.22 | 0.802 | 73.4 | **1830** (+23 %) |
| 4 tokens | 1.12 | 1.748 | 75.2 | 1784 |

All pass. Offline the balance keeps improving down to 1 token (1.05), but the DRAM row locality pays for it: activations per
entry double at every halving (0.36 -> 0.80 -> 1.75), and at 4 tokens that cost already outweighs the last bit of balance. 8 tokens
is the convoy list's point: +23 % for free, the heavy owners' rows down from 1.65x to 1.22x the mean. For the uniform list the
offline balance goes 1.11 -> 1.08 at 8 tokens, so a gain there is unlikely to cover the activation cost (queued to check).

**Uniform at 8 tokens (18:30, stage `step9_stripe_uniform_8x8`):** 1843.7 GB/s against 1834.6 at 16 tokens, within noise (offline
balance 1.11 -> 1.08, activations 0.48 -> ~1.0 per entry): 8-token striping costs the uniform list nothing and gives the convoy list
23 %, so it is the default from here for both lists (record word `stripe8`). **Landing slots (18:05):** a fourth slot on the convoy
8x8 at 16 tokens gives 1540.8 against 1488-1531, +1-3 %: one more slot does not unlock the heavy owners; the tail batches hold the
slots regardless. The equal-batch points failed their first run (the list offset still followed the 96-token cut: wrong rows; fixed
in the kernel, `SSW_B_TOK0`) and are re-running.

**Equal batches, second run (18:53):** the addresses are right now but the attention result is outside tolerance: a job's list
is laid out by the harness in 96-token blocks, each block's K indices followed by its V indices, so a cut at 58 pairs K rows of
one block with V rows of another. Equal batches need the list laid out as all K indices then all V indices of the job (harness
`exp2.py` and the kernel's V pointer), about two hours of work; parked pending the user's decision, since the fourth slot gave
only +1-3 % and the 8-token striping already took the convoy's heavy owners from 1.65x to 1.22x the mean.


### Step 9, the striping question: 16 / 8 / 4 / 2 / 1-token blocks on the 8x8, the baseline kernel and the pair gather (2026-12-03)

The user's refocus of 2026-12-03: one question at a time, the first being how the KV striping block changes the workload skew,
the aggregate DRAM throughput and the access locality, on the 8x8 at 64 requesters, uniform and convoy lists, with the kept
kernel of the end of step 8 (no job FIFO, no command templates: the clean baseline). The same day the user proposed the
**pair gather**: a gather descriptor with two destinations that reads a token's K and V rows (adjacent in the channel, 512 B)
as one element and lands the halves in the K area and the V area of the landing slot, one descriptor per batch instead of a
K and a V one (model: `dmdstb` + `dmcpyi` config bit 3, the middle-end's second destination counter, two write bursts per
read burst, the local-memory backend's chunk continuing at the next burst; kernel flag `pair_gather`; KB step-9 note §11).
Both kernels ran the same ten striping points on one hardware build (the pair gather is dormant without its flag).

Two defects surfaced on the way (KB §11.2, §11.4): the unit-1 commit had left the engines' scoreboard event wiring inside the
job-FIFO branch, so every build without the FIFO hung at its first scoreboard wait (the first ten-point sweep was lost; the
12-02 results all had the FIFO and stand), and the gather engine refused an index stream starting inside a 64-bit word, which
the baseline kernel's V descriptor produces at 1-token striping (odd token counts per batch); the engine now reads the word and
skips the leading lane.

**Result** (`stage9_table_..._baseline-vs-pair-gather-stripe16-8-4-2-1.txt`, the chart
`stage9_chart_..._baseline-vs-pair-gather-stripe16-8-4-2-1.png`, the per-channel maps
`stage9_heatmap_8x8-3D_MulticastQuery_{uniform,convoy}_64req-baseline-vs-pair-gather-stripe16-8-4-2-1.png` and the channel
table `..._-channels.txt`). S = the offline skew of the selection lists under the striping (busiest channel's rows over the
mean, 64 queries); act/entry = DRAM row activations per gathered 256 B entry; the latency is per request (256 B for the kept
kernel, 512 B for the pair gather); all 20 points pass the attention check.

| list | block | skew S | kept: GB/s | static bound | act/entry | mesh B per useful B | row latency ns | channel queue | check | pair gather: GB/s | static bound | act/entry | mesh B per useful B | request latency ns | channel queue | check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 16 | 1.107 | 1599 | 1697 | 0.49 | 0.41 | 402 | 13.2 | yes | 1486 | 1697 | 0.33 | 0.41 | 497 | 11.2 | yes |
| uniform | 8 | 1.075 | 1610 | 1811 | 0.95 | 0.41 | 397 | 15.6 | yes | 1458 | 1811 | 0.57 | 0.41 | 488 | 12.5 | yes |
| uniform | 4 | 1.039 | 1624 | 1846 | 1.82 | 0.41 | 407 | 18.1 | yes | 1504 | 1846 | 0.98 | 0.41 | 494 | 14.6 | yes |
| uniform | 2 | 1.019 | 1542 | 1960 | 3.47 | 0.41 | 535 | 28.2 | yes | 1480 | 1960 | 1.76 | 0.41 | 524 | 16.3 | yes |
| uniform | 1 | 1.012 | 1187 | 1979 | 5.34 | 0.41 | 1052 | 47.1 | yes | 1462 | 1979 | 2.67 | 0.41 | 585 | 21.4 | yes |
| convoy | 16 | 1.652 | 1395 | 1323 | 0.33 | 0.42 | 384 | 10.1 | yes | 1303 | 1323 | 0.19 | 0.42 | 466 | 8.1 | yes |
| convoy | 8 | 1.220 | 1617 | 1810 | 0.76 | 0.41 | 403 | 14.5 | yes | 1511 | 1810 | 0.41 | 0.41 | 497 | 11.6 | yes |
| convoy | 4 | 1.119 | 1667 | 1869 | 1.71 | 0.41 | 398 | 18.1 | yes | 1537 | 1869 | 0.87 | 0.41 | 485 | 14.6 | yes |
| convoy | 2 | 1.073 | 1534 | 1906 | 3.37 | 0.41 | 537 | 27.3 | yes | 1539 | 1906 | 1.69 | 0.41 | 503 | 16.8 | yes |
| convoy | 1 | 1.055 | 1154 | 1931 | 5.35 | 0.41 | 1072 | 47.1 | yes | 1377 | 1931 | 2.68 | 0.41 | 606 | 20.1 | yes |

| list | block | kernel | window us | channel used/available over the window, mean / max | while active, mean / max |
|---|---|---|---|---|---|
| uniform | 16 | kept | 84 | 43 / 48 % | 54 / 65 % |
| uniform | 4 | kept | 83 | 44 / 46 % | 55 / 64 % |
| uniform | 1 | kept | 113 | 32 / 33 % | 38 / 41 % |
| uniform | 1 | pair gather | 92 | 40 / 40 % | 49 / 61 % |
| convoy | 16 | kept | 96 | 38 / 63 % | 52 / 74 % |
| convoy | 4 | kept | 81 | 45 / 51 % | 57 / 68 % |
| convoy | 1 | kept | 116 | 31 / 33 % | 37 / 41 % |
| convoy | 1 | pair gather | 97 | 37 / 39 % | 46 / 59 % |

What the sweep says, in the order the user asked:
1. **Skew.** The offline skew falls from 1.11 to 1.01 (uniform) and from 1.65 to 1.05 (convoy) between 16- and 1-token blocks.
   The measured window follows it only down to 4 tokens: the convoy's window shrinks from 96 to 81 us (+20 % rate) while the
   uniform list, nearly even already, gains 1.5 %. Below 4 tokens the balance gain is used up (S 1.04 → 1.01) and the locality
   cost takes over.
2. **Aggregate DRAM throughput.** The baseline kernel peaks at 4 tokens on both lists (uniform 1624, convoy 1667 GB/s), is within
   1-3 % of that at 8 and 16 (uniform) or 8 (convoy), loses 5-8 % at 2 tokens and 27-31 % at 1 token (1187 / 1154): there the
   channel queue is 47 deep and a row takes 1050 ns, i.e. the DRAM is the wall. Down to 2 tokens the busiest channel is used
   at most 65-74 % of its peak while active (mean 52-57 %): the channels are not the limit at 16-4 tokens, the owners'
   pipeline is (the landing-slot chain, as in the convoy trace of 12-02).
3. **Locality.** Activations per entry double with every halving of the block: 0.49 / 0.95 / 1.82 / 3.47 / 5.34 (uniform) and
   0.33 / 0.76 / 1.71 / 3.37 / 5.35 (convoy); the row latency is flat (385-405 ns) down to 4 tokens, +33 % at 2, +160 % at 1.
   The pair gather halves the activations at every block (0.19-0.33 at 16 tokens, 2.67 at 1 token) and halves the requests.
4. **Pair gather.** It costs 4-9 % at 16 / 8 / 4 tokens on both lists although the channels open half the pages: the score
   GEMM now waits for the whole batch (K and V land together), the chain per batch is longer, and with three landing slots
   the owner's window grows 6-8 % while core 0's open time falls 10 % (fewer descriptors). It is level at 2 tokens and wins
   19-23 % at 1 token, where the baseline kernel is memory-bound. The predicted remedy, a fourth landing slot, is the next probe
   (stage `step9_stripe_pair_slots_8x8`, running).

Decision for the user: with the baseline kernel the striping block should be 4 tokens (the peak on both lists) or 8 (within 1-3 %
of it with half the activations); the pair gather is correct and halves the page openings but needs a deeper landing pipeline
to pay off above the memory-bound corner.

**Four landing slots with the pair gather** (stage `step9_stripe_pair_slots_8x8`, 2026-12-03 21:30; `ndesc=4` on the same
hardware): uniform 8 tokens 1458 → 1488 GB/s, 4 tokens 1504 → 1507; convoy 8 tokens 1511 → 1445, 4 tokens 1537 → 1566. The
fourth slot moves the pair gather by −4 to +2 %, far from the baseline kernel's 1610-1667, so the per-batch chain is not what the
pair gather loses on; the mean request latency (485-497 ns for 512 B) and the channel queue are unchanged by the slot. Coarse-
marker twins of the baseline kernel and the pair gather (uniform, 8 tokens; stage `step9_trace_pair_8x8`) run next for the Gantt.

**Where the pair gather loses: the marker twins** (stage `step9_trace_pair_8x8`, uniform at 8 tokens, coarse markers;
`stage9_gantt_8x8-3D_MulticastQuery_uniform_64req-markers-{baseline,pair-gather}-stripe8.png`; the twins reproduce the
unmarked points: 1594 and 1489 GB/s; the pair twin's Gantt lacks the gather engine's track, the converter learned the pair kind after the raw log was cleaned). The sum of an owner's job spans is 112 us with the baseline kernel and 144 us with the pair
gather (+29 %, 1.75 → 2.25 us per job) for a window of 84 → 90 us; RedMule is ~30 % busy in both, core 0's open time falls,
the gather engine's issue intervals stay at 2-3 ns and its idle share inside its span rises from 71-75 % to 87-89 % (it
issues one descriptor per batch and waits longer). A job on the uniform list is one batch of ~64 tokens: with the kept
kernel the score GEMM starts when the K rows (16 KiB, ~0.5 us) have landed and the V rows land under it; with the pair
gather it starts when all 32 KiB have landed, ~0.5 us later, which is the +0.5 us of job span. The job contexts (four) and
the landing slots (three, four tried) do not bind; what does is the two-deep buffering between the score GEMM and the back
GEMM (S^T, P and V^T by batch parity): batch g's score GEMM waits for softmax(g-2), so a longer front-to-back chain idles
the pipeline directly. Two kernel-side refinements for the user's decision: (a) the score GEMM in two halves (two RedMule
commands per batch, the first on the tokens landed first; one more command per batch, which unit 2 makes cheap), so the
chain regains its overlap while the pages stay halved; (b) three- or four-deep S^T / P / V^T buffers (V^T is 24 KiB per
depth; 52 KiB of local memory is free with three slots).
