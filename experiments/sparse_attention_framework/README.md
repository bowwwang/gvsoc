# Sparse-attention framework on SoftHier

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

## Step 2 — traces in the harness, dataflow A (`step2_import/`)

Experiment type `lsa` in `scripts/sparse_sweep/exp2.py` imports a step 1 trace: positions are placed by
512-token cluster block over the channels of the layout (`placement`: striped, chunked, random), with one
256 B key row per token or key + value rows side by side (`rows`), each query's list sorted by position or
kept in LSA's best-first order (`order`); query t is gathered by requester compute cluster t mod
`requesters`. The existing gather kernel then runs the attention stage in dataflow A, requester gathers,
on the 4x4 chip with the stacked channels (`memory mem3d`, 3D) or the edge channels (`hbm`, 2D, same chip,
the other memory silent). Driver: `experiments/common/saf_sweep.py step2`; records in
`results/results.csv` (one CSV for the whole series).

First six runs (1 M-token trace, 32 queries over 16 requesters): all audits pass; 3D 167 to 211 GB/s and
2D 148 to 185 GB/s against static bounds of 310 to 660, i.e. latency-bound, with the newest closed block's
owner serving every query's 516 always-read rows (window and sinks) at two to three times the mean. Details
and reading in the knowledge base note `DISCUSSION_2026-11-06_step2-trace-import.md`.

## Step 3 — what step 1 predicted, measured in the simulator (`step3_measure/`)

Two switches in the `lsa` experiment: `window` (owner | cached at the requester | newest two blocks
token-striped over the channels) and `order` (position | score | window_first | staggered start per
requester); a latency tool (`latency_by_owner.py`: request latency per owner channel and per
requester-to-owner distance from the iDMA trace); single-requester and four-queries-per-requester runs.
Driver: `experiments/common/saf_sweep.py step3`; summary chart `experiments/common/plot_saf_step3.py`.

Findings (eight runs, same trace as step 2): taking the window off its owner is worth +47 % in 3D (167 →
246–251 GB/s) and +35 % in 2D, cached or token-striped alike; what is left on the busiest channel (11 %,
1.7× the mean) is selection skew — the three most-selected blocks of the trace all stripe onto channel 15.
List order only moves the queueing around (+5–10 %). An uncontended request costs 0.45 µs plus ≈ 15 ns per
hop and one requester alone drives 98 % of its own link, so all latency above that in the 16-requester runs
is queueing at owners that the position-sorted, near-duplicate lists hit in lockstep. Decisions for steps 4
and 5 (open blocks token-striped, sorted lists with staggered start, two traces per stage, hashed
placement switch for the owner-computes kernel) in the knowledge base note
`DISCUSSION_2026-11-07_step3-measurements.md`.
