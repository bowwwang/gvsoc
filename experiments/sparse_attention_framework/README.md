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
