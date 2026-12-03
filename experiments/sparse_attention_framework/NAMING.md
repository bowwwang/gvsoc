# Naming convention of the record files (2026-11-16)

Every figure, trace and text summary in this tree is named

    {stage}_{purpose}_{system config}_{dataflow}_{benchmark}_{other}.type

so that a file taken out of its folder still says what it is. Underscores separate the six fields; hyphens join
words inside a field. The stage folders (`step2_import/` … `step5_dataflow_b/`) and the README sections keep their
historical "step" names; the file prefix carries the same number as `stageN`.

| field | vocabulary |
|---|---|
| stage | `stage1` … `stage5`, `stage5b` … `stage5h` (the README section of the same number explains the stage) |
| purpose | `trace` (Perfetto JSON of a run, open at ui.perfetto.dev; `.json.gz` when large), `gantt` (the stage timeline rendered from that trace: busiest owner's cores and engines, all clusters' jobs), `table` (text summary, e.g. the per-cluster shares that go with a gantt), `heatmap` (per-channel used/available on the mesh), `linkmap` (per-link NoC data load on the mesh, fixed 0..64 GB/s scale, plot_saf_linkmap.py), `bar` (summary / progression bars), `latency` (request-latency plots per owner and distance, with the JSON behind them), `timeseries` (per-channel read rate over time), `schematic` (protocol drawings) |
| system config | `4x4-3D` (16 clusters, one stacked channel each), `4x4-2D` (edge HBM), `8x8-3D`, `4x4-2Dvs3D` (a figure comparing both), `any` (not tied to a chip) |
| dataflow | `SparseGather` (dataflow A: the requester gathers the rows and computes), `MulticastQuery` (dataflow B: the query goes to every owner, the owner computes, partials come back), `both` (a comparison) |
| benchmark | `uniform` (clustered keys, independent query topics = the "iid" points), `convoy` (clustered keys, near-duplicate query topics = the "topic" points), `iidkeys` (independent key topics), `single` (one query on one requester), `all` (several in one figure), `any` |
| other | requester count (`1req`, `4req`, `16req`, `32req`, `64req`; a set of counts as `16-32-64req`), a marker run for a trace (`markers`: the kernel's coarse stage markers; `markers-fine`: the fine control-core breakdown, kernel cfg trace_stages=2), the step-8 core-0 changes (`no-zeroing-qt-sent-cheap-take`: the first back GEMM writes the output, the query transposed by the requester, the take without counter reads; `batch96`: 96-row batches; `merge-core`: Spatz core 8 folds and returns (`merge-core-pending-list`: its rejected first form scanning the pending list; `merge-core-ring`: folds from the arrival ring, polling; `merge-core-sleep`: the kept form, sleeping between job completions; `merge-core-lock-local-atomic` / `-lock-peterson`: the lock tests); owner groups (`owner-pairs`, `owner-quads`: G adjacent clusters share their channels' jobs, member m serving the requesters with id mod G = m); `owner-pairs-channel-order`: the job's rows channel by channel, member 0 reading its own channel first and member 1 the partner's first, harness knob group_order=1; `link1024`: 1024-bit mesh links and tile ports instead of 512, variant knob lw); `tile-inbound-lane`: the schematic of the tile's one inbound lane as the owner-pairs loss, with the two port proposals and the software channel order); `router-fifo8` / `router-fifo64`: router input FIFOs of that many flits instead of 2 (harness knob fifo); `router-voq-shared` / `router-voq-large`: virtual output queues at the router inputs, shared capacity (mode 1) or 8 flits per output (mode 2)); step 9: `precomputed-block`: the job's command words built at take time into a block in local memory, the open a loop of posted stores (kernel flag precompute); records of step 9 in `step9_control/` with the `stage9_` prefix; `job-fifo`: the owner's headers in the hardware job queue (model job_fifo, variant jf, kernel flag job_fifo); `mailbox`: the kept mailbox ring, when named against it; `command-block`: unit 2's first form, the whole 33-word engine-command block rewritten per batch and fetched by the unit (model cmd_fetch, variant cb); `command-template`: the kept form, constant words once per (context, parity), 14 batch-specific words per batch); `pair-gather`: the two-destination gather descriptor (2026-12-03), one 512 B read per token with the K row landing at the first destination and the V row at the second, one descriptor per batch (model dmdstb + dmcpyi config bit 3, kernel flag pair_gather); `tcdm512`: the 512 KiB local-memory variant where it is not the default), the kernel/hardware step (`eight-cores`, `prefetch`, `control-core`, `two-leg-dma`, `second-engine`, `kv-split-v1/v2/v3`, `race-fix`, `same-settings`, `scoreboard`, `with-/without-scoreboard`, `one-header-per-burst` (the step-7 I0 write path: one address flit per write burst)), placement (`striped`, `chunked`), seeds, `round0window` (the round-0 scope with the window rows), `gantt-summary`, `progression`, `protocol-…`, `early-take` (step 7 I2b: the pulls of waiting jobs go into every free context before the current open), `take-first` (step 7 I2c: one merge fold per poll visit, the owner role between folds), `stripe128` / `stripe64` / `stripe16` / `stripe4` (step 8: the KV cache striped over the channels in blocks of that many tokens); default 512 tokens for every record before 2026-11-25 and for the stages defined before step 8, **16 tokens from 2026-11-25** (user's decision) for every later stage; a later record at 512 says `stripe512`; `before-step7` = the plain scoreboard dataflow B without the step-7 items, as a reference on a new placement |

The run-point names in `results/results.csv` (`step5/sb_s9_b_3d_qiid_full/t0` …) are the simulator's own
identifiers and are not renamed; the README section of each stage maps them to these files.

Kept outside the convention: `README.md`, `results/*.csv` (the tables of all runs), and `step1_lsa_traces/<trace>/`
(the trace dataset: `manifest.json`, `stats.json`, `stats.png`, `trace_map.png` per LSA trace, named by the trace id
`T<tokens>_rl<key run length>[_qrl<query run length>]_s<seed>`).

## Old name → new name (renamed 2026-11-16; the decks and knowledge-base notes were rewritten accordingly)

| old | new |
|---|---|
| `step2_import/channel_timeline_vs_a2a.png` | `step2_import/stage2_timeseries_4x4-3D_SparseGather_convoy-iidkeys_channels-vs-alltoall.png` |
| `step2_import/round0_with_window/channel_timeline_vs_a2a.png` | `step2_import/round0_with_window/stage2_timeseries_4x4-3D_SparseGather_convoy-iidkeys_channels-vs-alltoall-round0window.png` |
| `step3_measure/latency_2d_single_requester.json` | `step3_measure/stage3_latency_4x4-2D_SparseGather_single_striped.json` |
| `step3_measure/latency_2d_single_requester.png` | `step3_measure/stage3_latency_4x4-2D_SparseGather_single_striped.png` |
| `step3_measure/latency_2d_striped_rl1.json` | `step3_measure/stage3_latency_4x4-2D_SparseGather_iidkeys_striped.json` |
| `step3_measure/latency_2d_striped_rl1.png` | `step3_measure/stage3_latency_4x4-2D_SparseGather_iidkeys_striped.png` |
| `step3_measure/latency_2d_striped_rl64.json` | `step3_measure/stage3_latency_4x4-2D_SparseGather_convoy_striped.json` |
| `step3_measure/latency_2d_striped_rl64.png` | `step3_measure/stage3_latency_4x4-2D_SparseGather_convoy_striped.png` |
| `step3_measure/latency_2d_striped_rl64_qiid.json` | `step3_measure/stage3_latency_4x4-2D_SparseGather_uniform_striped.json` |
| `step3_measure/latency_2d_striped_rl64_qiid.png` | `step3_measure/stage3_latency_4x4-2D_SparseGather_uniform_striped.png` |
| `step3_measure/latency_3d_chunked_rl64.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_chunked.json` |
| `step3_measure/latency_3d_chunked_rl64.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_chunked.png` |
| `step3_measure/latency_3d_four_per_requester.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-4queries-per-requester.json` |
| `step3_measure/latency_3d_four_per_requester.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-4queries-per-requester.png` |
| `step3_measure/latency_3d_order_staggered.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-staggered-start.json` |
| `step3_measure/latency_3d_order_staggered.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-staggered-start.png` |
| `step3_measure/latency_3d_single_requester.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_single_striped.json` |
| `step3_measure/latency_3d_single_requester.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_single_striped.png` |
| `step3_measure/latency_3d_striped_rl1.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_iidkeys_striped.json` |
| `step3_measure/latency_3d_striped_rl1.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_iidkeys_striped.png` |
| `step3_measure/latency_3d_striped_rl64.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped.json` |
| `step3_measure/latency_3d_striped_rl64.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped.png` |
| `step3_measure/latency_3d_striped_rl64_kv.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-kv-rows.json` |
| `step3_measure/latency_3d_striped_rl64_kv.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-kv-rows.png` |
| `step3_measure/latency_3d_striped_rl64_qiid.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_uniform_striped.json` |
| `step3_measure/latency_3d_striped_rl64_qiid.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_uniform_striped.png` |
| `step3_measure/latency_3d_striped_rl64_seed2.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-seed2.json` |
| `step3_measure/latency_3d_striped_rl64_seed2.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-seed2.png` |
| `step3_measure/latency_3d_window_owner.json` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-window-at-owner.json` |
| `step3_measure/latency_3d_window_owner.png` | `step3_measure/stage3_latency_4x4-3D_SparseGather_convoy_striped-window-at-owner.png` |
| `step3_measure/round0_with_window/latency_2d_single_requester.json` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_single_striped-round0window.json` |
| `step3_measure/round0_with_window/latency_2d_single_requester.png` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_single_striped-round0window.png` |
| `step3_measure/round0_with_window/latency_2d_striped_rl64.json` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_convoy_striped-round0window.json` |
| `step3_measure/round0_with_window/latency_2d_striped_rl64.png` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_convoy_striped-round0window.png` |
| `step3_measure/round0_with_window/latency_2d_window_cached.json` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_convoy_window-cached-round0window.json` |
| `step3_measure/round0_with_window/latency_2d_window_cached.png` | `step3_measure/round0_with_window/stage3_latency_4x4-2D_SparseGather_convoy_window-cached-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_chunked_rl64.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_chunked-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_chunked_rl64.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_chunked-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_four_per_requester.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-4queries-per-requester-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_four_per_requester.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-4queries-per-requester-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_order_staggered.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-staggered-start-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_order_staggered.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-staggered-start-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_order_window_first.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-window-first-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_order_window_first.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-window-first-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_single_requester.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_single_striped-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_single_requester.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_single_striped-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_striped_rl1.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_iidkeys_striped-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_striped_rl1.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_iidkeys_striped-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_striped_rl64.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_striped_rl64.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_striped-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_window_cached.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_window-cached-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_window_cached.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_window-cached-round0window.png` |
| `step3_measure/round0_with_window/latency_3d_window_striped.json` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_window-striped-round0window.json` |
| `step3_measure/round0_with_window/latency_3d_window_striped.png` | `step3_measure/round0_with_window/stage3_latency_4x4-3D_SparseGather_convoy_window-striped-round0window.png` |
| `step3_measure/round0_with_window/step3_summary.png` | `step3_measure/round0_with_window/stage3_bar_4x4-2Dvs3D_SparseGather_all_summary-round0window.png` |
| `step3_measure/round0_with_window/timeline_order.png` | `step3_measure/round0_with_window/stage3_timeseries_4x4-3D_SparseGather_convoy_channels-by-order-round0window.png` |
| `step3_measure/round0_with_window/timeline_requesters.png` | `step3_measure/round0_with_window/stage3_timeseries_4x4-3D_SparseGather_convoy_channels-1req-vs-16req-round0window.png` |
| `step3_measure/round0_with_window/timeline_window.png` | `step3_measure/round0_with_window/stage3_timeseries_4x4-3D_SparseGather_convoy_channels-window-round0window.png` |
| `step3_measure/step3_summary.png` | `step3_measure/stage3_bar_4x4-2Dvs3D_SparseGather_all_summary.png` |
| `step3_measure/timeline_queries.png` | `step3_measure/stage3_timeseries_4x4-3D_SparseGather_convoy-vs-uniform_channels-seed1-seed2.png` |
| `step3_measure/timeline_requesters.png` | `step3_measure/stage3_timeseries_4x4-3D_SparseGather_convoy_channels-1req-vs-16req.png` |
| `step3_measure/timeline_window_ref.png` | `step3_measure/stage3_timeseries_4x4-3D_SparseGather_convoy_channels-topk-vs-window-vs-staggered.png` |
| `step4_compute/step4_summary.png` | `step4_compute/stage4_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-compute-charged.png` |
| `step4b_kernel/step4b_summary.png` | `step4b_kernel/stage4b_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-kernel-P0.png` |
| `step4c_array_shape/step4c_summary.png` | `step4c_array_shape/stage4c_bar_4x4-3D_SparseGather_uniform-convoy_16req-array-shapes.png` |
| `step4d_final_cluster/step4d_summary.png` | `step4d_final_cluster/stage4d_bar_4x4-2Dvs3D_SparseGather_uniform-convoy_16req-scaled-cluster.png` |
| `step5_dataflow_b/channels_4x4_s9p0_d2.png` | `step5_dataflow_b/stage5f_heatmap_4x4-3D_both_uniform-convoy_16req-same-settings.png` |
| `step5_dataflow_b/channels_4x4_s9p0_d2_sb.png` | `step5_dataflow_b/stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-control-core-vs-scoreboard.png` |
| `step5_dataflow_b/channels_4x4_with_scoreboard.png` | `step5_dataflow_b/stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-with-scoreboard.png` |
| `step5_dataflow_b/channels_4x4_without_scoreboard.png` | `step5_dataflow_b/stage5h_heatmap_4x4-3D_MulticastQuery_uniform-convoy_16req-without-scoreboard.png` |
| `step5_dataflow_b/perfetto_cc_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5d_trace_4x4-3D_MulticastQuery_uniform_16req-control-core.json.gz` |
| `step5_dataflow_b/perfetto_cc_s9_b_single.json` | `step5_dataflow_b/stage5d_trace_4x4-3D_MulticastQuery_single_control-core.json` |
| `step5_dataflow_b/perfetto_cc_s9_b_single.json.gz` | `step5_dataflow_b/stage5d_trace_4x4-3D_MulticastQuery_single_control-core.json.gz` |
| `step5_dataflow_b/perfetto_d2_s9_b_3d_qiid_full.json` | `step5_dataflow_b/stage5e_trace_4x4-3D_MulticastQuery_uniform_16req-second-engine.json` |
| `step5_dataflow_b/perfetto_d2_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5e_trace_4x4-3D_MulticastQuery_uniform_16req-second-engine.json.gz` |
| `step5_dataflow_b/perfetto_d2_s9_b_single.json` | `step5_dataflow_b/stage5e_trace_4x4-3D_MulticastQuery_single_second-engine.json` |
| `step5_dataflow_b/perfetto_d2_s9_b_single.json.gz` | `step5_dataflow_b/stage5e_trace_4x4-3D_MulticastQuery_single_second-engine.json.gz` |
| `step5_dataflow_b/perfetto_d2fix_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_uniform_16req-second-engine-race-fix.json.gz` |
| `step5_dataflow_b/perfetto_dma2_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5e_trace_4x4-3D_MulticastQuery_uniform_16req-two-leg-dma.json.gz` |
| `step5_dataflow_b/perfetto_ks1_s9_b_single.json` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_single_kv-split-v1.json` |
| `step5_dataflow_b/perfetto_ks2_s9_b_single.json` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_single_kv-split-v2.json` |
| `step5_dataflow_b/perfetto_ks_s9_b_single.json` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_single_kv-split-v3.json` |
| `step5_dataflow_b/perfetto_ksfix_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_uniform_16req-kv-split-race-fix.json.gz` |
| `step5_dataflow_b/perfetto_ksfix_s9_b_single.json` | `step5_dataflow_b/stage5g_trace_4x4-3D_MulticastQuery_single_kv-split-race-fix.json` |
| `step5_dataflow_b/perfetto_pre_s8_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5c_trace_4x4-3D_MulticastQuery_uniform_16req-prefetch.json.gz` |
| `step5_dataflow_b/perfetto_s8_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5b_trace_4x4-3D_MulticastQuery_uniform_16req-eight-cores.json.gz` |
| `step5_dataflow_b/perfetto_s8_b_single.json` | `step5_dataflow_b/stage5b_trace_4x4-3D_MulticastQuery_single_eight-cores.json` |
| `step5_dataflow_b/perfetto_sb_s9_b_3d_qiid_full.json.gz` | `step5_dataflow_b/stage5h_trace_4x4-3D_MulticastQuery_uniform_16req-scoreboard.json.gz` |
| `step5_dataflow_b/perfetto_sb_s9_b_3d_qiid_r4.json.gz` | `step5_dataflow_b/stage5h_trace_4x4-3D_MulticastQuery_uniform_4req-scoreboard.json.gz` |
| `step5_dataflow_b/perfetto_sb_s9_b_single.json` | `step5_dataflow_b/stage5h_trace_4x4-3D_MulticastQuery_single_with-scoreboard.json` |
| `step5_dataflow_b/perfetto_sb_s9_b_single.json.gz` | `step5_dataflow_b/stage5h_trace_4x4-3D_MulticastQuery_single_with-scoreboard.json.gz` |
| `step5_dataflow_b/perfetto_x8_a_single_4x4.json` | `step5_dataflow_b/stage5f_trace_4x4-3D_SparseGather_single_same-settings.json` |
| `step5_dataflow_b/perfetto_x8_a_single_4x4.json.gz` | `step5_dataflow_b/stage5f_trace_4x4-3D_SparseGather_single_same-settings.json.gz` |
| `step5_dataflow_b/perfetto_x8_a_single_8x8.json` | `step5_dataflow_b/stage5f_trace_8x8-3D_SparseGather_single_same-settings.json` |
| `step5_dataflow_b/perfetto_x8_b_single_8x8.json` | `step5_dataflow_b/stage5f_trace_8x8-3D_MulticastQuery_single_same-settings.json` |
| `step5_dataflow_b/phases_4spatz_software_fp16_single.log` | `step5_dataflow_b/stage5_table_4x4-3D_MulticastQuery_single_four-cores-software-fp16-phases.log` |
| `step5_dataflow_b/step5_progress_2026_11_13.png` | `step5_dataflow_b/stage5g_bar_4x4-3D_MulticastQuery_uniform-convoy_16req-progression.png` |
| `step5_dataflow_b/step5_progress_2026_11_13b.png` | `step5_dataflow_b/stage5h_bar_4x4-3D_MulticastQuery_uniform-convoy_16req-progression.png` |
| `step5_dataflow_b/step5_protocol.png` | `step5_dataflow_b/stage5_schematic_any_MulticastQuery_any_protocol.png` |
| `step5_dataflow_b/step5_protocol_chip.png` | `step5_dataflow_b/stage5_schematic_4x4-3D_MulticastQuery_any_protocol-chip.png` |
| `step5_dataflow_b/step5_protocol_sequence.png` | `step5_dataflow_b/stage5_schematic_4x4-3D_MulticastQuery_any_protocol-sequence-16req.png` |
| `step5_dataflow_b/step5_summary.png` | `step5_dataflow_b/stage5_bar_4x4-2Dvs3D_both_uniform-convoy_16req.png` |
| `step5_dataflow_b/step5b_summary.png` | `step5_dataflow_b/stage5b_bar_4x4-3D_both_uniform-convoy_16req-eight-cores.png` |
| `step5_dataflow_b/timeline_cc_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5d_gantt_4x4-3D_MulticastQuery_uniform_16req-control-core.png` |
| `step5_dataflow_b/timeline_cc_s9_b_single.png` | `step5_dataflow_b/stage5d_gantt_4x4-3D_MulticastQuery_single_control-core.png` |
| `step5_dataflow_b/timeline_d2_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5e_gantt_4x4-3D_MulticastQuery_uniform_16req-second-engine.png` |
| `step5_dataflow_b/timeline_d2fix_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_uniform_16req-second-engine-race-fix.png` |
| `step5_dataflow_b/timeline_dma2_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5e_gantt_4x4-3D_MulticastQuery_uniform_16req-two-leg-dma.png` |
| `step5_dataflow_b/timeline_ks1_s9_b_single.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_single_kv-split-v1.png` |
| `step5_dataflow_b/timeline_ks2_s9_b_single.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_single_kv-split-v2.png` |
| `step5_dataflow_b/timeline_ks_s9_b_single.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_single_kv-split-v3.png` |
| `step5_dataflow_b/timeline_ksfix_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_uniform_16req-kv-split-race-fix.png` |
| `step5_dataflow_b/timeline_ksfix_s9_b_single.png` | `step5_dataflow_b/stage5g_gantt_4x4-3D_MulticastQuery_single_kv-split-race-fix.png` |
| `step5_dataflow_b/timeline_pre_s8_b_3d_qiid_full.png` | `step5_dataflow_b/stage5c_gantt_4x4-3D_MulticastQuery_uniform_16req-prefetch.png` |
| `step5_dataflow_b/timeline_s8_a_3d_qiid_full.png` | `step5_dataflow_b/stage5b_gantt_4x4-3D_SparseGather_uniform_16req-eight-cores.png` |
| `step5_dataflow_b/timeline_s8_b_3d_qiid_full.png` | `step5_dataflow_b/stage5b_gantt_4x4-3D_MulticastQuery_uniform_16req-eight-cores.png` |
| `step5_dataflow_b/timeline_s8_b_single.png` | `step5_dataflow_b/stage5b_gantt_4x4-3D_MulticastQuery_single_eight-cores.png` |
| `step5_dataflow_b/timeline_sb_s9_b_3d_qiid_full.png` | `step5_dataflow_b/stage5h_gantt_4x4-3D_MulticastQuery_uniform_16req-scoreboard.png` |
| `step5_dataflow_b/timeline_sb_s9_b_3d_qiid_r4.png` | `step5_dataflow_b/stage5h_gantt_4x4-3D_MulticastQuery_uniform_4req-scoreboard.png` |
| `step5_dataflow_b/timeline_sb_s9_b_single.png` | `step5_dataflow_b/stage5h_gantt_4x4-3D_MulticastQuery_single_with-scoreboard.png` |
| `step5_dataflow_b/timeline_summary_cc_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5d_table_4x4-3D_MulticastQuery_uniform_16req-control-core-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_d2_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5e_table_4x4-3D_MulticastQuery_uniform_16req-second-engine-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_d2fix_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5g_table_4x4-3D_MulticastQuery_uniform_16req-second-engine-race-fix-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_dma2_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5e_table_4x4-3D_MulticastQuery_uniform_16req-two-leg-dma-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_ks_s9_b_single.txt` | `step5_dataflow_b/stage5g_table_4x4-3D_MulticastQuery_single_kv-split-v3-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_ksfix_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5g_table_4x4-3D_MulticastQuery_uniform_16req-kv-split-race-fix-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_pre_s8_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5c_table_4x4-3D_MulticastQuery_uniform_16req-prefetch-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_s8_a_3d_qiid_full.txt` | `step5_dataflow_b/stage5b_table_4x4-3D_SparseGather_uniform_16req-eight-cores-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_s8_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5b_table_4x4-3D_MulticastQuery_uniform_16req-eight-cores-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_s8_b_single.txt` | `step5_dataflow_b/stage5b_table_4x4-3D_MulticastQuery_single_eight-cores-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_sb_s9_b_3d_qiid_full.txt` | `step5_dataflow_b/stage5h_table_4x4-3D_MulticastQuery_uniform_16req-scoreboard-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_sb_s9_b_3d_qiid_r4.txt` | `step5_dataflow_b/stage5h_table_4x4-3D_MulticastQuery_uniform_4req-scoreboard-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_sb_s9_b_single.txt` | `step5_dataflow_b/stage5h_table_4x4-3D_MulticastQuery_single_with-scoreboard-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_x8_a_single_4x4.txt` | `step5_dataflow_b/stage5f_table_4x4-3D_SparseGather_single_same-settings-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_x8_a_single_8x8.txt` | `step5_dataflow_b/stage5f_table_8x8-3D_SparseGather_single_same-settings-gantt-summary.txt` |
| `step5_dataflow_b/timeline_summary_x8_b_single_8x8.txt` | `step5_dataflow_b/stage5f_table_8x8-3D_MulticastQuery_single_same-settings-gantt-summary.txt` |
| `step5_dataflow_b/timeline_x8_a_single_4x4.png` | `step5_dataflow_b/stage5f_gantt_4x4-3D_SparseGather_single_same-settings.png` |
| `step5_dataflow_b/timeline_x8_a_single_8x8.png` | `step5_dataflow_b/stage5f_gantt_8x8-3D_SparseGather_single_same-settings.png` |
| `step5_dataflow_b/timeline_x8_b_single_8x8.png` | `step5_dataflow_b/stage5f_gantt_8x8-3D_MulticastQuery_single_same-settings.png` |
| (new 2026-11-16) `sb_pf_s9_b_single` rerun | `step5_dataflow_b/stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_with-scoreboard.*` (replaces `..._single_scoreboard.*`) |
| (new 2026-11-16) `ks_pf_s9_b_single` rerun | `step5_dataflow_b/stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_without-scoreboard.*` |
| (new 2026-11-16) `ks_pf2_s9_b_single` (trace_stages=2) | `step5_dataflow_b/stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_without-scoreboard-core0-fine.*` |
| (new 2026-11-16) `sb_pf2_s9_b_single` (trace_stages=2, scoreboard kernel) | `step5_dataflow_b/stage5h_{trace,gantt,table}_4x4-3D_MulticastQuery_single_with-scoreboard-core0-fine.*` |
| (new 2026-11-16) `m8sb_pf_s9_b_single` (8x8, scoreboard kernel, q64 trace) | `step5_dataflow_b/stage5h_{trace,gantt,table}_8x8-3D_MulticastQuery_single_with-scoreboard.*` |
| (new 2026-11-16) `m8sb_pf_s9_a_single` (8x8, dataflow A on the same hardware, q64 trace) | `step5_dataflow_b/stage5h_{trace,gantt,table}_8x8-3D_SparseGather_single_same-hardware.*` |
| (new 2026-11-17) 8x8 scaling chart (`plot_saf_m8_series.py`) | `step5_dataflow_b/stage5h_bar_8x8-3D_both_uniform-convoy_1-16-32-64req-same-hardware.png` |
| (new 2026-11-17) 8x8 per-channel maps | `step5_dataflow_b/stage5h_heatmap_8x8-3D_both_uniform-convoy_{16,32,64}req-same-hardware.png` (64: convoy pair until the iid pair lands) |
