#!/usr/bin/env python3
"""Slide figure: the active-span channel utilisation of the step-10 rounds on the 4x4 and the 8x8 (uniform list, 4-token
blocks). Reads the points' saf.json; a missing point is skipped. 8.75 x 4.0 in for the deck."""
import json, statistics, sys, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "soft_hier_sdk/implementation/build/sparse_sweep/saf"
V64 = "rxy_m0n0_f2_ni64_o0_rh128w8p0_{m}s9p0_d2_sb_wb_jf_cb_tcdm512"; V256 = "rxy_m0n0_f2_ni256_o0_rh128w8p0_{m}s9p0_d2_sb_wb_jf_cb_tcdm512"; VVOQ = "rxy_m2n0_f2_ni256_o0_rh128w8p0_{m}s9p0_d2_sb_wb_jf_cb_tcdm512"; VD3 = "rxy_m2n0_f2_ni256_o0_rh128w8p0_{m}s9p0_d2_sb_wb_jf_cb_tcdm512_d3"
def active(variant, name):
    p = f"{R}/{variant}/lsa/step10/{name}/t0/saf.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); eps = d["endpoints"]; span = d["span_ns"]
    peak = statistics.median(e["gbps"] * 100 / e["bus_util_pct"] for e in eps if e.get("bus_util_pct", 0) > 0)
    ua = [e["gbps"] / peak / ((e["done_ns"] - e["first_data_ns"]) / span) for e in eps if e["done_ns"] > e["first_data_ns"]]
    return 100 * statistics.mean(ua), d["agg_gbps"]
rounds = [("baseline\n(no markers)", "job-fifo-command-template_ndesc3_stripe4", "markers-fine_job-fifo-command-template_stripe4", V64, V64),
          ("1 conditions\n6 contexts", "feed_job-fifo-command-template_ra6_stripe4", "feed_job-fifo-command-template_ra6_stripe4", V64, V64),
          ("2 memory\nFIFO", "memory-fifo_job-fifo-command-template_ra6_stripe4", "memory-fifo_job-fifo-command-template_ra6_stripe4", V64, V64),
          ("3 one\nreturn,\nno ring", "one-return-lean-loop_job-fifo-command-template_ra6_stripe4", "one-return-lean-loop_job-fifo-command-template_ra6_stripe4", V64, V64),
          ("4 one\nreturn,\nring", "one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", "one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", V64, V64),
          ("5 interface\n256 out-\nstanding", "ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", "ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", V256, V256),
          ("6 eight\ncontexts", "ni256_one-return-ring-lean-loop_job-fifo-command-template_ra8_stripe4", "ni256_one-return-ring-lean-loop_job-fifo-command-template_ra10_stripe4", V256, V256),
          ("7 VOQ\nrouters", "voq-ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", "voq-ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4", VVOQ, VVOQ),
          ("8 returns\non gather\nengine", "voq-ni256_returns-on-gather-engine_job-fifo-command-template_ra6_stripe4", "voq-ni256_returns-on-gather-engine_job-fifo-command-template_ra6_stripe4", VVOQ, VVOQ),
          ("9 third\nengine for\nreturns", "third-engine-returns_job-fifo-command-template_ra6_stripe4", "third-engine-returns_job-fifo-command-template_ra6_stripe4", VD3, VD3),
          ("10 deferred\nback GEMM", "deferred-back-gemm_job-fifo-command-template_ra6_stripe4", "deferred-back-gemm_job-fifo-command-template_ra6_stripe4", VD3, VD3),
          ("11 lean\nopen", "lean-open_job-fifo-command-template_ra6_stripe4", "lean-open_job-fifo-command-template_ra6_stripe4", VD3, VD3),
          ("12 looped\nblocks\n(dropped)", "looped-blocks_job-fifo-command-template_ra6_stripe4", "looped-blocks_job-fifo-command-template_ra6_stripe4", VD3, VD3),
          ("15 folds on\ntheir own\ncore", "fold-core_job-fifo-command-template_ra6_stripe4", "fold-core_job-fifo-command-template_ra6_stripe4", VD3, VD3)]
labels, a44, a88, g88 = [], [], [], []
for lab, n8, n4, v8, v4 in rounds:
    r8 = active(v8.format(m="m8_"), f"8x8_B_lsa-iid_seed1_r64_{n8}"); r4 = active(v4.format(m=""), f"4x4_B_lsa-iid_seed1_r16_{n4}")
    labels.append(lab); a88.append(r8[0] if r8 else float("nan")); g88.append(r8[1] if r8 else float("nan")); a44.append(r4[0] if r4 else float("nan"))
    print(f"{lab.replace(chr(10), ' '):28s} 4x4 {a44[-1]:5.1f} %   8x8 {a88[-1]:5.1f} %  ({g88[-1]:.0f} GB/s)")
fig, ax = plt.subplots(figsize=(8.75, 4.0), dpi=150); x = range(len(labels)); w = 0.4
b1 = ax.bar([i - w / 2 for i in x], a44, w, color="#1269B0", label="4x4, 16 requesters, 256-row jobs")
b2 = ax.bar([i + w / 2 for i in x], a88, w, color="#A8322C", label="8x8, 64 requesters, 64-row jobs")
for b, v in zip(list(b1) + list(b2), a44 + a88):
    if v == v: ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
ax.axhline(80, color="#168638", lw=1.2, ls="--"); ax.text(12.45, 84.3, "goal 80 %", color="#168638", fontsize=8, ha="right")
ax.axhline(83, color="grey", lw=0.8, ls=":"); ax.text(1.5, 86, "local-only ceiling, 48-KB descriptors, 64 outstanding: 83 %", color="grey", fontsize=7, ha="center")
ax.axhline(99, color="grey", lw=0.8, ls=":"); ax.text(1.5, 100.5, "local-only ceiling, 16-KB descriptors, 256 outstanding: 99 %", color="grey", fontsize=7, ha="center")
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=6.0); ax.set_ylim(0, 108); ax.set_ylabel("channel bandwidth used while active, % of 57.6 GB/s", fontsize=8)
ax.tick_params(axis="y", labelsize=8); ax.legend(fontsize=8, loc="lower left", frameon=True, framealpha=0.9); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Step 10: the rounds toward 80 % while active (uniform list, 4-token blocks, job FIFO and templates)", fontsize=9)
out = "experiments/sparse_attention_framework/protocol/slides/slide_rounds_active.png"; fig.tight_layout(); fig.savefig(out); print("wrote", out)
