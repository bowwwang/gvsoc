"""Round fifteen (2026-12-12): the requester clusters' owner loops on the short 8x8, before and after the folds moved to a core of
their own. One tick per K gather issued by the owner's control core (engine 1 'Allocated transfer ID', even entries); a white
band is the owner stalled. Reads the two points' simulation logs; 8.75 x 4.0 in for the deck."""
import re, sys, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/scratch2/bowwang/qs3d_3d_model/soft_hier_sdk/implementation/build/sparse_sweep/saf/rxy_m2n0_f2_ni256_o0_rh128w8p0_m8_s9p0_d2_sb_wb_jf_cb_tcdm512_d3/lsa/step10"
PTS = [("before: the merge core folds and returns\n(round eleven's kernel, short 8x8)", "8x8_B_lsa-iid_seed1_r64_lean-open_short16_job-fifo-command-template_ra6_stripe4"),
       ("after: the folds on their own core\n(round fifteen, short 8x8)", "8x8_B_lsa-iid_seed1_r64_fold-core_short16_job-fifo-command-template_ra6_stripe4")]
OUT = "/scratch2/bowwang/qs3d_3d_model/experiments/sparse_attention_framework/protocol/slides/slide_fold_core_stall.png"
al = re.compile(r'^(\d+): \d+: \[/chip/cluster_(\d+)/idma/fe/trace\s*\] Allocated transfer ID')

CACHE = OUT.replace(".png", ".json")                                  # the K-issue times, kept once the raw logs are cleaned away

def issues(name):
    import json, os
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    if name in cache: return {int(c): v for c, v in cache[name].items()}
    alloc = collections.defaultdict(list)
    for raw in open(f"{R}/{name}/t0/hw-gather/run/simulation.log", "rb"):
        if b'/idma/fe/trace' not in raw or b'Allocated' not in raw: continue
        m = al.match(raw.decode('utf-8', 'replace'))
        if m: alloc[int(m[2])].append(int(m[1]) / 1e6)
    t0 = min(min(v) for v in alloc.values())
    k = {c: [round(t - t0, 4) for t in sorted(v)[0::2]] for c, v in alloc.items()}
    cache[name] = {str(c): v for c, v in k.items()}; json.dump(cache, open(CACHE, "w"))
    return k

fig, axes = plt.subplots(1, 2, figsize=(8.75, 4.0), sharey=True)
tmax = 0
for ax, (label, name) in zip(axes, PTS):
    k = issues(name)
    for c in range(16):                                                   # the sixteen requester clusters of the short point
        ax.vlines(k[c], c - 0.4, c + 0.4, color="#1269B0", lw=0.6)
        gaps = [(a, b) for a, b in zip(k[c], k[c][1:]) if b - a > 1.5]
        for a, b in gaps: ax.add_patch(plt.Rectangle((a, c - 0.45), b - a, 0.9, color="#A8322C", alpha=0.35, lw=0))
    tmax = max(tmax, max(max(v) for v in k.values()))
    ax.set_title(label, fontsize=8.5); ax.set_xlabel("time since the first gather (us)", fontsize=8)
    ax.tick_params(labelsize=7.5); ax.grid(axis="x", lw=0.3, alpha=0.5)
    last = max(max(v) for v in k.values()); ax.axvline(last, color="#5D5D5D", lw=0.8, ls="--")
    ax.text(last, 15.6, " last gather\n %.1f us" % last, fontsize=7, color="#5D5D5D", va="top")
axes[0].set_ylabel("requester cluster (the 16 that also own)", fontsize=8); axes[0].set_yticks(range(0, 16, 2))
for ax in axes: ax.set_xlim(0, tmax + 1.5); ax.set_ylim(-0.6, 15.6)
fig.text(0.5, 0.005, "one tick per K gather the owner issues; red bands: the owner's loop stalled more than 1.5 us (its requester role's partials arrive and the merge core folds instead of returning)", ha="center", fontsize=7, color="#5D5D5D")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT, dpi=160); print(OUT)
