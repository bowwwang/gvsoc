#!/usr/bin/env python3
"""Slide figures (8.75 x 4.0 in, 8 pt) of the gather anatomy on the uniform 8x8 point at 4-token blocks: the time budget of
the active span, the descriptor rate back to back against after a gap with the fitted fixed cost, the gap anatomy, and the
ceiling against the points. Usage: plot_gather_anatomy_slides.py TRACE --out DIR [--owner PID]"""
import argparse, collections, statistics, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gather_anatomy import owner
from head_blocking import load

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
C_K, C_V, C_IDLE, C_CEIL, C_PT = "#1269B0", "#168638", "#A8322C", "#5D5D5D", "#F29545"
PEAK = 57.6


def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.5, axis="y")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--out", required=True); ap.add_argument("--owner", type=int); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X = load(a.trace); pids = sorted(set(e["pid"] for e in X)); res = {p: owner(X, p) for p in pids}; res = {p: r for p, r in res.items() if r}
    med_p = a.owner or sorted(res, key=lambda p: res[p]["used_active"])[len(res) // 2]; r = res[med_p]
    # ---- F1 the ceiling against the points (hard numbers of the step-10 records)
    fig, ax = plt.subplots(figsize=(8.75, 4.0), dpi=150)
    labels = ["ceiling 4x4\n4-token", "ceiling 8x8\n4-token", "ceiling 8x8\n8-token", "4x4 point\n(256-row jobs)", "8x8 point\n(64-row jobs)"]
    win = [82.8, 78.9, 79.6, 72.9, 50.4]; act = [85, 82.6, 86.9, 82, 58.9]
    x = np.arange(len(labels)); w = 0.38
    b1 = ax.bar(x - w / 2, win, w, color=C_CEIL, label="used over the whole window"); b2 = ax.bar(x + w / 2, act, w, color=C_PT, label="used while the channel is active")
    for bars in (b1, b2):
        for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f} %", ha="center", fontsize=7.5)
    ax.axhline(80, color=C_K, lw=1, ls="--"); ax.text(4.45, 81, "goal: 80 % while active", color=C_K, fontsize=7.5, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 100); ax.set_ylabel("bandwidth used / available (%)"); clean(ax); ax.legend(frameon=False, loc="lower left")
    ax.set_title("The channel's ceiling (back-to-back local gathers, no compute) against the uniform points with the job FIFO and the templates")
    fig.tight_layout(); fig.savefig(out / "slide_ceiling_vs_points.png"); plt.close(fig)
    # ---- F2 time budget of the active span (median owner) with the rates
    fig, ax = plt.subplots(figsize=(8.75, 4.0), dpi=150)
    span = r["span"]; k_t, v_t = r["by"]["K"][0], r["by"]["V"][0]; idle = span - k_t - v_t
    parts = [("K pass streaming", k_t, C_K, f"{100*k_t/span:.0f} % of the span at {r['rate_k']:.1f} GB/s ({100*r['rate_k']/PEAK:.0f} % of peak)"),
             ("V pass streaming", v_t, C_V, f"{100*v_t/span:.0f} % at {r['rate_v']:.1f} GB/s ({100*r['rate_v']/PEAK:.0f} %)"),
             ("engine idle (gaps between jobs)", idle, C_IDLE, f"{100*idle/span:.0f} %: {len(r['gaps'])} gaps in 64 jobs")]
    left = 0
    for name, t, c, txt in parts:
        ax.barh([0], [100 * t / span], left=left, color=c, height=0.5, label=f"{name}: {txt}"); left += 100 * t / span
    ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel("share of the channel's active span (%)"); clean(ax); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    used = r["used_active"]
    ax.set_title(f"Where the active span goes, owner {med_p} (the median owner): used while active {used:.1f} GB/s = {100*used/PEAK:.0f} % of {PEAK} GB/s\n"
                 f"= streaming share x streaming rate: {100*(k_t+v_t)/span:.0f} % x {(r['by']['K'][1]+r['by']['V'][1])/(k_t+v_t)/1e3:.1f} GB/s")
    fig.tight_layout(); fig.savefig(out / "slide_active_span_budget.png"); plt.close(fig)
    # ---- F3 descriptor rate: back to back against after a gap, and the fit
    back, after, fitb, fitt = [], [], [], []
    for p, rr in res.items():
        d = rr["desc"]
        for i, xd in enumerate(d):
            if xd["kind"] != "K": continue
            gap = (xd["t0"] - d[i - 1]["t1"]) if i else 1.0
            (back if gap <= 0.02 else after).append(xd["rate"]); fitb.append(xd["bytes"]); fitt.append(xd["dur"])
    b = np.array(fitb); t = np.array(fitt); A = np.vstack([np.ones_like(b), b]).T; coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.75, 4.0), dpi=150)
    a1.hist(back, bins=np.arange(0, 70, 2), color=C_V, alpha=0.8, label=f"started right behind the previous descriptor (n={len(back)}): median {statistics.median(back):.1f} GB/s")
    a1.hist(after, bins=np.arange(0, 70, 2), color=C_IDLE, alpha=0.7, label=f"started after a gap (n={len(after)}): median {statistics.median(after):.1f} GB/s")
    a1.axvline(0.83 * PEAK, color=C_CEIL, ls="--", lw=1); a1.text(0.83 * PEAK - 1, a1.get_ylim()[1] * 0.95, "ceiling 83 %", ha="right", fontsize=7, color=C_CEIL)
    a1.set_xlabel("streaming rate of a K-pass descriptor (GB/s)"); a1.set_ylabel("descriptors (all 64 owners)"); a1.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2)); clean(a1); a1.set_title("(a) the same descriptors, two starts")
    xs = np.linspace(4000, 26000, 50); a2.scatter(b / 1e3, t, s=4, color=C_K, alpha=0.25, label="K-pass descriptors")
    a2.plot(xs / 1e3, coef[0] + coef[1] * xs, color=C_IDLE, lw=1.6, label=f"fit: {coef[0]*1e3:.0f} ns + bytes / {1/coef[1]/1e3:.1f} GB/s")
    a2.set_xlabel("descriptor size (KB)"); a2.set_ylabel("duration (us)"); a2.legend(frameon=False, loc="upper left"); clean(a2); a2.set_title("(b) duration against size: a fixed cost plus the ceiling's rate")
    fig.tight_layout(); fig.savefig(out / "slide_descriptor_rate.png"); plt.close(fig)
    # ---- F4 gap anatomy (median owner): what core 0 was doing, and how late the next gather was issued
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.75, 4.0), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]})
    doing = collections.Counter()
    for g in r["gaps"]:
        d = g["doing"]
        key = ("waiting for the next job's list and query to land" if d.startswith("scoreboard wait: DMA2") else
               "waiting for a free job context (returns)" if d.startswith("scoreboard wait: 6") or d.startswith("scoreboard wait: 7") else
               "bookkeeping of the job just opened" if d.startswith("bookkeeping") else
               "idle, no marker (the take)" if d.startswith("idle") else
               "issuing the next job's pulls" if d.startswith("pull") else
               "open, reset, command block of the job just opened" if d.split()[0] in ("open", "reset", "command", "publish", "issue") else d)
        doing[key] += g["gap"]
    items = doing.most_common(); a1.barh([k for k, v in items][::-1], [v for k, v in items][::-1], color=C_IDLE)
    a1.set_xlabel(f"engine idle time attributed (us; total {r['tot_gap']:.1f} us = {100*r['tot_gap']/r['span']:.0f} % of the span)", fontsize=7.5); a1.tick_params(axis="y", labelsize=7); clean(a1); a1.set_title("(a) what core 0 was doing when the engine ran dry")
    late = [g["next_issue_late_by"] for g in r["gaps"] if g["next_issue_late_by"] is not None]
    a2.hist(late, bins=np.arange(-0.2, 0.6, 0.05), color=C_K); a2.axvline(0, color="k", lw=0.8)
    a2.set_xlabel("next gather issued, us after\nthe engine went idle", fontsize=7.5); a2.set_ylabel("gaps"); clean(a2); a2.set_title(f"(b) issued late: median {statistics.median(late):.2f} us")
    fig.tight_layout(); fig.savefig(out / "slide_gap_anatomy.png"); plt.close(fig)
    print("wrote 4 figures to", out, "| median owner", med_p)


if __name__ == "__main__":
    main()
