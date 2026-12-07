#!/usr/bin/env python3
"""Figures of the striping-granularity study (step 9, 2026-12-04), one metric per figure, for the knowledge-base README:
the KV layout and striping schematic, the skew, the rate, the activations per entry (with the page arithmetic as reference
lines), the row latency and channel queue, the channel use while active, and the baseline kernel against the pair gather.
Reads the harness's saf.json records of the 8x8 striping points. Usage: plot_saf_stripe_readme.py --out DIR"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_saf_stripe_pair import RAWS, TRACES, LISTS, skew
V = 'rxy_m0n0_f2_ni64_o0_rh128w8p0_m8_s9p0_d2_sb_wb_tcdm512'
BLOCKS = [16, 8, 4, 2, 1]
C = {'uniform': '#1f5fa8', 'convoy': '#b3541e'}
CL = {'uniform': '#7fb2e5', 'convoy': '#e8a877'}
PRE = 'stage9_line_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-'


def rec(kind, tag, b):
    f = RAWS / V / 'lsa' / 'step9' / f'8x8_B_{tag}_seed1_r64_{kind}_stripe{b}/t0/saf.json'
    return json.loads(f.read_text()) if f.exists() else None


def axes_block(ax, ylabel):
    ax.set_xscale('log', base=2); ax.set_xticks(BLOCKS); ax.set_xticklabels([str(b) for b in BLOCKS]); ax.invert_xaxis()
    ax.set_xlabel('striping block (tokens kept together on one channel)'); ax.set_ylabel(ylabel)
    ax.grid(True, color='#e6e6e6', lw=0.6)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def labels(ax, xs, ys, color, dy=7, fmt='{:.0f}'):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), textcoords='offset points', xytext=(0, dy), ha='center', fontsize=8, color=color)


def fig_schematic(out):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), gridspec_kw={'height_ratios': [1, 1.15]})
    # top: the context striped over the channels in blocks of b tokens
    a1.set_xlim(0, 100); a1.set_ylim(0, 10); a1.axis('off')
    a1.text(0, 9.3, 'The context, 1 M tokens in order of position, cut into blocks of b tokens; block i goes to channel i mod 64', fontsize=9.5)
    for i in range(10):
        x = 2 + i * 9.4
        a1.add_patch(Rectangle((x, 5.6), 8.6, 2.2, facecolor=['#dce9f7', '#fbe3d2'][i % 2], edgecolor='#555'))
        a1.text(x + 4.3, 6.7, f'block {i}', ha='center', va='center', fontsize=8.5)
        ch = i % 64
        a1.annotate('', xy=(x + 4.3, 2.6), xytext=(x + 4.3, 5.5), arrowprops=dict(arrowstyle='->', color='#777', lw=0.8))
        a1.text(x + 4.3, 1.6, f'channel {ch}', ha='center', fontsize=7.5)
    a1.text(96, 6.7, '...', fontsize=12, ha='center'); a1.text(96, 1.6, '...', fontsize=12, ha='center')
    a1.text(0, 0.2, 'block i holds tokens i*b .. (i+1)*b-1; block 64 goes to channel 0 again, behind block 0; the K row (256 B) and the V row (256 B) of a token are adjacent: k0 v0 k1 v1 ...', fontsize=8.5, color='#333')
    # bottom: inside one channel: contiguous bytes interleaved over 8 bank pairs, a page = 8 KiB of contiguous space
    a2.set_xlim(0, 100); a2.set_ylim(0, 10); a2.axis('off')
    a2.text(0, 9.3, "Inside one channel: consecutive 32 B units go round-robin over 2 pseudo-channels x 4 bank groups (8 'bank pairs'); a bank's page (row buffer) holds 1 KiB,", fontsize=9)
    a2.text(0, 8.5, 'so the 8 pages of the 8 pairs together hold 8 KiB of contiguous addresses = 16 tokens (32 rows). Opening the 8 pages once serves a whole 16-token block.', fontsize=9)
    cols = 16
    for j in range(cols):
        x = 2 + j * 5.9
        a2.add_patch(Rectangle((x, 4.6), 5.3, 2.4, facecolor='#dce9f7' if (j // 2) % 2 == 0 else '#c7dcf2', edgecolor='#555'))
        a2.text(x + 2.65, 5.8, f'{"k" if j % 2 == 0 else "v"}{j // 2}', ha='center', va='center', fontsize=8)
    a2.text(2, 7.4, 'one 16-token block (8 KiB contiguous): 32 rows of 256 B', fontsize=8.5, color='#333')
    a2.text(2, 3.9, 'each 256 B row = 8 units of 32 B, one in every bank pair  ->  a row touches all 8 pages; a block of b tokens fills b/16 of every page', fontsize=8.5, color='#333')
    for j in range(8):
        x = 2 + j * 11.9
        a2.add_patch(Rectangle((x, 0.9), 11.0, 2.2, facecolor='#f3f3f3', edgecolor='#777'))
        a2.text(x + 5.5, 2.0, f'bank pair {j}\npage 1 KiB', ha='center', va='center', fontsize=7.5)
    a2.text(0, 0.1, 'activations per 256 B row when a block is read in one pass: 8 pages / (2b rows) = 4/b;  the baseline kernel reads K rows and V rows in two passes: up to 8/b', fontsize=8.5, color='#333')
    fig.suptitle('KV cache layout: blocks of b tokens striped over 64 channels; inside a channel the page covers 16 tokens', fontsize=10.5)
    fig.tight_layout(); fig.savefig(out / 'stage9_schematic_channel-3D_MulticastQuery_kv-layout-striping-pages.png', dpi=150); plt.close(fig)


def fig_skew(out):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for tag, (name, trace) in LISTS.items():
        ys = [skew(TRACES / trace, 64, 64, b) for b in BLOCKS]
        ax.plot(BLOCKS, ys, '-o', color=C[name], lw=2, ms=5, label=f'{name} list'); labels(ax, BLOCKS, ys, C[name], dy=7 if name == 'uniform' else -13, fmt='{:.2f}')
    ax.axhline(1.0, color='#999', lw=0.8, ls=':'); ax.text(1.05, 1.005, 'even (S = 1)', fontsize=8, color='#777', va='bottom')
    axes_block(ax, 'workload skew S (busiest channel rows / mean)'); ax.set_ylim(0.95, 1.75); ax.legend(frameon=False, fontsize=9)
    ax.set_title('Skew of the selected rows over the 64 channels, by striping block (offline, 64 queries)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / (PRE + 'skew-vs-block.png'), dpi=150); plt.close(fig)


def fig_rate(out, kinds, fname, title):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for tag, (name, _) in LISTS.items():
        for kind, lab, col, ls in kinds:
            pts = [(b, rec(kind, tag, b)['agg_gbps']) for b in BLOCKS if rec(kind, tag, b)]
            xs, ys = zip(*pts); c = col[name]
            ax.plot(xs, ys, ls, color=c, marker='o', lw=2, ms=5, label=f'{name}, {lab}')
            if len(kinds) == 1: labels(ax, xs, ys, c, dy=7 if name == 'uniform' else -13)      # the two-kernel figure: the numbers are in the table
    axes_block(ax, 'aggregate DRAM rate over the step (GB/s)'); ax.set_ylim(0, 1900); ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    ax.set_title(title, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / (PRE + fname), dpi=150); plt.close(fig)


def fig_act(out, kinds, fname, title, refs):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for tag, (name, _) in LISTS.items():
        for kind, lab, col, ls in kinds:
            pts = [(b, rec(kind, tag, b)['act_per_entry']) for b in BLOCKS if rec(kind, tag, b)]
            xs, ys = zip(*pts); c = col[name]
            ax.plot(xs, ys, ls, color=c, marker='o', lw=2, ms=5, label=f'{name}, {lab}')
            if len(kinds) == 1: labels(ax, xs, ys, c, dy=7 if name == 'uniform' else -13, fmt='{:.2f}')
    for k, lab in refs:
        ax.plot(BLOCKS, [k / b for b in BLOCKS], ':', color='#888', lw=1.2); ax.text(1.0, k / 1 * 1.04, lab, fontsize=7.5, color='#666', ha='left')
    axes_block(ax, 'DRAM row activations per gathered 256 B row'); ax.set_ylim(0, 9); ax.legend(frameon=False, fontsize=8.5, loc='upper left')
    ax.set_title(title, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / (PRE + fname), dpi=150); plt.close(fig)


def fig_latency(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for tag, (name, _) in LISTS.items():
        pts = [(b, rec('baseline', tag, b)) for b in BLOCKS if rec('baseline', tag, b)]
        xs = [b for b, _ in pts]
        dy = 7 if name == 'uniform' else -13
        a1.plot(xs, [r['lat_mean'] for _, r in pts], '-o', color=C[name], lw=2, ms=5, label=name); labels(a1, xs, [r['lat_mean'] for _, r in pts], C[name], dy=dy)
        a2.plot(xs, [r['queue_depth_mean'] for _, r in pts], '-o', color=C[name], lw=2, ms=5, label=name); labels(a2, xs, [r['queue_depth_mean'] for _, r in pts], C[name], dy=dy, fmt='{:.0f}')
    axes_block(a1, 'mean row latency, engine request to data back (ns)'); a1.set_ylim(0, 1200); a1.legend(frameon=False, fontsize=9)
    axes_block(a2, 'mean channel queue depth (requests waiting)'); a2.set_ylim(0, 55)
    fig.suptitle('Baseline kernel: what a row costs the channel as the block shrinks', fontsize=10)
    fig.tight_layout(); fig.savefig(out / (PRE + 'latency-queue-vs-block-baseline.png'), dpi=150); plt.close(fig)


def fig_channel_use(out):
    import importlib.util
    spec = importlib.util.spec_from_file_location('pc', str(Path(__file__).resolve().parent / 'plot_saf_channels.py')); pc = importlib.util.module_from_spec(spec)
    argv = sys.argv; sys.argv = ['x']; spec.loader.exec_module(pc); sys.argv = argv
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for tag, (name, _) in LISTS.items():
        xs, mean_w, max_w, mean_a, max_a = [], [], [], [], []
        for b in BLOCKS:
            f = RAWS / V / 'lsa' / 'step9' / f'8x8_B_{tag}_seed1_r64_baseline_stripe{b}/t0/saf.json'
            if not f.exists(): continue
            d = pc.load(str(f)); u = d['util']; ua = d['util_act']; xs.append(b)
            mean_w.append(100 * u.mean()); max_w.append(100 * u.max()); mean_a.append(100 * ua[ua > 0].mean()); max_a.append(100 * ua.max())
        a1.plot(xs, max_w, '-o', color=C[name], lw=2, ms=5, label=f'{name}, busiest channel'); labels(a1, xs, max_w, C[name], dy=7 if name == 'convoy' else -13)
        a1.plot(xs, mean_w, '--o', color=CL[name], lw=2, ms=5, label=f'{name}, mean channel')
        a2.plot(xs, max_a, '-o', color=C[name], lw=2, ms=5); labels(a2, xs, max_a, C[name], dy=7 if name == 'convoy' else -13)
        a2.plot(xs, mean_a, '--o', color=CL[name], lw=2, ms=5)
    for ax, yl, ttl in ((a1, 'bandwidth used / available (%)', 'over the whole step'), (a2, '', 'while the channel is active (first to last access)')):
        ax.axhline(100, color='#999', lw=0.8, ls=':'); axes_block(ax, yl); ax.set_ylim(0, 105); ax.set_title(ttl, fontsize=9.5)
    a1.legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.suptitle('Baseline kernel: channel utilisation by striping block (used over available bandwidth of a stacked channel)', fontsize=10)
    fig.tight_layout(); fig.savefig(out / (PRE + 'channel-use-vs-block-baseline.png'), dpi=150); plt.close(fig)


def fig_step_latency(out):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for tag, (name, _) in LISTS.items():
        pts = [(b, rec('baseline', tag, b)['span_ns'] / 1000) for b in BLOCKS if rec('baseline', tag, b)]
        xs, ys = zip(*pts); ax.plot(xs, ys, '-o', color=C[name], lw=2, ms=5, label=f'{name} list'); labels(ax, xs, ys, C[name], dy=-13 if name == 'uniform' else 7)
    axes_block(ax, 'latency of the decode step (us)'); ax.set_ylim(0, 130); ax.legend(frameon=False, fontsize=9, loc='lower left')
    ax.set_title('Baseline kernel: the step latency (first request to last merge) by striping block', fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / (PRE + 'step-latency-vs-block-baseline.png'), dpi=150); plt.close(fig)


def fig_replay(out):
    import csv
    f = out / 'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-activations-replay-vs-measured.csv'
    if not f.exists(): return
    rows = list(csv.DictReader(open(f)))
    for kinds, fname, title in (((('False', 'baseline kernel (K pass, then V pass)'),), 'activations-replay-vs-measured.png', 'Baseline kernel: measured activations against the in-order open-page replay of each channel\'s request sequence'),
                                ((('False', 'baseline kernel (K pass, then V pass)'), ('True', 'pair gather (K row and V row together)')), 'activations-replay-vs-measured-pair-gather.png', 'Measured activations against the in-order open-page replay, both dataflows')):
        fig, axes = plt.subplots(1, len(kinds), figsize=(5.4 * len(kinds) + 0.6, 3.9), sharey=True, squeeze=False); axes = axes[0]
        for ax, (kind, ttl) in zip(axes, kinds):
            for name, tag in (('uniform', 'lsa-iid'), ('convoy', 'lsa-convoy')):
                sel = [r for r in rows if r['pair'] == kind and tag in r['point']]
                xs = [int(r['point'].split('stripe')[1]) for r in sel]
                ax.plot(xs, [float(r['measured']) for r in sel], '-o', color=C[name], lw=2, ms=6, label=f'{name}, measured')
                ax.plot(xs, [float(r['in-order']) for r in sel], '--s', color=CL[name], lw=1.6, ms=5, label=f'{name}, replay')
            axes_block(ax, 'DRAM row activations per gathered 256 B row'); ax.set_ylim(0, 6.5)
            if len(kinds) > 1: ax.set_title(ttl, fontsize=9.5)
        axes[0].legend(frameon=False, fontsize=8.5, loc='upper left')
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(); fig.savefig(out / (PRE + fname), dpi=150); plt.close(fig)

def fig_group_lengths(out):
    """Histogram of the selected groups of consecutive tokens per list: bins [2^k, 2^(k+1) - 1], all 64 queries of the step,
    the window and the sinks excluded (they are read for every query and live elsewhere)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, (tag, (name, trace)) in zip(axes, LISTS.items()):
        d = TRACES / trace; m = json.loads((d / 'manifest.json').read_text())
        sel = np.load(d / 'selected.npy'); ln = np.load(d / 'lengths.npy')
        win, sink, ctx = m['lsa']['window'], m['lsa']['sink'], m['world']['context']
        lengths = []
        for q in range(sel.shape[0]):
            pos = np.sort(sel[q, :int(ln[q])]); pos = pos[pos >= 0]
            pos = pos[~((pos >= ctx + q + 1 - win) | (pos < sink))]
            for g in np.split(pos, np.where(np.diff(pos) != 1)[0] + 1): lengths.append(len(g))
        lengths = np.array(lengths); kmax = int(np.floor(np.log2(lengths.max())))
        bins = [(2 ** k, 2 ** (k + 1) - 1) for k in range(kmax + 1)]
        counts = [int(((lengths >= lo) & (lengths <= hi)).sum()) for lo, hi in bins]
        tokens = [int(lengths[(lengths >= lo) & (lengths <= hi)].sum()) for lo, hi in bins]
        x = np.arange(len(bins)); c = C[name]
        ax.bar(x, counts, color=c, width=0.7)
        for xi, n, tk in zip(x, counts, tokens):
            if n: ax.annotate(f'{n}\n{100 * tk / lengths.sum():.0f} %', (xi, n), textcoords='offset points', xytext=(0, 4), ha='center', fontsize=7.5, color='#333')
        ax.set_xticks(x); ax.set_xticklabels([f'{lo}' if lo == hi else f'{lo}-{hi}' for lo, hi in bins], fontsize=8)
        ax.set_xlabel('group length: consecutive selected tokens (bins of powers of two)'); ax.grid(True, axis='y', color='#e6e6e6', lw=0.6)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.set_title(f'{name} list\n{len(lengths)} groups over the 64 queries, {len(lengths) // 64} per query, {lengths.mean():.0f} tokens on average', fontsize=9.5)
    axes[0].set_ylabel('number of groups (all 64 queries of the step)')
    axes[0].set_ylim(0, max(a.get_ylim()[1] for a in axes) * 1.12)
    fig.suptitle('How the 4096 selected tokens of a query are grouped into consecutive positions (window and sinks excluded);\nabove each bar: the number of groups, and the share of the selected tokens they hold', fontsize=10, y=0.995)
    fig.tight_layout(); fig.savefig(out / 'stage9_bar_8x8-3D_MulticastQuery_uniform-convoy_64req-selected-group-lengths.png', dpi=150); plt.close(fig)


def fig_region_hits(out):
    """Tokens served per opening of an 8 KiB region (the eight pages), from the replay: a region holds 16 tokens, so 16 is the
    maximum (one pass over a full region); every activation is one eighth of a region opening, so the value is
    4 / (activations per 256 B row). Left: by striping block, the replay estimate as lines and the measured value as markers,
    with the one-pass bound b and the two-pass bound b/2. Right: the measured row latency against the tokens per opening."""
    import csv
    f = out / 'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-activations-replay-vs-measured.csv'
    if not f.exists(): return
    rows = [r for r in csv.DictReader(open(f)) if r['pair'] == 'False']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0))
    for name, tag in (('uniform', 'lsa-iid'), ('convoy', 'lsa-convoy')):
        sel = sorted([r for r in rows if tag in r['point']], key=lambda r: -int(r['point'].split('stripe')[1]))
        xs = [int(r['point'].split('stripe')[1]) for r in sel]
        est = [4 / float(r['in-order']) for r in sel]; meas = [4 / float(r['measured']) for r in sel]
        a1.plot(xs, est, '-', color=C[name], lw=2, label=f'{name}, replay (compile time)')
        a1.plot(xs, meas, 'o', color=C[name], ms=6, label=f'{name}, from the measured activations')
        labels(a1, xs, est, C[name], dy=7 if name == 'convoy' else -13, fmt='{:.1f}')
        lat = [rec('baseline', tag, b)['lat_mean'] for b in xs]
        a2.plot(meas, lat, '-o', color=C[name], lw=2, ms=6, label=name)
        for x, y, b in zip(meas, lat, xs): a2.annotate(f'b = {b}', (x, y), textcoords='offset points', xytext=(6, 6 if name == 'uniform' else -13), fontsize=7.5, color=C[name])
    a1.plot(BLOCKS, BLOCKS, ':', color='#888', lw=1.2); a1.text(5.6, 9.6, 'one pass over the block: b', fontsize=7.5, color='#666', ha='center', rotation=-36)
    a1.plot(BLOCKS, [b / 2 for b in BLOCKS], ':', color='#888', lw=1.2); a1.text(2.4, 1.9, 'K pass and V pass, pages\nclosed in between: b / 2', fontsize=7.5, color='#666', ha='center', rotation=-22)
    axes_block(a1, 'tokens served per opening of an 8 KiB region (max 16)'); a1.set_ylim(0, 17); a1.legend(frameon=False, fontsize=8, loc='upper right')
    a1.set_title('Baseline kernel: entries served by one opening of the eight pages', fontsize=9.5)
    a2.set_xscale('log', base=2); a2.set_xticks([1, 2, 4, 8, 16]); a2.set_xticklabels(['1', '2', '4', '8', '16'])
    a2.set_xlabel('tokens served per region opening (measured)'); a2.set_ylabel('mean row latency, engine request to data back (ns)')
    a2.set_ylim(0, 1200); a2.grid(True, color='#e6e6e6', lw=0.6); a2.legend(frameon=False, fontsize=9)
    for s in ('top', 'right'): a2.spines[s].set_visible(False)
    a2.set_title('The row latency follows the entries per opening', fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / (PRE + 'tokens-per-region-opening.png'), dpi=150); plt.close(fig)


def fig_placement(out):
    """Round-robin against random block placement, from the replay: the skew and the tokens served per region opening by
    striping block, both lists (the striped estimate equals the recorded run; the random one uses the harness's random
    placement mode, seed 0)."""
    import csv
    fs = {k: out / f'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-placement-{k}-replay.csv' for k in ('striped', 'random', 'permuted-rounds')}
    fs = {k: f for k, f in fs.items() if f.exists()}
    if 'striped' not in fs: return
    data = {k: list(csv.DictReader(open(f))) for k, f in fs.items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    names = {'striped': 'round robin (block i on channel i mod 64)', 'random': 'random (hashed channel per block)', 'permuted-rounds': 'permuted rounds (each 64 blocks in a random order)'}
    styles = {'striped': ('-', 'o', 2.2), 'random': ('--', 's', 1.6), 'permuted-rounds': (':', '^', 1.8)}
    for name, tag in (('uniform', 'lsa-iid'), ('convoy', 'lsa-convoy')):
        for k in fs:
            ls, mk, lw = styles[k]; col = C[name] if k == 'striped' else CL[name]
            sel = sorted([r for r in data[k] if tag in r['point']], key=lambda r: -int(r['point'].split('stripe')[1]))
            xs = [int(r['point'].split('stripe')[1]) for r in sel]
            sk = [float(r['skew']) for r in sel]; tpo = [4 / float(r['in-order']) for r in sel]
            a1.plot(xs, sk, ls, color=col, marker=mk, lw=lw, ms=5, label=f'{name}, {names[k]}')
            a2.plot(xs, tpo, ls, color=col, marker=mk, lw=lw, ms=5, label=f'{name}, {names[k]}')
            if k == 'striped': labels(a1, xs, sk, col, dy=7 if name == 'convoy' else -13, fmt='{:.2f}'); labels(a2, xs, tpo, col, dy=7 if name == 'convoy' else -13, fmt='{:.1f}')
    a1.axhline(1.0, color='#999', lw=0.8, ls=':')
    axes_block(a1, 'workload skew S (busiest channel rows / mean)'); a1.set_ylim(0.95, 1.75); a1.legend(frameon=False, fontsize=6.8, loc='upper right')
    axes_block(a2, 'tokens served per opening of an 8 KiB region (max 16)'); a2.set_ylim(0, 17)
    a1.set_title('Skew: how the blocks are dealt to the channels', fontsize=9.5); a2.set_title('Locality: entries served per opened region (replay)', fontsize=9.5)
    fig.suptitle('Block placement: round robin, random, permuted rounds; baseline kernel, both lists (compile-time replay; labels: round robin)', fontsize=10)
    fig.tight_layout(); fig.savefig(out / (PRE + 'placement-round-robin-vs-random.png'), dpi=150); plt.close(fig)


def fig_hit_sources(out):
    """What opened the page a request hits: stacked shares of the page accesses by striping block, one panel per list,
    one figure per placement (round robin, random), from the replay's classification."""
    import csv
    kinds = ['miss (page opened)', 'hit: the previous request, the next token of the same block', 'hit: the previous request, another block of the same region',
             'hit: opened earlier in the same pass', 'hit: opened by the other pass of the batch', 'hit: opened by an earlier batch or job']
    short = ['page opened (miss)', 'hit: previous request, next token of the block', 'hit: previous request, other block of the region',
             'hit: earlier request of the pass', 'hit: the other pass of the batch', 'hit: an earlier batch or job']
    cols = ['#d9d9d9', '#1f5fa8', '#7fb2e5', '#b3541e', '#e8a877', '#6a6a6a']
    for placement, label in (('round-robin', 'round-robin placement (block i on channel i mod 64)'), ('random', 'random placement (hashed channel per block, seed 0)'), ('permuted-rounds', 'permuted rounds (each 64 blocks dealt in a random order, seed 0)')):
        f = out / f'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-page-hit-sources-{placement}.csv'
        if not f.exists(): continue
        rows = list(csv.DictReader(open(f)))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, (name, tag) in zip(axes, (('uniform', 'lsa-iid'), ('convoy', 'lsa-convoy'))):
            sel = sorted([r for r in rows if tag in r['point']], key=lambda r: -int(r['point'].split('stripe')[1]))
            xs = np.arange(len(sel)); bottom = np.zeros(len(sel))
            for k, s, c in zip(kinds, short, cols):
                v = np.array([float(r[k]) for r in sel]); ax.bar(xs, v, bottom=bottom, color=c, width=0.7, label=s)
                for x, b0, h in zip(xs, bottom, v):
                    if h >= 6: ax.text(x, b0 + h / 2, f'{h:.0f} %', ha='center', va='center', fontsize=7.5, color='white' if c in ('#1f5fa8', '#b3541e', '#6a6a6a') else '#222')
                bottom += v
            ax.set_xticks(xs); ax.set_xticklabels([r['point'].split('stripe')[1] for r in sel]); ax.set_xlabel('striping block (tokens kept together on one channel)')
            ax.set_title(f'{name} list', fontsize=9.5); ax.set_ylim(0, 100)
            for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        axes[0].set_ylabel('share of the page accesses (%)'); axes[1].legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(-0.1, -0.16), ncol=3)
        fig.suptitle(f'What opened the page a request finds: {label}, baseline kernel', fontsize=10)
        fig.tight_layout(); fig.savefig(out / (PRE + f'page-hit-sources-{placement}.png'), dpi=150, bbox_inches='tight'); plt.close(fig)


def fig_placement_schemes(out):
    """Every placement scheme of the study note's section 4.6: the skew by striping block, one panel per list (absolute), and
    the same relative to round-robin (a second figure), from the collected replay table."""
    import csv
    f = out / 'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-placement-schemes-replay.csv'
    if not f.exists(): return
    rows = list(csv.DictReader(open(f)))
    order = ['round robin', 'rotation by 1 per round', 'rotation by 3', 'rotation by 17', 'rotation by 32', 'XOR hash of the round bits', 'permuted rounds', 'random']
    style = {'round robin': ('#111111', '-', 'o', 2.6), 'rotation by 1 per round': ('#9ecae1', '-', 'v', 1.4), 'rotation by 3': ('#6baed6', '-', '^', 1.4),
             'rotation by 17': ('#3182bd', '-', '<', 1.4), 'rotation by 32': ('#08519c', '-', '>', 1.4), 'XOR hash of the round bits': ('#7b3294', '--', 'D', 1.4),
             'permuted rounds': ('#e08214', ':', 's', 1.8), 'random': ('#ca0020', '--', 'x', 1.4)}
    for relative in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
        for ax, lst in zip(axes, ('uniform', 'convoy')):
            rr = {int(r['block']): float(r['skew']) for r in rows if r['scheme'] == 'round robin' and r['list'] == lst}
            for s in order:
                sel = sorted([r for r in rows if r['scheme'] == s and r['list'] == lst], key=lambda r: -int(r['block']))
                xs = [int(r['block']) for r in sel]; ys = [float(r['skew']) / (rr[int(r['block'])] if relative else 1.0) for r in sel]
                c, ls, mk, lw = style[s]
                ax.plot(xs, ys, ls, color=c, marker=mk, lw=lw, ms=5 if s != 'round robin' else 6, label=s, zorder=3 if s == 'round robin' else 2)
            if relative:
                ax.axhline(1.0, color='#111111', lw=1.0); ax.text(1.0, 1.005, 'round robin', fontsize=7.5, color='#111', ha='right', va='bottom', transform=ax.get_yaxis_transform())
                axes_block(ax, 'skew relative to round robin (above 1: worse)'); ax.set_ylim(0.75, 1.45)
            else:
                ax.axhline(1.0, color='#999', lw=0.8, ls=':'); axes_block(ax, 'workload skew S (busiest channel rows / mean)'); ax.set_ylim(0.95, 1.95)
            ax.set_title(f'{lst} list', fontsize=9.5)
        axes[1].legend(frameon=False, fontsize=7.5, loc='upper right', ncol=2)
        fig.suptitle('Placement schemes against round-robin: the skew by striping block (compile-time replay)' + (', relative to round-robin' if relative else ''), fontsize=10)
        fig.tight_layout(); fig.savefig(out / (PRE + ('placement-schemes-skew-relative.png' if relative else 'placement-schemes-skew.png')), dpi=150); plt.close(fig)


def fig_layouts(out):
    """Round two, predicted: the tokens served per opened region for the layouts at 16, 8 and 4 tokens, one panel per list."""
    import csv
    f = out / 'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-layouts-replay.csv'
    if not f.exists(): return
    rows = list(csv.DictReader(open(f)))
    names = {'interleaved': 'interleaved {k v k v ...}', 'attached': 'attached {k k ... v v ...} in the block', 'detachedfar': 'detached: all K, then all V (same banks, other rows)',
             'detached8k': 'detached by 8 KiB (K and V in different bank groups)', 'detached64k': 'detached by 64 KiB (K and V in different banks)'}
    style = {'interleaved': ('#111111', '-', 'o', 2.6), 'attached': ('#1f5fa8', '--', 's', 1.6), 'detachedfar': ('#ca0020', '-', 'D', 1.6), 'detached8k': ('#e08214', ':', '^', 1.6), 'detached64k': ('#7b3294', ':', 'v', 1.6)}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, lst in zip(axes, ('uniform', 'convoy')):
        for k, lab in names.items():
            sel = sorted([r for r in rows if r['layout'] == k and r['list'] == lst], key=lambda r: -int(r['block']))
            if not sel: continue
            xs = [int(r['block']) for r in sel]; ys = [4 / float(r['replay']) for r in sel]; c, ls, mk, lw = style[k]
            ax.plot(xs, ys, ls, color=c, marker=mk, lw=lw, ms=6 if k == 'interleaved' else 5, label=lab, zorder=3 if k == 'interleaved' else 2)
            if k in ('interleaved', 'detachedfar'): labels(ax, xs, ys, c, dy=7 if k == 'interleaved' else -13, fmt='{:.1f}')
        ax.set_xscale('log', base=2); ax.set_xticks([16, 8, 4]); ax.set_xticklabels(['16', '8', '4']); ax.invert_xaxis()
        ax.set_xlabel('striping block (tokens kept together on one channel)'); ax.grid(True, color='#e6e6e6', lw=0.6); ax.set_ylim(0, 17)
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax.set_title(f'{lst} list', fontsize=9.5)
    axes[0].set_ylabel('tokens served per opening of an 8 KiB region (max 16)'); axes[1].legend(frameon=False, fontsize=7.5, loc='upper right')
    fig.suptitle('Round two, predicted by the replay: the KV layouts, baseline dataflow (K pass, then V pass)', fontsize=10)
    fig.tight_layout(); fig.savefig(out / 'stage9_line_8x8-3D_MulticastQuery_uniform-convoy_64req-layouts-tokens-per-region-opening-replay.png', dpi=150); plt.close(fig)


def fig_locality_to_step(out):
    """The measured relation between the locality (tokens served per opened region) and the step: the step latency and the
    aggregate bandwidth against the tokens per opening, baseline kernel, both lists, the points labelled by their block."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0))
    for tag, (name, _) in LISTS.items():
        pts = [(b, rec('baseline', tag, b)) for b in BLOCKS if rec('baseline', tag, b)]
        tpo = [4 / r['act_per_entry'] for _, r in pts]; lat = [r['span_ns'] / 1000 for _, r in pts]; bw = [r['agg_gbps'] for _, r in pts]
        a1.plot(tpo, lat, '-o', color=C[name], lw=2, ms=6, label=name); a2.plot(tpo, bw, '-o', color=C[name], lw=2, ms=6, label=name)
        for x, y1, y2, (b, _) in zip(tpo, lat, bw, pts):
            a1.annotate(f'b = {b}', (x, y1), textcoords='offset points', xytext=(6, 6 if name == 'uniform' else -13), fontsize=7.5, color=C[name])
            a2.annotate(f'b = {b}', (x, y2), textcoords='offset points', xytext=(6, 6 if name == 'uniform' else -13), fontsize=7.5, color=C[name])
    for ax, yl, ttl in ((a1, 'latency of the decode step (us)', 'the step latency'), (a2, 'aggregate DRAM bandwidth over the step (GB/s)', 'the aggregate bandwidth')):
        ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(['1', '2', '4', '8', '16'])
        ax.set_xlabel('tokens served per opening of an 8 KiB region (measured)'); ax.set_ylabel(yl); ax.grid(True, color='#e6e6e6', lw=0.6)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.set_title(f'Locality against {ttl}', fontsize=9.5)
    a1.set_ylim(0, 130); a2.set_ylim(0, 1900); a1.legend(frameon=False, fontsize=9)
    fig.suptitle('Baseline kernel: what the entries per opened region do to the step (the skew moves the points along the curve too)', fontsize=10)
    fig.tight_layout(); fig.savefig(out / (PRE + 'locality-to-step.png'), dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_schematic(out); fig_skew(out)
    fig_rate(out, [('baseline', 'baseline kernel', C, '-')], 'rate-vs-block-baseline.png', 'Baseline kernel (no units): aggregate DRAM rate by striping block, 8x8, 64 requesters')
    fig_act(out, [('baseline', 'baseline kernel', C, '-')], 'activations-vs-block-baseline.png', 'Baseline kernel: row activations per gathered row, with the page arithmetic',
            [(4, 'one pass: 4/b'), (8, 'two passes (K, then V): 8/b')])
    fig_latency(out); fig_channel_use(out); fig_step_latency(out); fig_replay(out); fig_group_lengths(out); fig_region_hits(out); fig_placement(out); fig_hit_sources(out); fig_placement_schemes(out); fig_layouts(out); fig_locality_to_step(out)
    fig_rate(out, [('baseline', 'baseline kernel', C, '-'), ('pair-gather', 'pair gather', CL, '--')], 'rate-vs-block-baseline-vs-pair.png', 'Baseline kernel against the pair gather: aggregate DRAM rate by striping block')
    fig_act(out, [('baseline', 'baseline kernel', C, '-'), ('pair-gather', 'pair gather', CL, '--')], 'activations-vs-block-baseline-vs-pair.png', 'Baseline kernel against the pair gather: row activations per gathered row', [(4, 'one pass: 4/b')])
    print('wrote', len(list(out.glob('stage9_*striping*'))) + 1, 'figures to', out)


if __name__ == '__main__':
    main()
