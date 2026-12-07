#!/usr/bin/env python3
"""Paper-format figures of the striping-block study (PDF, double-column width, 8-9 pt type) for paper_draft: the selected
groups of consecutive tokens, the KV layout and the 8 KiB region, skew and bandwidth by block, the page-hit sources, and the
serving efficiency (tokens per opening, step latency). Same data and tools as plot_saf_stripe_readme.py; written to
experiments/sparse_attention_framework/step9_control/paper/ and copied to paper_draft/figures/ by hand.
Usage: plot_saf_stripe_paper.py --out DIR"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_saf_stripe_pair import TRACES, LISTS, skew
from plot_saf_stripe_readme import rec, C, CL, BLOCKS
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'pdf.fonttype': 42})
W = 7.1
REC = Path(__file__).resolve().parents[1] / 'sparse_attention_framework' / 'step9_control'


def clean(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(True, color='#e6e6e6', lw=0.5)


def block_axis(ax, blocks=BLOCKS):
    ax.set_xscale('log', base=2); ax.set_xticks(blocks); ax.set_xticklabels([str(b) for b in blocks]); ax.invert_xaxis()
    ax.set_xlabel('striping block $b$ (tokens per channel block)')


def fig_groups(out):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    for ax, (tag, (name, trace)) in zip(axes, LISTS.items()):
        d = TRACES / trace; m = json.loads((d / 'manifest.json').read_text()); sel = np.load(d / 'selected.npy'); ln = np.load(d / 'lengths.npy')
        win, sink, ctx = m['lsa']['window'], m['lsa']['sink'], m['world']['context']; lengths = []
        for q in range(sel.shape[0]):
            pos = np.sort(sel[q, :int(ln[q])]); pos = pos[pos >= 0]; pos = pos[~((pos >= ctx + q + 1 - win) | (pos < sink))]
            lengths += [len(g) for g in np.split(pos, np.where(np.diff(pos) != 1)[0] + 1)]
        lengths = np.array(lengths); kmax = int(np.floor(np.log2(lengths.max()))); bins = [(2 ** k, 2 ** (k + 1) - 1) for k in range(2, kmax + 1)]
        counts = [int(((lengths >= lo) & (lengths <= hi)).sum()) for lo, hi in bins]; tokens = [int(lengths[(lengths >= lo) & (lengths <= hi)].sum()) for lo, hi in bins]
        x = np.arange(len(bins)); ax.bar(x, counts, color=C[name], width=0.7)
        for xi, n, tk in zip(x, counts, tokens):
            if n: ax.annotate(f'{100 * tk / lengths.sum():.0f} %', (xi, n), textcoords='offset points', xytext=(0, 2), ha='center', fontsize=6.5, color='#333')
        ax.set_xticks(x); ax.set_xticklabels([f'{lo}--{hi}' for lo, hi in bins], fontsize=6.5); ax.set_xlabel('consecutive selected tokens per group'); clean(ax)
        ax.set_title(f'{name}: {len(lengths) // 64} groups per query, {lengths.mean():.0f} tokens on average')
    axes[0].set_ylabel('groups over the 64 queries'); fig.tight_layout(); fig.savefig(out / 'stripe_groups.pdf'); plt.close(fig)


def fig_layout(out):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.1), gridspec_kw={'height_ratios': [1, 1.1]})
    a1.set_xlim(0, 100); a1.set_ylim(0, 10); a1.axis('off')
    a1.text(0, 9.0, 'the context (1M tokens, position order) cut into blocks of $b$ tokens: block $i$ goes to channel $i$ mod 64', fontsize=7.5)
    for i in range(10):
        x = 2 + i * 9.4; a1.add_patch(Rectangle((x, 5.0), 8.6, 2.6, facecolor=['#dce9f7', '#fbe3d2'][i % 2], edgecolor='#555', lw=0.6))
        a1.text(x + 4.3, 6.3, f'blk {i}', ha='center', va='center', fontsize=6.8)
        a1.annotate('', xy=(x + 4.3, 2.2), xytext=(x + 4.3, 4.9), arrowprops=dict(arrowstyle='->', color='#777', lw=0.6))
        a1.text(x + 4.3, 1.2, f'ch {i}', ha='center', fontsize=7)
    a1.text(96.5, 6.3, '...', fontsize=9, ha='center'); a1.text(96.5, 1.2, '...', fontsize=9, ha='center')
    a2.set_xlim(0, 100); a2.set_ylim(0, 10); a2.axis('off')
    a2.text(0, 9.2, 'inside a channel: a 16-token block is 8 KiB contiguous (k$_0$ v$_0$ k$_1$ v$_1$ ..., 256 B rows), dealt in 32 B units over 8 bank pairs', fontsize=7.5)
    for j in range(16):
        x = 2 + j * 5.9; a2.add_patch(Rectangle((x, 5.6), 5.3, 2.3, facecolor='#dce9f7' if (j // 2) % 2 == 0 else '#c7dcf2', edgecolor='#555', lw=0.6))
        a2.text(x + 2.65, 6.75, f'{"k" if j % 2 == 0 else "v"}$_{{{j // 2}}}$', ha='center', va='center', fontsize=7)
    a2.text(2, 4.6, 'a 256 B row has one unit in every pair; a bank keeps one open 1 KiB page, so the 8 open pages cover exactly this region', fontsize=7, color='#333')
    for j in range(8):
        x = 2 + j * 11.9; a2.add_patch(Rectangle((x, 1.2), 11.0, 2.4, facecolor='#f3f3f3', edgecolor='#777', lw=0.6))
        a2.text(x + 5.5, 2.4, 'pair %d\nPC %d, BG %d\n1 KiB page' % (j, j // 4, j % 4), ha='center', va='center', fontsize=6.3)
    a2.text(2, 0.1, 'one pass over a block of $b$ tokens: 8 openings for $2b$ rows, $4/b$ per row; K rows then V rows, pages closed in between: $8/b$', fontsize=7, color='#333')
    fig.tight_layout(); fig.savefig(out / 'stripe_layout.pdf'); plt.close(fig)


def fig_skew_bw(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.4))
    data = {name: ([skew(TRACES / trace, 64, 64, b) for b in BLOCKS], [rec('baseline', tag, b)['agg_gbps'] for b in BLOCKS]) for tag, (name, trace) in LISTS.items()}
    for name, (s, bw) in data.items():
        other = [n for n in data if n != name][0]
        a1.plot(BLOCKS, s, '-o', color=C[name], lw=1.6, ms=4, label=name); a2.plot(BLOCKS, bw, '-o', color=C[name], lw=1.6, ms=4, label=name)
        for i, (b, v) in enumerate(zip(BLOCKS, s)): a1.annotate(f'{v:.2f}', (b, v), textcoords='offset points', xytext=(0, 5 if v >= data[other][0][i] else -10), ha='center', fontsize=6.5, color=C[name])
        for i, (b, v) in enumerate(zip(BLOCKS, bw)): a2.annotate(f'{v:.0f}', (b, v), textcoords='offset points', xytext=(0, 5 if v >= data[other][1][i] else -10), ha='center', fontsize=6.5, color=C[name])
    a1.axhline(1, color='#999', lw=0.6, ls=':'); block_axis(a1); a1.set_ylabel('skew $S$ (busiest channel / mean)'); a1.set_ylim(0.95, 1.75); a1.legend(frameon=False); clean(a1)
    block_axis(a2); a2.set_ylabel('aggregate DRAM bandwidth (GB/s)'); a2.set_ylim(0, 1900); clean(a2)
    a1.set_title('(a) workload skew, offline from the lists'); a2.set_title('(b) bandwidth over the decode step, measured')
    fig.tight_layout(); fig.savefig(out / 'stripe_skew_bw.pdf'); plt.close(fig)


def fig_hits(out):
    rows = list(csv.DictReader(open(REC / 'stage9_table_8x8-3D_MulticastQuery_uniform-convoy_64req-striping-page-hit-sources-round-robin.csv')))
    kinds = [('hit: the previous request, the next token of the same block', 'hit, next token of the block', '#1f5fa8'),
             ('hit: the previous request, another block of the same region', 'hit, another block of the region', '#7fb2e5'),
             (None, 'hit, other sources', '#e8a877'), ('miss (page opened)', 'miss, page opened', '#c8c8c8')]
    others = ['hit: opened earlier in the same pass', 'hit: opened by the other pass of the batch', 'hit: opened by an earlier batch or job']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True, gridspec_kw={'wspace': 0.08, 'left': 0.07, 'right': 0.99, 'top': 0.9, 'bottom': 0.3})
    for ax, (name, tag) in zip(axes, (('uniform', 'lsa-iid'), ('convoy', 'lsa-convoy'))):
        sel = sorted([r for r in rows if tag in r['point']], key=lambda r: -int(r['point'].split('stripe')[1])); xs = np.arange(len(sel)); bottom = np.zeros(len(sel))
        for key, lab, col in kinds:
            v = np.array([sum(float(r[k]) for k in others) if key is None else float(r[key]) for r in sel]); ax.bar(xs, v, bottom=bottom, color=col, width=0.7, label=lab)
            for x, b0, h in zip(xs, bottom, v):
                if h >= 7: ax.text(x, b0 + h / 2, f'{h:.0f} %', ha='center', va='center', fontsize=6.5, color='white' if col == '#1f5fa8' else '#222')
            bottom += v
        ax.set_xticks(xs); ax.set_xticklabels([r['point'].split('stripe')[1] for r in sel]); ax.set_xlabel('striping block $b$ (tokens per channel block)'); ax.set_title(f'{name} list'); ax.set_ylim(0, 100)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    axes[0].set_ylabel('share of page accesses (%)'); axes[1].legend(frameon=False, loc='upper center', bbox_to_anchor=(-0.04, -0.26), ncol=4)
    fig.savefig(out / 'stripe_hits.pdf', bbox_inches='tight'); plt.close(fig)


def fig_efficiency(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.4))
    for tag, (name, _) in LISTS.items():
        tpo = [4 / rec('baseline', tag, b)['act_per_entry'] for b in BLOCKS]; lat = [rec('baseline', tag, b)['span_ns'] / 1000 for b in BLOCKS]
        a1.plot(BLOCKS, tpo, '-o', color=C[name], lw=1.6, ms=4, label=name); a2.plot(BLOCKS, lat, '-o', color=C[name], lw=1.6, ms=4, label=name)
        for b, v in zip(BLOCKS, tpo): a1.annotate(f'{v:.1f}', (b, v), textcoords='offset points', xytext=(0, 5 if name == 'convoy' else -10), ha='center', fontsize=6.5, color=C[name])
        for b, v in zip(BLOCKS, lat): a2.annotate(f'{v:.0f}', (b, v), textcoords='offset points', xytext=(0, 5 if name == 'convoy' else -10), ha='center', fontsize=6.5, color=C[name])
    a1.plot(BLOCKS, BLOCKS, ':', color='#888', lw=0.9); a1.text(5.3, 9.2, 'one pass: $b$', fontsize=6.5, color='#666', rotation=-40, ha='center')
    a1.plot(BLOCKS, [b / 2 for b in BLOCKS], ':', color='#888', lw=0.9); a1.text(2.1, 1.65, 'two passes: $b/2$', fontsize=6.5, color='#666', rotation=-27, ha='center')
    block_axis(a1); a1.set_ylabel('tokens served per 8 KiB region opening'); a1.set_ylim(0, 17); a1.legend(frameon=False, loc='upper right'); clean(a1)
    block_axis(a2); a2.set_ylabel('decode step latency ($\\mu$s)'); a2.set_ylim(0, 130); clean(a2)
    a1.set_title('(a) entries served per opened region, measured'); a2.set_title('(b) latency of the decode step, measured')
    fig.tight_layout(); fig.savefig(out / 'stripe_efficiency.pdf'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_groups(out); fig_layout(out); fig_skew_bw(out); fig_hits(out); fig_efficiency(out); print('wrote 5 figures to', out)


if __name__ == '__main__':
    main()
