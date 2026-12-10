#!/usr/bin/env python3
"""Paper-format figures of the cluster and its communication protocol (PDF, 7.1 in wide for figure*, 3.4 in for a one-column
figure, 7-8 pt type) for paper_draft section "The Cluster and Its Communication Protocol": the cluster in three planes
(protocol_cluster), the two wake paths (protocol_wakeup), one job between a requester and an owner (protocol_job). No data:
the design agreed in the knowledge-base note DISCUSSION_2026-12-08_unit-communication-protocol.md. Written to
experiments/sparse_attention_framework/protocol/paper/ and copied to paper_draft/figures/.
Usage: plot_protocol_paper.py --out DIR"""
import argparse
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42, 'font.family': 'sans-serif'})
W2, W1 = 7.1, 3.4
C_TXT, C_SYNC, C_CORE, C_DATA, C_MEM, C_EVT, C_GRP, C_DT = '#333333', '#e07b1a', '#1f5fa8', '#2a8c3f', '#cfd4da', '#b5302a', '#f4f5f7', '#6e7781'


def box(ax, x, y, w, h, text, fc, tc='white', fs=6.4, ec=None, lw=0.6, style='round,pad=0.08', align='center', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec or fc, lw=lw))
    kw = dict(fontsize=fs, color=tc, linespacing=1.15, fontweight='bold' if bold else 'normal')
    if align == 'center': ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', **kw)
    else: ax.text(x + 0.6, y + h - 0.6, text, ha='left', va='top', **kw)


def group(ax, x, y, w, h, title, fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc=C_GRP, ec='#c9cdd3', lw=0.6))
    ax.text(x + 0.6, y + h - 0.9, title, fontsize=fs, fontweight='bold', color=C_TXT, va='center')


def arrow(ax, p, q, color, ls='-', style='-|>', lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls, shrinkA=0.3, shrinkB=0.3,
                                 connectionstyle=f'arc3,rad={rad}'))


def poly(ax, pts, color, ls='-', lw=0.9, style='-|>'):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls))
    arrow(ax, pts[-2], pts[-1], color, ls=ls, style=style, lw=lw)


def step(ax, x, y, n, r=0.9, fs=5.6):
    ax.add_patch(plt.Circle((x, y), r, fc='white', ec=C_TXT, lw=0.6, zorder=5)); ax.text(x, y, str(n), ha='center', va='center', fontsize=fs, color=C_TXT, zorder=6)


def fig_cluster(out):
    fig = plt.figure(figsize=(W2, 3.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 45); ax.axis('off')
    box(ax, 27, 41, 46, 3.2, "NoC router  (local port: the scoreboard's windows and the TCDM)", C_MEM, tc=C_TXT, fs=6.2)
    # control plane
    group(ax, 1, 14.5, 36, 24.5, 'Cluster sync unit (control plane)')
    box(ax, 2.2, 28, 33.6, 8.6, 'Scoreboard: holds and compares, composes nothing\nnamed counters, one per completion kind\n'
        'ring ports: push and pop counts\none event line per core, with wait conditions\nNoC windows: request pushes, remote increments', C_SYNC, fs=5.7, align='left')
    box(ax, 2.2, 17, 16, 9.6, 'Control core (owner role)\nthin Snitch core; woken by\nthe job request queue;\ncomposes the job\'s blocks\nand descriptor, sleeps', C_CORE, fs=5.6)
    box(ax, 19.8, 17, 16, 9.6, 'Control core (requester)\nthin Snitch core; woken by\nthe partial request queue;\ncomposes the pull and\nthe merge task, sleeps', C_CORE, fs=5.6)
    ax.text(2.2, 15.6, 'a control core composes and sleeps; it never waits on an engine', fontsize=5.4, color=C_TXT, va='center')
    # data plane
    group(ax, 42, 14.5, 57, 24.5, 'Data plane')
    box(ax, 43.5, 33.2, 16.5, 3.6, 'DMA engine 1\ngathers from the channel', C_DATA, fs=5.6)
    box(ax, 61.5, 33.2, 16.5, 3.6, 'DMA engine 2\ncluster-to-cluster pulls', C_DATA, fs=5.6)
    box(ax, 43.5, 29, 16.5, 3.6, 'Tensor unit\nGEMMs; merge sum', C_DATA, fs=5.6)
    box(ax, 61.5, 29, 16.5, 3.6, 'Transpose engine', C_DATA, fs=5.6)
    box(ax, 43.5, 26.6, 34.5, 1.9, 'port per engine: command buffer + comparators', '#e3e7ec', tc=C_TXT, fs=5.4)
    box(ax, 43.5, 16, 34.5, 9.4, '8 vector PEs (Snitch + Spatz): softmax, rescale, merge\nsleep in wfi; woken by their event line;\n'
        'read the identity, then the job descriptor;\nderive batch, slot, rows from their own counts;\nincrement a named counter when done', C_CORE, fs=5.6)
    ax.text(80, 36.6, 'a data-plane unit never\nwaits on a core: its port\ncompares the counters\nand starts its command', fontsize=5.4, color=C_TXT, va='top')
    ax.text(80, 25.2, 'three channels to a PE:\nthe descriptor (what),\nthe event line (when),\nits counter (done)', fontsize=5.4, color=C_TXT, va='top')
    # memory
    group(ax, 1, 4.6, 98, 8.6, 'Memory')
    box(ax, 2.2, 5.4, 64, 6.4, 'L1 TCDM\nrings: job requests, partial requests, job descriptors, command templates (counts in the scoreboard)\n'
        'dispatch tables; landing slots (list, query, pulled partials); data buffers (K, V, scores, outputs)', C_MEM, tc=C_TXT, fs=5.5, align='left')
    box(ax, 68, 5.4, 30, 6.4, 'DRAM channel of this cluster\n(the striped KV cache it owns;\nthe gather target of DMA engine 1)', C_MEM, tc=C_TXT, fs=5.6)
    # arrows
    arrow(ax, (36, 41), (22, 36.6), C_SYNC)
    arrow(ax, (64, 41), (70, 36.8), C_DATA, style='<|-|>')
    arrow(ax, (35.8, 35), (43.5, 35), C_SYNC)
    poly(ax, [(43.5, 27.5), (40, 27.5), (40, 33.5), (35.8, 33.5)], C_DATA, ls='--')
    poly(ax, [(43.5, 22), (40, 22), (40, 27.5)], C_DATA, ls='--', style='-')
    arrow(ax, (8, 28), (8, 26.6), C_EVT); arrow(ax, (27, 28), (27, 26.6), C_EVT)
    poly(ax, [(35.8, 30.5), (38.5, 30.5), (38.5, 20.5), (43.5, 20.5)], C_EVT)
    arrow(ax, (8, 17), (8, 11.8), C_CORE); arrow(ax, (27, 17), (27, 11.8), C_CORE)
    arrow(ax, (52, 11.8), (52, 16), C_CORE)
    arrow(ax, (70, 11.8), (70, 26.6), C_DATA)
    arrow(ax, (75, 11.8), (75, 29), C_DT, style='<|-|>')
    poly(ax, [(98.3, 11.8), (98.3, 38.2), (51.5, 38.2), (51.5, 36.8)], C_DT); arrow(ax, (98.3, 13.5), (98.3, 11.8), C_DT)
    items = [(C_SYNC, '-', 'counter broadcast; windows into the scoreboard'), (C_EVT, '-', 'event lines (wake-up of a core)'), (C_DATA, '--', 'completions increment a counter'),
             (C_DATA, '-', 'command blocks fetched; data over the NoC'), (C_CORE, '-', 'descriptors and blocks written and read'), (C_DT, '-', 'data between memory and engines')]
    for k, (c, ls, t) in enumerate(items):
        x = 1.5 + (k % 3) * 33; y = 2.9 - (k // 3) * 1.6
        ax.add_line(Line2D([x, x + 1.8], [y, y], color=c, lw=1.2, ls=ls)); ax.text(x + 2.3, y, t, fontsize=5.3, color=C_TXT, va='center')
    fig.savefig(out / 'protocol_cluster.pdf'); plt.close(fig)


def chain(ax, y, title, boxes):
    ax.text(1, y + 7.4, title, fontsize=6.6, fontweight='bold', color=C_TXT, va='center')
    xs = [1, 20.5, 40, 59.5, 79]
    for k, ((text, fc, tc), x) in enumerate(zip(boxes, xs)):
        box(ax, x, y - 4.9, 18, 9.8, text, fc, tc=tc, fs=5.6)
        if k < 4: arrow(ax, (x + 18, y), (x + 19.5, y), C_TXT, lw=0.8)


def fig_wakeup(out):
    fig = plt.figure(figsize=(W2, 2.45)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 31); ax.axis('off')
    chain(ax, 22, '(a) a core wakes on the event path', [
        ('composer (control core)\nwrites the job descriptor\nonce per job: function,\nbases, sizes', C_DATA, 'white'),
        ('core\nsets its wait conditions\n(counter >= threshold)\nand executes wfi', C_CORE, 'white'),
        ('core sleeping\nclock stopped, program\ncounter at the next\ninstruction', C_MEM, C_TXT),
        ('producer completes, or a\nmessage arrives: counter\n+1; the scoreboard finds\nthe condition true, raises\nthe event line, sets the\npending bit', C_SYNC, 'white'),
        ('core wakes\nreads the identity, loads\nthe descriptor, jumps;\nderives batch and slot\nfrom its own counts', C_CORE, 'white')])
    chain(ax, 7, '(b) a loosely-coupled accelerator starts on the condition path', [
        ('composer (control core)\nwrites the command block\nwith its conditions and\nthe counter to increment', C_DATA, 'white'),
        ('port: command buffer\nhead A [c >= t], B, C;\ndatapath clock-gated', C_MEM, C_TXT),
        ('producer completes a\ntask: counter c +1,\nbroadcast to every port', C_SYNC, 'white'),
        ('port compares: c >= t\nholds; starts A,\nclock on; no core', C_SYNC, 'white'),
        ('datapath runs A;\ndone: increments c\',\nthe counter named in A;\nthe next consumer starts', C_CORE, 'white')])
    fig.savefig(out / 'protocol_wakeup.pdf'); plt.close(fig)


def fig_job(out):
    fig = plt.figure(figsize=(W1, 3.7)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    xr, xo = 30, 70
    for x, name in ((xr, 'requester cluster'), (xo, 'owner cluster')):
        box(ax, x - 13, 93.5, 26, 5, name, C_MEM, tc=C_TXT, fs=6.2, bold=True)
        ax.add_line(Line2D([x, x], [12, 93.5], color='#9aa0a6', lw=0.8, ls=(0, (3, 2))))
    def msg(y, text, l2r=True, color=C_SYNC, ls='-', style='-|>'):
        p, q = ((xr + 0.8, y), (xo - 0.8, y)) if l2r else ((xo - 0.8, y), (xr + 0.8, y))
        arrow(ax, p, q, color, ls=ls, style=style, lw=0.9)
        ax.text((xr + xo) / 2, y + 1.3, text, ha='center', va='bottom', fontsize=5.4, color=C_TXT, linespacing=1.1)
    def local(side, y0, y1, text, color):
        bx = 1.5 if side == 'r' else 71.5
        ax.add_patch(FancyBboxPatch((bx, y1), 27, y0 - y1, boxstyle='round,pad=0.3', fc='white', ec=color, lw=0.8))
        ax.text(bx + 13.5, (y0 + y1) / 2, text, ha='center', va='center', fontsize=5.3, color=C_TXT, linespacing=1.15)
    local('r', 91, 79.5, 'control core composes\na job request header\nper owner; list and\nquery stay in its L1', C_CORE)
    msg(76.5, 'job request header (one beat)\ninto the owner\'s request queue', True, C_SYNC)
    local('o', 74.5, 63, 'control core wakes,\ncomposes the looped\nblocks and the job\ndescriptor, sleeps', C_CORE)
    msg(60, 'DMA 2 pulls the list and the query', False, C_DATA, ls='--', style='<|-|>')
    local('o', 58, 41.5, 'per batch, no core:\ngather (DMA 1), score\nGEMM, softmax (8 PEs),\nback GEMM, chained by\ncounters; DMA 2 sends\nthe return header', C_DATA)
    msg(38.5, 'partial request header (one beat)\ninto the requester\'s request queue', False, C_SYNC)
    local('r', 36.5, 25, 'control core wakes,\ncomposes the pull and\nthe merge task, sleeps;\nPEs + tensor unit merge', C_CORE)
    msg(23, 'DMA 2 pulls the partial', True, C_DATA, ls='--', style='<|-|>')
    msg(14.5, 'acknowledgement: the pull\'s completion\nincrements a counter at the owner', True, C_EVT, ls=':')
    ax.text(50, 6, 'after the last owner\'s partial is merged\nthe output is ready; the step ends\nwith the system-wide sync', ha='center', va='center', fontsize=5.4, color=C_TXT, linespacing=1.15)
    fig.savefig(out / 'protocol_job.pdf'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_cluster(out); fig_wakeup(out); fig_job(out); print('wrote', sorted(p.name for p in out.glob('protocol_*.pdf')))
