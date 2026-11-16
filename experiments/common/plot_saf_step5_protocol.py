#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 5: how dataflow B (the owner of the rows computes) works, step by step. Left: where the data moves on
the 4x4 chip for one query (requester R, one owner O drawn in detail, the same for every owner that holds some
of the query's rows). Right: the sequence of events with the measured costs (4x4, 16 requesters, pull-Q
protocol). Usage: plot_saf_step5_protocol.py [out.png]"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1] / 'sparse_attention_framework'
SURF, TXT, TXT2, GREY, GREEN, ORANGE, TEAL, BLUE, PURPLE, LIGHT = '#fcfcfb', '#0b0b0b', '#52514e', '#b9b7b2', '#3a9d5d', '#eb6834', '#1b9e9e', '#2a78d6', '#8e6bbf', '#e7e6e2'
fig = plt.figure(figsize=(17, 7.4), facecolor=SURF, layout='constrained')
gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.35])
ax = fig.add_subplot(gs[0]); sq = fig.add_subplot(gs[1])
for a in (ax, sq):
    a.set_facecolor(SURF); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)

def draw_chip(ax, legend_in=True, title='Where the data moves (4x4, one query; every cluster is R for its own queries and O for everybody\'s)'):
    ax.set_xlim(-0.3, 4.9); ax.set_ylim(-0.9 if legend_in else 0.0, 4.75); ax.set_aspect('equal')
    R, O = (1, 1), (3, 2)           # requester, the owner drawn in detail (grid x, y)
    def tile(x, y, fill, edge, lw=1.2):
        ax.add_patch(FancyBboxPatch((x + 0.08, y + 0.3), 0.84, 0.55, boxstyle='round,pad=0.02', fc=fill, ec=edge, lw=lw))
        ax.add_patch(Rectangle((x + 0.08, y + 0.08), 0.84, 0.16, fc='#d9d6cf', ec=GREY, lw=0.8))   # stacked channel
    for x in range(4):
        for y in range(4):
            tile(x, y, 'white', GREY)
    tile(*R, '#fbe3d9', ORANGE, 2); tile(*O, '#dce8f8', BLUE, 2)
    ax.text(R[0] + 0.5, R[1] + 0.58, 'R', ha='center', va='center', fontsize=12, color=ORANGE, weight='bold')
    ax.text(O[0] + 0.5, O[1] + 0.58, 'O', ha='center', va='center', fontsize=12, color=BLUE, weight='bold')
    ax.text(O[0] + 0.5, O[1] + 0.16, "O's channel", ha='center', va='center', fontsize=6.5, color=TXT2)
    ax.text(R[0] + 0.5, R[1] + 0.16, 'channel', ha='center', va='center', fontsize=6.5, color=TXT2)
    if legend_in: ax.text(0.0, 4.55, 'cluster = 5 cores + 4 Spatz + RedMule 128x8, 384 KB TCDM; its own stacked channel below', fontsize=8, color=TXT2)
    # step 1: headers to every owner (thin), the detailed owner in colour
    for x in range(4):
        for y in range(4):
            if (x, y) == R: continue
            ax.add_patch(FancyArrowPatch((R[0] + 0.5, R[1] + 0.62), (x + 0.5, y + 0.62), arrowstyle='-|>', mutation_scale=7,
                                         color=ORANGE if (x, y) == O else '#f3c4b1', lw=1.4 if (x, y) == O else 0.7, alpha=1 if (x, y) == O else 0.9,
                                         connectionstyle='arc3,rad=0.12', zorder=3))
    # step 2: owner pulls list + Q from R's TCDM
    ax.add_patch(FancyArrowPatch((O[0] + 0.42, O[1] + 0.5), (R[0] + 0.92, R[1] + 0.42), arrowstyle='-|>', mutation_scale=9, color=TEAL, lw=1.6, connectionstyle='arc3,rad=-0.25', zorder=4))
    # step 5: partial back
    ax.add_patch(FancyArrowPatch((O[0] + 0.3, O[1] + 0.36), (R[0] + 0.85, R[1] + 0.34), arrowstyle='-|>', mutation_scale=9, color=PURPLE, lw=1.6, connectionstyle='arc3,rad=0.35', zorder=4))
    # step 3: local gather inside O
    ax.add_patch(FancyArrowPatch((O[0] + 0.72, O[1] + 0.25), (O[0] + 0.72, O[1] + 0.42), arrowstyle='-|>', mutation_scale=9, color=GREEN, lw=2.2, zorder=5))
    def badge(x, y, n, col):
        ax.add_patch(plt.Circle((x, y), 0.11, fc=col, ec='none', zorder=6)); ax.text(x, y, str(n), ha='center', va='center', fontsize=8, color='white', weight='bold', zorder=7)
    badge(2.1, 2.05, 1, ORANGE); badge(2.35, 1.35, 2, TEAL); badge(O[0] + 0.72, O[1] - 0.02, 3, GREEN); badge(O[0] + 0.22, O[1] + 0.75, 4, BLUE); badge(2.05, 0.92, 5, PURPLE); badge(R[0] + 0.22, R[1] + 0.75, 6, ORANGE)
    legend = [(ORANGE, '1  R writes a 32 B header into the mailbox of every owner that holds rows of the query (DMA, 16 x ~30 cycles)'),
              (TEAL, "2  O pulls the row list of its segment (1-2 KB) and Q (2 KB) from R's TCDM (one wait, ~200 cycles)"),
              (GREEN, "3  O streams its rows from its OWN channel through the 3-slot ring (no NoC): the step-4 gather, all local"),
              (BLUE, '4  O runs the step-4d attention on them: K.Q^T and O^T += V^T.P^T on the RedMule, softmax on 4 Spatz cores'),
              (PURPLE, "5  O DMAs the partial (fp16 m, l; unnormalised O^T = 2.1 KB) into R's result slot, flag last"),
              (ORANGE, '6  R merges the partials of all owners (log-sum-exp) once all flags are in; checked against the fp32 reference')]
    for i, (col, t) in enumerate(legend if legend_in else []):
        ax.text(-0.25, -0.22 - i * 0.13, t, fontsize=7.4, color=TXT, va='center')
        ax.add_patch(Rectangle((-0.3, -0.26 - i * 0.13), 0.035, 0.08, fc=col, ec='none'))
    ax.set_title(title, fontsize=9.5 if legend_in else 7.5, color=TXT, loc='left')
    return legend


legend_items = draw_chip(ax)

def draw_sequence(sq, fs=7.6, title=True):
    sq.set_xlim(0, 1); sq.set_ylim(0, 1)
    lanes = [(0.09, 'Requester R\ncore 0', ORANGE), (0.40, 'Owner O\ncore 0 (DMA, RedMule)', BLUE), (0.66, 'Owner O\ncores 0-3 Spatz', TEAL), (0.90, "O's stacked\nchannel", GREEN)]
    for x, lab, col in lanes:
        sq.plot([x, x], [0.03, 0.92], color=LIGHT, lw=2, zorder=1)
        sq.text(x, 0.955, lab, ha='center', va='center', fontsize=fs + 0.9, color=col, weight='bold')
    def msg(y, x0, x1, text, col, dy=0.012, style='-|>', lw=1.5):
        sq.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle=style, mutation_scale=9, color=col, lw=lw, zorder=4))
        sq.text((x0 + x1) / 2, y + dy, text, ha='center', va='bottom', fontsize=fs, color=TXT)
    def note(y, x, text, col=TXT, ha='center', w='normal'):
        sq.text(x, y, text, ha=ha, va='center', fontsize=fs, color=col, weight=w, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=col if col != TXT else LIGHT, lw=0.8), zorder=5)
    msg(0.885, 0.09, 0.40, '1  header (32 B): flag, requester id, result-slot row, tokens, list + Q addresses   [x 16 owners, ~500 cycles per query]', ORANGE)
    note(0.835, 0.40, 'poll the 16 mailbox slots between jobs; flag set -> job', BLUE)
    msg(0.79, 0.40, 0.09, "2  pull the list (1-2 KB) and Q (2 KB) from R's TCDM, one wait  [~200 cycles]", TEAL)
    note(0.735, 0.53, 'job prologue: Q^T, first gather, first K.Q^T not overlapped   [~1,475 cycles per job incl. epilogue]', TXT)
    sq.add_patch(Rectangle((0.30, 0.405), 0.675, 0.295, fc='#f3f7fb', ec=BLUE, lw=0.8, ls='--', zorder=2))
    sq.text(0.305, 0.695, 'per 128-row batch of the job, pipelined (3-slot ring): ~1,100 cycles = 8.3 per row', fontsize=fs, color=BLUE, va='top', style='italic')
    msg(0.64, 0.90, 0.40, '3  gather descriptor: 128 rows (K | V) from the local channel, no NoC', GREEN)
    note(0.59, 0.40, 'RedMule: S^T = K.Q^T of the NEXT batch (under the softmax)', BLUE)
    msg(0.548, 0.40, 0.66, '4  S^T ready', TEAL, lw=1)
    note(0.508, 0.66, 'online softmax on 4 Spatz cores: m, P^T, l   [~735 cycles]', TEAL)
    msg(0.468, 0.66, 0.40, 'P^T ready', TEAL, lw=1, dy=-0.03)
    note(0.425, 0.40, 'RedMule: O^T += V^T.P^T   [140 exposed]', BLUE)
    msg(0.37, 0.40, 0.09, "5  partial: O^T (2 KB) then the 64 B head (flag, m[8], l[8]) into R's result slot [row, owner id]", PURPLE)
    note(0.315, 0.09, "R serves its own owner jobs meanwhile;\nbetween jobs it polls its 16 result flags", ORANGE)
    note(0.245, 0.09, '6  all 16 in -> merge   [1,702 cycles]', ORANGE, w='bold')
    sq.text(0.16, 0.18, 'vector unit, per head: m = max_o m_o,  e_o = exp(m_o - m),  l = sum_o e_o l_o  (16 lanes, strided over the slots)\n'
                        'RedMule: Y = sum_o O_o^T . diag(e_o)  (16 GEMMs 128x8x8),  O^T = Y . diag(1/l)  (1 GEMM)', fontsize=fs, color=TXT, va='center')
    note(0.105, 0.09, 'result slot back to neutral (m = -1e4, l = 0); next query sent', ORANGE)
    sq.text(0.5, 0.035, 'No global barrier inside the window. TCDM at 16 owners: 16 result slots 34 KB, ring 96 KB, attention scratch 44 KB, list <= 11 KB, mailbox 0.5 KB.', fontsize=fs - 0.2, color=TXT2, ha='center')
    if title: sq.set_title('The sequence for one (query, owner) pair, with the measured costs (4x4, 16 requesters)', fontsize=fs + 1.9, color=TXT, loc='left')

draw_sequence(sq)

fig.suptitle('Step 5, dataflow B: the owner of the rows computes, the requester merges', fontsize=12, color=TXT)
out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'step5_dataflow_b/stage5_schematic_any_MulticastQuery_any_protocol.png')
fig.savefig(out, dpi=150, facecolor=SURF); print('wrote', out)
# slide figures, drawn at the deck's picture box (8.75 x 4.0 in) so that the fonts render 1:1
fig2 = plt.figure(figsize=(8.75, 4.0), facecolor=SURF); s2 = fig2.add_axes([0.0, 0.0, 1.0, 1.0])   # no layout engine: long labels must not shrink the axes
s2.set_facecolor(SURF); s2.set_xticks([]); s2.set_yticks([])
for sp in s2.spines.values(): sp.set_visible(False)
def draw_sequence_slide(sq, fs=7.2):
    # the same sequence, leaner: one line per event, rows evenly spaced for the 4-inch slide box
    sq.set_xlim(0, 1); sq.set_ylim(0, 1)
    lanes = [(0.07, 'Requester R, core 0', ORANGE), (0.40, 'Owner O: core 0, DMA, RedMule', BLUE), (0.70, 'Owner O: Spatz cores 0-3', TEAL), (0.94, "O's channel", GREEN)]
    for x, lab, col in lanes:
        sq.plot([x, x], [0.02, 0.93], color=LIGHT, lw=2, zorder=1)
        sq.text(x, 0.965, lab, ha='center', va='center', fontsize=fs + 0.6, color=col, weight='bold')
    def arrow(y, x0, x1, text, col, lw=1.4, left=None):
        sq.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=8, color=col, lw=lw, zorder=4))
        if left is None: sq.text((x0 + x1) / 2, y + 0.012, text, ha='center', va='bottom', fontsize=fs, color=TXT)
        else: sq.text(left, y + 0.012, text, ha='left', va='bottom', fontsize=fs, color=TXT)
    def box(y, x, text, col, w='normal', ha='center'):
        sq.text(x, y, text, ha=ha, va='center', fontsize=fs, color=TXT, weight=w, bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, lw=0.8), zorder=5)
    rows = [0.895, 0.825, 0.755, 0.70, 0.59, 0.52, 0.455, 0.39, 0.30, 0.225, 0.15, 0.07]
    arrow(rows[0], 0.07, 0.40, '1  header, 32 B: flag, requester id, result-slot row, tokens, list + Q addresses   [x 16 owners, ~500 cycles per query]', ORANGE, left=0.085)
    box(rows[1], 0.40, 'polls its mailbox between jobs; a set flag is a job', BLUE)
    arrow(rows[2], 0.40, 0.07, "2  pulls the list (1-2 KB) and Q (2 KB) from R's TCDM, one wait   [~200 cycles]", TEAL, left=0.085)
    box(rows[3], 0.52, 'job prologue: Q^T, first gather + first K.Q^T not overlapped   [~1,475 cycles per job, incl. the epilogue]', TXT)
    sq.add_patch(Rectangle((0.26, rows[7] - 0.045), 0.725, rows[4] - rows[7] + 0.115, fc='#f3f7fb', ec=BLUE, lw=0.8, ls='--', zorder=2))
    sq.text(0.265, rows[4] + 0.05, 'per 128-row batch, pipelined through the 3-slot ring: ~1,100 cycles = 8.3 per row', fontsize=fs, color=BLUE, va='center', style='italic')
    arrow(rows[4] - 0.02, 0.94, 0.40, '3  gather: 128 rows (K | V) from the OWN channel, no NoC', GREEN)
    box(rows[5], 0.40, 'RedMule: S^T = K.Q^T of the next batch', BLUE); box(rows[5], 0.70, '4  softmax: m, P^T, l   [~735 cycles]', TEAL)
    arrow(rows[6], 0.70, 0.40, 'P^T ready', TEAL, lw=1); box(rows[7], 0.40, 'RedMule: O^T += V^T.P^T   [140 exposed]', BLUE)
    arrow(rows[8], 0.40, 0.07, "5  partial: O^T (2 KB), then the 64 B head with flag, m[8], l[8] into R's result slot [row, owner id]", PURPLE, left=0.085)
    box(rows[9], 0.07, 'serves its own owner jobs meanwhile; between jobs it polls its 16 result flags', ORANGE, ha='left')
    box(rows[10], 0.07, '6  all 16 in: merge   [1,702 cycles]', ORANGE, w='bold', ha='left')
    sq.text(0.285, rows[10], 'vector unit, per head: m = max m_o, e_o = exp(m_o - m), l = sum e_o l_o;  RedMule: Y = sum O_o^T diag(e_o) (16 GEMMs), O^T = Y diag(1/l) (1 GEMM)', fontsize=fs - 1.1, color=TXT, va='center', ha='left', clip_on=True)
    sq.text(0.5, rows[11], 'No global barrier in the window; every cluster runs both roles. TCDM at 16 owners: result slots 34 KB, ring 96 KB, attention scratch 44 KB, list 11 KB, mailbox 0.5 KB', fontsize=fs - 1.0, color=TXT2, ha='center', va='center', clip_on=True)
draw_sequence_slide(s2)
f2 = Path(out).with_name('stage5_schematic_4x4-3D_MulticastQuery_any_protocol-sequence-16req.png'); fig2.savefig(f2, dpi=220, facecolor=SURF); print('wrote', f2)
fig3 = plt.figure(figsize=(8.75, 4.0), facecolor=SURF, layout='constrained')
g3 = fig3.add_gridspec(1, 2, width_ratios=[0.95, 1.25]); c3 = fig3.add_subplot(g3[0]); l3 = fig3.add_subplot(g3[1])
for a in (c3, l3):
    a.set_facecolor(SURF); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
items = draw_chip(c3, legend_in=False, title='One query on the 4x4 chip: R = requester, O = one of its 16 owners;\nthe grey bar under each cluster is its stacked channel')
l3.set_xlim(0, 1); l3.set_ylim(0, 1)
import textwrap
y = 0.96
for col, t in items:
    lines = textwrap.wrap(t, 62)
    l3.add_patch(plt.Circle((0.035, y - 0.025), 0.024, fc=col, ec='none')); l3.text(0.035, y - 0.025, t[0], ha='center', va='center', fontsize=7, color='white', weight='bold')
    l3.text(0.085, y, '\n'.join(lines), ha='left', va='top', fontsize=8.4, color=TXT, linespacing=1.2)
    y -= 0.045 + 0.072 * len(lines)
l3.text(0.085, y - 0.01, 'Every cluster is R for its own queries and O for everybody\'s: its core 0 interleaves the\nowner jobs it receives with polling its mailbox and its result slots. No global barrier\ninside the window. The rows (2 MB per query) never leave their channel.', ha='left', va='top', fontsize=7.2, color=TXT2, linespacing=1.25)
f3 = Path(out).with_name('stage5_schematic_4x4-3D_MulticastQuery_any_protocol-chip.png'); fig3.savefig(f3, dpi=220, facecolor=SURF); print('wrote', f3)
