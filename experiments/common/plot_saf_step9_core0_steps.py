#!/usr/bin/env python3
"""Step 9: what the owner's control core (core 0) does per job and how long each task takes, from the fine-marker step tables
written by trace_core0_steps.py (kept kernel after step 8). Two panels, 4x4 (16 requesters, jobs of ~3 batches) and 8x8 (64
requesters, jobs of ~1.1 batches): horizontal bars of microseconds per job, one per task, grouped in the order a job goes
through them (take, open once per job, open per batch, waits, the requester role), with the number of register writes or
instructions behind each task on the right; the job pitch (start to next start) as a dashed line. Slide-sized.
Usage: plot_saf_step9_core0_steps.py out.png --t4 table_4x4.txt --t8 table_8x8.txt
"""
import argparse, re
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# (step name in the table, short label, group, what it costs in instructions)
STEPS = [
    ('take next job', 'scan the mailbox', 'take', '~20 loads'),
    ('pull list', 'start the list pull', 'take', '1 DMA command'),
    ('pull Q', 'start the Q^T pull', 'take', '1 DMA command'),
    ('reset context', 'reset the context', 'open, per job', '~18 stores'),
    ('issue K rows', 'K gather descriptor', 'open, per batch', '2 + 6 instr.'),
    ('issue V rows', 'V gather descriptor', 'open, per batch', '2 + 6 instr.'),
    ('enqueue K.Q^T', 'front GEMM command', 'open, per batch', '13 register writes'),
    ('enqueue V^T', 'V transpose command', 'open, per batch', '10 register writes'),
    ('enqueue V^T.P^T', 'back GEMM command', 'open, per batch', '13 register writes'),
    ('publish batch', 'batch-table entry', 'open, per batch', '8 stores + 1'),
    ('bookkeeping', 'scan, lock, loop, arithmetic', 'open, between', 'scan + lock + ~30 ops per batch'),
    ('scoreboard wait', 'wait on a counter', 'waits', 'asleep'),
    ('wait for a job (poll)', 'no job to open (poll)', 'waits', 'scan + requester role'),
    ('send', 'send headers (requester)', 'requester role', '64 headers per query'),
    ('merge fold', 'fold a partial (requester)', 'requester role', '26 stores + vector'),
    ('merge', 'final merge (requester)', 'requester role', 'once per query'),
]
GCOL = {'take': '#1269B0', 'open, per job': '#2a9d8f', 'open, per batch': '#168638', 'open, between': '#8a6d00', 'waits': '#b0aeab', 'requester role': '#eb6834'}


def read(path):
    us = {}; pitch = None; batches = None
    for line in open(path):
        m = re.match(r'^(.*?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
        if m: us[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
        p = re.search(r'job pitch .*? median ([\d.]+) us', line)
        if p: pitch = float(p.group(1))
    for k in ('enqueue K.Q^T',):
        if k in us: batches = us[k][1]
    return us, pitch, batches


def panel(ax, path, title):
    us, pitch, batches = read(path)
    names, vals, cols, notes = [], [], [], []
    for key, label, grp, cost in STEPS:
        if key not in us: continue
        v, n = us[key]
        names.append(label); vals.append(v); cols.append(GCOL[grp])
        notes.append(cost + (f' x {n:.1f}' if grp == 'open, per batch' and n > 1.05 else ''))
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, color=cols, height=0.7)
    for yi, v, note in zip(y, vals, notes):
        ax.text(v + 0.01, yi, f'{v:.2f} us   ({note})', va='center', fontsize=5.4, color='#2b2a28')
    ax.set_yticks(list(y)); ax.set_yticklabels(names, fontsize=6)
    total = sum(vals)
    if pitch: ax.axvline(pitch, color='#A8322C', ls='--', lw=0.9); ax.text(pitch, len(names) - 0.4, f'job pitch {pitch:.2f} us', color='#A8322C', fontsize=6, ha='center', va='bottom')
    ax.set_xlim(0, max(max(vals) * 1.9, (pitch or 0) * 1.15))
    ax.set_title(f'{title}: {batches:.1f} batches per job\ncore 0 inside the marked tasks {total:.2f} us per job', fontsize=7, loc='left')
    ax.tick_params(labelsize=6); ax.set_xlabel('microseconds per job (sum over the window / jobs)', fontsize=6.5)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--t4', required=True); ap.add_argument('--t8', required=True); a = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(8.75, 4.4))
    panel(axes[0], a.t4, '4x4, 16 requesters'); panel(axes[1], a.t8, '8x8, 64 requesters')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=g) for g, c in GCOL.items()], loc='lower center', ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("What the owner's control core does per job, and how long each task takes (kept kernel after step 8, uniform list, fine markers)", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(a.out, dpi=200); print('wrote', a.out)


if __name__ == '__main__':
    main()
