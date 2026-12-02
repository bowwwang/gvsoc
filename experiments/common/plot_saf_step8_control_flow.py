#!/usr/bin/env python3
"""The control flow of dataflow B inside a cluster after step 8 (kept form: the five step-7 changes, sets 1-3 of the core-0 work,
the merge core sleeping between job completions). Two figures:
  --schematic OUT   lanes per agent (requester core 0, owner core 0, the engines, the softmax cores, the merge core, engine 2)
                    with the steps of one job and the scoreboard conditions they wait on; hand-laid-out, no data (8.75 x 5 in).
  --job OUT --trace perfetto.json [--cluster C --serial N]   the same lanes, measured: every event of one job on one cluster from
                    a fine-marker trace (the take of the job to the return of its partial), to check the schematic against reality.
"""
import argparse, json, re
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COL = {'requester core 0': '#eb6834', 'owner core 0': '#1269B0', 'gather engine (DMA 1)': '#168638', 'RedMule': '#2a9d8f', 'transpose engine': '#8a6d00',
       'softmax cores 1-7': '#e76f51', 'merge core (core 8)': '#8e6bbf', 'DMA engine 2 (between clusters)': '#52514e'}
LANES = list(COL)


def box(ax, x0, x1, y, text, color, fs=5.6, alpha=0.95, h=0.8):
    """A rounded box with its text shrunk until it fits the box (checked with the renderer)."""
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle='round,pad=0.02,rounding_size=0.3', fc=color, ec='white', lw=0.6, alpha=alpha))
    t = ax.text((x0 + x1) / 2, y, text, ha='center', va='center', fontsize=fs, color='white', linespacing=1.1)
    fig = ax.figure; r = fig.canvas.get_renderer()
    for _ in range(8):
        bb = t.get_window_extent(renderer=r); x0d, _ = ax.transData.transform((x0, y)); x1d, _ = ax.transData.transform((x1, y))
        _, y0d = ax.transData.transform((x0, y - h / 2)); _, y1d = ax.transData.transform((x0, y + h / 2))
        if bb.width <= (x1d - x0d) * 0.94 and bb.height <= (y1d - y0d) * 0.94: break
        t.set_fontsize(t.get_fontsize() * 0.92)


def arrow(ax, x0, y0, x1, y1, text='', color='#333333', ls='-', tx=None, ty=None, fs=5):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', color=color, lw=0.8, linestyle=ls, shrinkA=1, shrinkB=1))
    if text:
        ax.text(tx if tx is not None else (x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2, text, fontsize=fs, color=color, ha='center', va='center',
                bbox=dict(fc='white', ec='none', pad=0.4, alpha=0.9))


def schematic(out):
    fig = plt.figure(figsize=(8.75, 5.0)); ax = fig.add_axes([0.17, 0.02, 0.82, 0.88]); ax.set_xlim(0, 100); ax.set_ylim(-0.55, len(LANES) - 0.5); ax.axis('off')
    Y = {l: len(LANES) - 1 - i for i, l in enumerate(LANES)}
    for l, y in Y.items():
        ax.text(-1, y, l, ha='right', va='center', fontsize=6, color=COL[l], fontweight='bold'); ax.axhline(y - 0.5, color='#e7e6e2', lw=0.5)
    R, O, G, M, T, S, C, E = (Y[l] for l in LANES)
    box(ax, 0, 22, R, "send, once per query: transpose Q,\n64 headers into the owners' mailboxes\n(list address, token count,\nQ^T address, result slot)", COL['requester core 0'])
    box(ax, 80, 100, R, 'final merge, once all 64\npartials are folded:\nO^T = Y . diag(1 / l)', COL['requester core 0'])
    box(ax, 0, 22, O, 'take: a header waits and its\ncontext is free -> pull the list\nand Q^T from the requester (DMA 2)', COL['owner core 0'])
    box(ax, 24, 60, O, 'open, under the lock: list + Q^T landed -> reset m, l; per batch of up to\n96 rows: issue the K and V gathers; enqueue the front GEMM, the V transpose\nand the back GEMM, each with its start conditions; publish the batch', COL['owner core 0'])
    box(ax, 62, 76, O, "next job's take and open\n(4 contexts, jobs taken\n1-2 ahead of their open)", COL['owner core 0'], alpha=0.5)
    box(ax, 30, 44, G, 'K rows -> landing slot', COL['gather engine (DMA 1)'])
    box(ax, 45, 56, G, 'V rows -> slot', COL['gather engine (DMA 1)'])
    box(ax, 45, 56, M, 'front: S^T = K . Q^T', COL['RedMule'])
    box(ax, 66, 77, M, 'back: O^T (+)= V^T . P^T\n(from zero on the first batch)', COL['RedMule'], fs=5)
    box(ax, 89, 96, M, 'fold:\n2 cmds', COL['RedMule'], alpha=0.75)
    box(ax, 57, 65, T, 'V -> V^T', COL['transpose engine'])
    box(ax, 57, 65, S, 'softmax -> P^T;\nO *= e', COL['softmax cores 1-7'], fs=5)
    box(ax, 46, 77, C, "asleep on the scoreboard until the job's last back GEMM is done", COL['merge core (core 8)'], alpha=0.45)
    box(ax, 78, 88, C, 'return (lock): O^T + head\nto the requester; ticket,\nid into its ring; context free', COL['merge core (core 8)'], fs=5)
    box(ax, 89, 100, C, "fold (requester side):\na ring entry -> m', l', e\non the vector unit, 2 cmds", COL['merge core (core 8)'], fs=5)
    box(ax, 0, 22, E, 'headers out', COL['DMA engine 2 (between clusters)'])
    box(ax, 23, 29, E, 'list, Q^T', COL['DMA engine 2 (between clusters)'], fs=5)
    box(ax, 78, 88, E, 'O^T + head,\nring write', COL['DMA engine 2 (between clusters)'], fs=5)
    arrow(ax, 11, R - 0.39, 11, O + 0.39, 'header lands in the mailbox', tx=11, ty=(R + O) / 2)
    arrow(ax, 26, E + 0.39, 26, O - 0.39, 'DMA2 count:\nlist + Q^T landed', color='#52514e', tx=26, ty=(G + M) / 2 + 0.5)
    arrow(ax, 37, O - 0.39, 37, G + 0.39, '', color='#1269B0')
    arrow(ax, 44, G - 0.39, 46, M + 0.39, 'DMA1: K landed', color='#168638', tx=38, ty=(G + M) / 2)
    arrow(ax, 56, G - 0.39, 58, T + 0.39, 'DMA1: V landed', color='#168638', tx=63, ty=(G + M) / 2 + 0.5)
    arrow(ax, 51, M - 0.39, 58, S + 0.39, 'RM: front done', color='#2a9d8f', tx=48, ty=T)
    arrow(ax, 63, S + 0.39, 67, M - 0.39, 'SM: softmax done', color='#e76f51', tx=59, ty=S - 0.55)
    arrow(ax, 65, T, 67, M - 0.3, 'TR: V^T done', color='#8a6d00', tx=70, ty=T - 0.45)
    arrow(ax, 72, M - 0.39, 79, C + 0.39, 'RM: last back\nGEMM done', color='#2a9d8f', tx=80, ty=(T + S) / 2)
    arrow(ax, 83, C - 0.39, 83, E + 0.39, '', color='#8e6bbf')
    arrow(ax, 70, M + 0.39, 46, O - 0.39, 'slot of batch g+3 free: back(g) done', color='#1269B0', ls='--', tx=60, ty=G + 0.55)
    arrow(ax, 80, C + 0.39, 69, O - 0.39, 'context free: next take', color='#8e6bbf', ls='--', tx=80, ty=G - 0.4)
    arrow(ax, 94, C + 0.39, 90, R - 0.39, 'nfold == nown', color='#8e6bbf', tx=94, ty=(T + S) / 2)
    arrow(ax, 92, C + 0.39, 92, M - 0.39, '', color='#8e6bbf')
    fig.text(0.57, 0.955, 'Dataflow B inside a cluster after step 8: one job of 64-96 tokens from left to right. Arrows: what waits on what (the scoreboard counters\n'
             'DMA1, DMA2, RM, TR, SM); dashed: what frees the next job. The lock between owner core 0 and the merge core guards the RedMule queue and engine 2.',
             fontsize=6.3, ha='center', va='center')
    fig.savefig(out, dpi=200); print('wrote', out)


def schematic_simple(out):
    """The same lanes with short task names only (user's request 2026-12-02); the explanation of every box and arrow is in the
    KB note README_2026-12-02_step9-control-core-work.md, keyed by the numbers."""
    fig = plt.figure(figsize=(8.75, 4.6)); ax = fig.add_axes([0.17, 0.03, 0.82, 0.86]); ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(LANES) - 0.4); ax.axis('off')
    Y = {l: len(LANES) - 1 - i for i, l in enumerate(LANES)}
    for l, y in Y.items():
        ax.text(-1, y, l.replace('DMA engine 2 (between clusters)', 'engine 2 (to other clusters)'), ha='right', va='center', fontsize=6.5, color=COL[l], fontweight='bold'); ax.axhline(y - 0.5, color='#e7e6e2', lw=0.5)
    R, O, G, M, T, S, C, E = (Y[l] for l in LANES)
    B = lambda x0, x1, y, t, l, **kw: box(ax, x0, x1, y, t, COL[l], fs=7, **kw)
    B(0, 22, R, '1  send headers', 'requester core 0'); B(80, 100, R, '10  final merge', 'requester core 0')
    B(0, 22, O, '2  take', 'owner core 0'); B(24, 60, O, '3  open', 'owner core 0'); B(62, 76, O, "next job's take, open", 'owner core 0', alpha=0.5)
    B(30, 44, G, '4  K rows', 'gather engine (DMA 1)'); B(45, 56, G, '4  V rows', 'gather engine (DMA 1)')
    B(45, 56, M, '5  front GEMM', 'RedMule'); B(66, 77, M, '7  back GEMM', 'RedMule'); B(89, 96, M, '9  fold', 'RedMule', alpha=0.75)
    B(57, 65, T, '6  V^T', 'transpose engine'); B(57, 65, S, '6  softmax', 'softmax cores 1-7')
    B(46, 77, C, 'asleep', 'merge core (core 8)', alpha=0.45); B(78, 88, C, '8  return', 'merge core (core 8)'); B(89, 100, C, '9  fold', 'merge core (core 8)')
    B(0, 22, E, 'headers out', 'DMA engine 2 (between clusters)'); B(23, 29, E, 'list, Q^T', 'DMA engine 2 (between clusters)'); B(78, 88, E, 'partial out', 'DMA engine 2 (between clusters)')
    A = lambda x0, y0, x1, y1, t='', c='#333333', **kw: arrow(ax, x0, y0, x1, y1, t, color=c, fs=5.5, **kw)
    A(11, R - 0.39, 11, O + 0.39, 'a', tx=12.5, ty=(R + O) / 2); A(26, E + 0.39, 26, O - 0.39, 'b', '#52514e', tx=27.5, ty=(G + M) / 2 + 0.5)
    A(37, O - 0.39, 37, G + 0.39, '', '#1269B0'); A(44, G - 0.39, 46, M + 0.39, 'c', '#168638', tx=41, ty=(G + M) / 2)
    A(56, G - 0.39, 58, T + 0.39, 'd', '#168638', tx=60, ty=(G + M) / 2 + 0.5); A(51, M - 0.39, 58, S + 0.39, 'e', '#2a9d8f', tx=50, ty=T)
    A(63, S + 0.39, 67, M - 0.39, 'f', '#e76f51', tx=61, ty=S - 0.55); A(65, T, 67, M - 0.3, 'g', '#8a6d00', tx=70, ty=T - 0.45)
    A(72, M - 0.39, 79, C + 0.39, 'h', '#2a9d8f', tx=79, ty=(T + S) / 2); A(83, C - 0.39, 83, E + 0.39, '', '#8e6bbf')
    A(70, M + 0.39, 46, O - 0.39, 'i', '#1269B0', ls='--', tx=58, ty=G + 0.45); A(80, C + 0.39, 69, O - 0.39, 'j', '#8e6bbf', ls='--', tx=79, ty=G - 0.4)
    A(94, C + 0.39, 90, R - 0.39, 'k', '#8e6bbf', tx=95, ty=(T + S) / 2); A(92, C + 0.39, 92, M - 0.39, '', '#8e6bbf')
    fig.text(0.57, 0.955, 'Dataflow B inside one cluster: one job from left to right (numbers: the steps, letters: what waits on what; both explained in the note)',
             fontsize=7, ha='center', va='center')
    fig.savefig(out, dpi=200); print('wrote', out)


def rows_for(events):
    """Greedy sub-row assignment so that overlapping bars of one lane do not hide each other."""
    ends = []; out = []
    for e in sorted(events, key=lambda e: e['ts']):
        for r, t in enumerate(ends):
            if e['ts'] >= t - 1e-9: ends[r] = e['ts'] + e['dur']; out.append((e, r)); break
        else: ends.append(e['ts'] + e['dur']); out.append((e, len(ends) - 1))
    return out, max(1, len(ends))


def one_job(out, trace, cluster, serial):
    d = json.load(open(trace)); ev = d['traceEvents']
    tn = {(e['pid'], e['tid']): e['args']['name'] for e in ev if e.get('ph') == 'M' and e.get('name') == 'thread_name'}
    X = sorted([e for e in ev if e.get('ph') == 'X' and e['pid'] == cluster and e['dur'] >= 0.004], key=lambda e: e['ts'])
    lanes = ['requester core 0', 'owner core 0: jobs', 'owner core 0: steps', 'gather engine (DMA 1)', 'RedMule', 'transpose engine', 'softmax core 1', 'merge core (core 8)', 'DMA engine 2 (between clusters)']
    col = dict(COL); col['owner core 0: jobs'] = col['owner core 0: steps'] = COL['owner core 0']; col['softmax core 1'] = COL['softmax cores 1-7']
    def lane(e):
        t = tn[(cluster, e['tid'])]; n = e['name']
        if t == 'owner job (core 0)': return 'owner core 0: jobs' if n.startswith(('job ', 'open next')) else 'owner core 0: steps'
        return {'requester (core 0)': 'requester core 0', 'iDMA gather': 'gather engine (DMA 1)', 'RedMule': 'RedMule', 'transpose': 'transpose engine', 'softmax core 1': 'softmax core 1',
                'softmax core 8': 'merge core (core 8)', 'iDMA2 c2c': 'DMA engine 2 (between clusters)'}.get(t)
    take = next(e['ts'] for e in X if e['name'] == f'pull list job {serial}' and tn[(cluster, e['tid'])] == 'owner job (core 0)')
    ret = next(e for e in X if e['name'] == f'issue partial job {serial}' and tn[(cluster, e['tid'])] == 'softmax core 8'); t0 = take - 0.1; t1 = ret['ts'] + ret['dur'] + 0.15
    mine = re.compile(rf'\bjob {serial}\b|\bb{serial}\b')
    def is_mine(e, l):
        if l == 'DMA engine 2 (between clusters)':                                   # this job's pulls (issued at its take) and its return (issued by the merge core)
            return take - 0.02 <= e['ts'] <= take + 0.06 or ret['ts'] - 0.02 <= e['ts'] <= ret['ts'] + ret['dur'] + 0.05
        return bool(mine.search(e['name']))
    per = {l: [] for l in lanes}
    for e in X:
        l = lane(e)
        if l and e['ts'] + e['dur'] > t0 and e['ts'] < t1: per[l].append(e)
    laid = {}
    for l in lanes:
        if l == 'DMA engine 2 (between clusters)':                                   # this job's transfers in sub-rows, the others flattened into one pale row
            own, rest = [e for e in per[l] if is_mine(e, l)], [e for e in per[l] if not is_mine(e, l)]
            rows, n = rows_for(own); laid[l] = ([(e, r) for e, r in rows] + [(e, n) for e in rest], n + 1)
        else: laid[l] = rows_for(per[l])
    heights = {l: laid[l][1] for l in lanes}; total = sum(heights.values()) + 0.4 * len(lanes)
    fig = plt.figure(figsize=(8.75, 4.6)); ax = fig.add_axes([0.19, 0.1, 0.8, 0.86]); ax.set_xlim(0, t1 - t0); ax.set_ylim(0, total)
    y = total
    for l in lanes:
        n = heights[l]; y -= 0.2; top = y
        ax.text(-0.01, top - n / 2, l, ha='right', va='center', fontsize=6, color=col[l], fontweight='bold', transform=ax.get_yaxis_transform())
        for e, r in laid[l][0]:
            this = is_mine(e, l); yc = top - r - 0.5
            ax.barh(yc, e['dur'], left=max(e['ts'] - t0, 0), height=0.8, color=col[l], alpha=0.95 if this else 0.35, edgecolor='white', linewidth=0.4)
            if e['dur'] > 0.06 and (this or l in ('merge core (core 8)', 'requester core 0')):
                name = re.sub(r' \[.*\]', '', e['name']); name = re.sub(r'scoreboard wait: .*', 'scoreboard wait', name); name = re.sub(r' job \d+', '', name)
                ax.text(max(e['ts'] - t0, 0) + e['dur'] / 2, yc, name[:30], fontsize=4.8, ha='center', va='center', color='white' if (this and e['dur'] > 0.2) else 'black', clip_on=True)
        y -= n; y -= 0.2; ax.axhline(y, color='#e7e6e2', lw=0.5)
    ax.set_xlabel(f'us from the take of job {serial} on cluster {cluster} (uniform list, 64 requesters, 16-token blocks, fine markers); bright = this job, pale = the neighbouring jobs', fontsize=6.5)
    ax.tick_params(labelsize=6.5, left=False, labelleft=False)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    fig.savefig(out, dpi=200); print('wrote', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--schematic'); ap.add_argument('--simple', help='the schematic with short task names only (numbers and letters explained in the KB note)'); ap.add_argument('--job'); ap.add_argument('--trace'); ap.add_argument('--cluster', type=int, default=40); ap.add_argument('--serial', type=int, default=30)
    a = ap.parse_args()
    if a.schematic: schematic(a.schematic)
    if a.simple: schematic_simple(a.simple)
    if a.job: one_job(a.job, a.trace, a.cluster, a.serial)


if __name__ == '__main__':
    main()
