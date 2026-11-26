#!/usr/bin/env python3
"""Step 8, the software changes to core 0's per-job work on the 8x8 at 64 requesters (uniform list, 16-token blocks). Left:
core 0's time per job by step (from the fine-marker step tables, us per job) for the reference (five step-7 changes), sets 1+2
(no output zeroing, query transposed by the requester, take without counter reads, 96-row batches) and all three sets (the merge
core); the job pitch (median start-to-start) as a mark. Right: the rate over the chip window, uniform and convoy, unmarked points.
Slide-sized (8.75 x 4.0 in). Usage: plot_saf_step8_core0.py out.png
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
CONF = ['five step-7\nchanges', '+ sets 1 and 2', '+ set 3,\nmerge core']
# us per job on core 0 (step tables stage8_table_8x8-3D_MulticastQuery_uniform_64req-markers-fine-{stripe16, batch96-stripe16, merge-core-stripe16}-core0-steps.txt)
STEPS = [('open (job set-up)', [0.889, 0.704, 0.811], '#1269B0'), ('fold (requester role)', [0.146, 0.151, 0.0], '#8e6bbf'),
         ('return + ticket', [0.122, 0.118, 0.0], '#F29545'), ('waits (scoreboard, idle)', [0.206, 0.230, 0.214], '#c9d9ee'),
         ('take pulls, sends, final merge', [0.084, 0.087, 0.096], '#168638')]
PITCH = [1.37, 1.23, 0.93]
RATE = {'uniform': [1241.3, 1351.6, 1600.7], 'convoy': [1138.5, None, 1372.4]}


def main():
    out = sys.argv[1]
    fig = plt.figure(figsize=(8.75, 4.0))
    ax = fig.add_axes([0.08, 0.2, 0.46, 0.68]); ax2 = fig.add_axes([0.64, 0.2, 0.33, 0.68])
    xs = range(len(CONF)); bottom = [0.0] * len(CONF)
    for name, vals, col in STEPS:
        ax.bar(xs, vals, bottom=bottom, color=col, width=0.55, label=name, edgecolor='white', linewidth=0.5)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, tot, p in zip(xs, bottom, PITCH):
        ax.annotate(f'{tot:.2f} us', (x, tot), textcoords='offset points', xytext=(0, 4), ha='center', fontsize=7)
        ax.plot([x - 0.33, x + 0.33], [p, p], color='black', lw=1.2); ax.annotate(f'pitch {p:.2f}', (x + 0.34, p), fontsize=6.5, va='center')
    ax.set_xticks(list(xs)); ax.set_xticklabels(CONF, fontsize=7); ax.set_ylabel('core 0, us per job (uniform, 64 requesters, fine markers)', fontsize=7)
    ax.set_ylim(0, 1.75); ax.tick_params(labelsize=7); ax.legend(fontsize=6, frameon=False, loc='upper right')
    ax.set_title('what core 0 does per job', fontsize=8)
    w = 0.36
    for i, (lst, col) in enumerate((('uniform', '#168638'), ('convoy', '#A8322C'))):
        v = RATE[lst]; xx = [x + (i - 0.5) * w for x in xs]
        ax2.bar([x for x, r in zip(xx, v) if r], [r for r in v if r], width=w, color=col, label=lst)
        for x, r in zip(xx, v):
            if r: ax2.annotate(f'{r:.0f}', (x, r), textcoords='offset points', xytext=(0, 3), ha='center', fontsize=6.5, color=col)
    ax2.set_xticks(list(xs)); ax2.set_xticklabels(CONF, fontsize=7); ax2.set_ylim(0, 1800); ax2.tick_params(labelsize=7)
    ax2.set_ylabel('GB/s over the chip window', fontsize=7); ax2.legend(fontsize=6.5, frameon=False, loc='upper left'); ax2.set_title('8x8, 64 requesters, 16-token blocks', fontsize=8)
    for a in (ax, ax2): a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    fig.suptitle("Step 8: the software changes to core 0's per-job work, 8x8 at 64 requesters", fontsize=8.5)
    fig.savefig(out, dpi=200); print('wrote', out)


if __name__ == '__main__':
    main()
