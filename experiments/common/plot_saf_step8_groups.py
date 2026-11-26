#!/usr/bin/env python3
"""Step 8, owner groups on the 8x8 at 64 requesters (16-token blocks, all three core-0 sets): left, the rate over the chip window
for no groups / pairs / quads, uniform and convoy; right, where the owner's time goes per job on the uniform list (fine traces):
core 0's open, its scoreboard waits, and the gather engine's busy share of the window. Slide-sized. Usage: plot_saf_step8_groups.py out.png
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
CONF = ['no groups\n(64-token jobs)', 'owner pairs\n(128-token jobs)', 'owner quads\n(256-token jobs)']
RATE = {'uniform': [1605.8, 1841.8, 1844.0], 'convoy': [1393.1, 1471.2, 1463.2]}
OPEN = [0.79, 1.54, 2.92]; WAIT = [0.15, 0.71, 1.98]; PITCH = [0.95, 1.31, 3.22]; GATHER = [57, 69, 82]


def main():
    out = sys.argv[1]
    fig = plt.figure(figsize=(8.75, 4.0)); ax = fig.add_axes([0.08, 0.2, 0.4, 0.66]); ax2 = fig.add_axes([0.58, 0.2, 0.33, 0.66])
    xs = list(range(3)); w = 0.36
    for i, (lst, col) in enumerate((('uniform', '#168638'), ('convoy', '#A8322C'))):
        xx = [x + (i - 0.5) * w for x in xs]; ax.bar(xx, RATE[lst], width=w, color=col, label=lst)
        for x, r in zip(xx, RATE[lst]): ax.annotate(f'{r:.0f}', (x, r), textcoords='offset points', xytext=(0, 3), ha='center', fontsize=6.5, color=col)
    ax.set_xticks(xs); ax.set_xticklabels(CONF, fontsize=7); ax.set_ylim(0, 2100); ax.tick_params(labelsize=7); ax.set_ylabel('GB/s over the chip window', fontsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc='upper left'); ax.set_title('8x8, 64 requesters, 16-token blocks', fontsize=8)
    ax2.bar(xs, OPEN, width=0.5, color='#1269B0', label="core 0: open (job set-up)")
    ax2.bar(xs, WAIT, width=0.5, bottom=OPEN, color='#c9d9ee', label='core 0: waits for the engines')
    for x, o, wt, p in zip(xs, OPEN, WAIT, PITCH):
        ax2.plot([x - 0.3, x + 0.3], [p, p], color='black', lw=1.2); ax2.annotate(f'pitch {p:.2f} us', (x - 0.31, p), fontsize=6, va='center', ha='right')
    ax2.set_xticks(xs); ax2.set_xticklabels(CONF, fontsize=7); ax2.set_ylim(0, 5.2); ax2.tick_params(labelsize=7); ax2.set_ylabel('us per job (uniform, fine markers)', fontsize=7)
    ax3 = ax2.twinx(); ax3.plot(xs, GATHER, 'o-', color='#168638', ms=5); ax3.set_ylim(0, 100); ax3.set_ylabel('gather engine busy, % of the window', fontsize=7, color='#168638'); ax3.tick_params(labelsize=7, colors='#168638')
    for x, g in zip(xs, GATHER): ax3.annotate(f'{g} %', (x, g), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=6.5, color='#168638')
    ax2.legend(fontsize=6, frameon=False, loc='upper left'); ax2.set_title("the owner per job: core 0 vs the gather engine", fontsize=8)
    for a in (ax, ax2): a.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False); ax3.spines['top'].set_visible(False)
    fig.suptitle('Step 8: owner groups (G adjacent clusters share their channels; member m serves the requesters with id mod G = m)', fontsize=8.5)
    fig.savefig(out, dpi=200); print('wrote', out)


if __name__ == '__main__':
    main()
