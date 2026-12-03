#!/usr/bin/env python3
"""Step 9: the two hardware assists for the owner's control core, as a sketch (user's weekly summary, 2026-12-03). Left: today's
mailbox ring in local memory that core 0 scans, against unit 1, the job FIFO with a push window, a pop, and a wake-up through
the scoreboard. Right: today's 61 register writes per batch, against unit 2, the command templates in local memory and the
fetch unit that reads a block on one pointer write and writes the engines' registers itself. Slide-sized.
Usage: plot_saf_step9_units.py out.png
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, GREY, BOX, BLUE, GREEN, RED, ORANGE = '#2b2a28', '#8f8e8a', '#eeede9', '#1269B0', '#168638', '#A8322C', '#F29545'


def box(ax, x, y, w, h, text, fc=BOX, fs=6.2, ec=GREY, lw=0.8, color=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color, linespacing=1.15, fontweight='bold' if bold else 'normal')


def arrow(ax, a, b, color=INK, lw=1.3, text='', tx=None, ty=None, fs=5.6, ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text(tx if tx is not None else (a[0] + b[0]) / 2, ty if ty is not None else (a[1] + b[1]) / 2, text, fontsize=fs, color=color, ha='center', va='center',
                bbox=dict(fc='white', ec='none', pad=0.3, alpha=0.9))


def unit1(ax):
    ax.set_xlim(0, 10); ax.set_ylim(-0.7, 10); ax.axis('off')
    ax.text(0.1, 9.7, 'Unit 1: the job FIFO (the user\'s proposal)', fontsize=7.5, fontweight='bold', color=INK, va='top')
    # before
    ax.text(0.2, 8.7, 'before', fontsize=6.5, color=GREY, va='top')
    box(ax, 0.3, 6.6, 2.2, 1.4, 'requester\n(any cluster)', fs=6)
    box(ax, 3.4, 6.2, 3.0, 2.2, 'mailbox ring\nin local memory\n(64 slots, a flag each)', fs=6)
    box(ax, 7.2, 6.6, 2.5, 1.4, 'core 0\nscans the flags', fs=6)
    arrow(ax, (2.5, 7.3), (3.4, 7.3), BLUE, text='header', ty=7.75)
    arrow(ax, (7.2, 7.3), (6.4, 7.3), RED, text='reads 64 flags\nuntil one says new', tx=6.85, ty=8.9, fs=5.4)
    ax.text(0.2, 5.6, 'cost: 0.1-0.3 us of polling per job, and the owner never sleeps', fontsize=5.8, color=RED, va='top')
    # after
    ax.text(0.2, 4.6, 'after', fontsize=6.5, color=GREY, va='top')
    box(ax, 0.3, 2.3, 2.2, 1.4, 'requester', fs=6)
    box(ax, 3.4, 1.9, 3.0, 2.2, 'job FIFO\n128 x 32 B\npush / pop / count', fc='#dfe9f3', fs=6)
    box(ax, 7.2, 2.3, 2.5, 1.4, 'core 0\nasleep until woken', fs=6)
    box(ax, 3.4, 0.3, 3.0, 1.0, 'scoreboard counters\npushed, returned', fc='#dfe9f3', fs=5.6)
    arrow(ax, (2.5, 3.0), (3.4, 3.0), BLUE, text='push: one write to a fixed\noffset of the owner\'s window', ty=4.65, fs=5.4)
    arrow(ax, (6.4, 3.0), (7.2, 3.0), GREEN, text='pop: 8 reads + 1 write', ty=3.75, fs=5.4)
    arrow(ax, (4.9, 1.9), (4.9, 1.3), BLUE, text='+1 per push', tx=5.9, ty=1.6, fs=5.2)
    arrow(ax, (6.4, 0.8), (8.45, 2.3), GREEN, text='wake: pushed > taken\nand a context free', tx=8.3, ty=1.0, fs=5.2)
    ax.text(0.2, -0.6, 'measured: 8x8 uniform 1606 -> 1755, convoy 1393 -> 1521 (+9 %)', fontsize=5.8, color=GREEN, va='bottom')


def unit2(ax):
    ax.set_xlim(0, 10); ax.set_ylim(-0.7, 10); ax.axis('off')
    ax.text(0.1, 9.7, 'Unit 2: command templates and the fetch unit', fontsize=7.5, fontweight='bold', color=INK, va='top')
    ax.text(0.2, 8.7, 'before: per batch, core 0 writes every command register itself', fontsize=6.2, color=GREY, va='top')
    box(ax, 0.3, 6.4, 2.4, 1.6, 'core 0', fs=6)
    box(ax, 4.2, 7.3, 2.2, 0.9, 'matrix engine', fs=5.8); box(ax, 4.2, 6.2, 2.2, 0.9, 'transpose engine', fs=5.8)
    arrow(ax, (2.7, 7.6), (4.2, 7.75), RED, text='13 + 13 writes', ty=8.05, tx=3.3, fs=5.4)
    arrow(ax, (2.7, 6.9), (4.2, 6.65), RED, text='10 writes', ty=6.15, tx=3.4, fs=5.4)
    ax.text(6.7, 7.2, '61 register writes per batch\nat 3.4 cycles each = 0.21 us,\nthe floor of software', fontsize=5.6, color=RED, va='center')
    ax.text(0.2, 5.3, 'after: the constant words sit in local memory once; core 0 writes 14 words and one pointer', fontsize=6.2, color=GREY, va='top')
    box(ax, 0.3, 2.4, 2.4, 1.6, 'core 0', fs=6)
    box(ax, 3.3, 3.0, 2.6, 1.9, 'command templates\nin local memory, 33 words\nper batch (19 constant,\n14 written per batch)', fc='#e3f0e3', fs=5.4)
    box(ax, 6.6, 2.4, 1.6, 1.6, 'fetch\nunit', fc='#e3f0e3', fs=6)
    box(ax, 8.5, 3.3, 1.4, 0.8, 'matrix', fs=5.6); box(ax, 8.5, 2.1, 1.4, 0.8, 'transpose', fs=5.6)
    arrow(ax, (2.7, 3.8), (3.3, 3.8), GREEN, text='14 words', ty=4.25, tx=2.15, fs=5.4)
    arrow(ax, (2.7, 2.6), (6.6, 2.6), GREEN, text='1 pointer write', tx=4.6, ty=2.15, fs=5.4)
    arrow(ax, (5.9, 4.0), (6.6, 3.8), BLUE, text='fetch\n33 words', ty=3.35, tx=6.2, fs=5.0)
    arrow(ax, (8.2, 3.5), (8.5, 3.7), BLUE); arrow(ax, (8.2, 2.9), (8.5, 2.5), BLUE)
    ax.text(8.9, 1.5, 'the unit writes the\nregisters itself,\n4 per cycle', fontsize=5.2, color=BLUE, ha='center', va='top')
    ax.text(0.2, -0.6, 'measured: per-batch cost on core 0 0.147 -> 0.078 us; 8x8 uniform 1755 -> 1835 (+4.5 %), convoy level', fontsize=5.8, color=GREEN, va='bottom')


def main():
    out = sys.argv[1]
    fig, axes = plt.subplots(1, 2, figsize=(8.75, 4.2))
    unit1(axes[0]); unit2(axes[1])
    fig.suptitle('Step 9: the two assists that take work off the owner\'s control core without a programmable unit', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=200); print('wrote', out)


if __name__ == '__main__':
    main()
