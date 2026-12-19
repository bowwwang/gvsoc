#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sparse-attention framework driver (experiments/sparse_attention_framework).

Step 2: imported LSA decode-step selection lists (scripts/sparse_attention_framework/lsa_trace.py) run through
the existing gather kernel on the 4x4 chip = the attention stage in dataflow A (requester gathers), with the
placement, row and interface switches of the agreed assumption set recorded in the manifest. Memory 'mem3d'
= stacked channels (3D), 'hbm' = edge channels (2D counterpart, same chip, the other memory silent).

Stages: step2 (first validation points) · collect. Reuses exp2_sweep (build/run), exp8_sweep (variant
model builds, metrics with the layout-aware static bound).
    python3 experiments/common/saf_sweep.py step2 --jobs 4 [--skip-hw] [--only NAME ...]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_sweep as X      # noqa: E402
import exp8_sweep as X8     # noqa: E402

RAWS = X.IMPL / 'build/sparse_sweep/saf'
DEST = X.EXP / 'sparse_attention_framework'
TRACES = X.IMPL / 'build/traces/lsa'


STRIPE_DEFAULT = 16        # tokens kept together on one channel (the user's decision of 2026-11-25: 16 is the default; stages
                           # defined before step 8 reproduce their records at the trace's 512-token block, see stage_points)


def point(name, memory, trace, placement='striped', rows='k', order='position', steps=32, requesters=16,
          interface='list_at_requester', query_at='requester', trial=0, window='none', compute='none', heads=8,
          ndesc=None, ctx_mult=16, **kw):
    # window='none' (round 1, agreed 2026-11-07): the sink + window rows are outside the benchmark, every query
    # gathers its top-k rows only; 'owner' / 'striped' keep the round-0 behaviour for reference runs.
    # compute (step 4): 'none' = gather only; 'scores' = Q.K^T + log-sum-exp on K rows; 'full' = attention on
    # K+V rows (rows='kv'); heads = query heads per KV head; ndesc = ring slots (default 3 with compute, else 2).
    kw.update(window=window, compute=compute, heads=heads)
    kw.setdefault('stripe_block', STRIPE_DEFAULT)
    if ndesc is not None:
        kw['ndesc'] = ndesc
    tm = json.loads((TRACES / trace / 'manifest.json').read_text())
    n = tm['world']['context'] + tm['world']['steps']
    n = -(-n // ctx_mult) * ctx_mult                  # the harness needs a context that is a multiple of the channel count
    extra = ''.join(f'        self.{k} = {v!r}\n' for k, v in dict(
        org='lsa', memory=memory, trace_dir=str(TRACES / trace), placement=placement, rows=rows, order=order,
        steps=steps, requesters=requesters, interface=interface, query_at=query_at, **kw).items())
    return dict(name=name, exp='lsa', org='lsa', memory=memory, l32=4, C=1, E=16, K=tm['lsa']['top_k'],
                trial=trial, gran='region', assign='owner', extra=extra, ctx=n, trace=trace,
                placement=placement, rows=rows, order=order, steps=steps, requesters=requesters,
                window=window, compute=compute, heads=heads, ndesc=ndesc,
                attn=kw.get('attn', 'v1'), dataflow=kw.get('dataflow', 'A'), qif=kw.get('qif', 1))


def stage_points(stage):
    global STRIPE_DEFAULT
    STRIPE_DEFAULT = 512 if stage.startswith(('step2', 'step3', 'step4', 'step5', 'step6', 'step7')) else 16   # records before step 8 were measured at 512
    pts = []
    if stage == 'step2':
        for memory in ('mem3d', 'hbm'):
            tag = '3d' if memory == 'mem3d' else '2d'
            pts.append(({}, point(f'step2/{tag}_striped_rl64/t0', memory, 'T1024k_rl64_s1')))
            pts.append(({}, point(f'step2/{tag}_striped_rl64_qiid/t0', memory, 'T1024k_rl64_qrl1_s1')))
            pts.append(({}, point(f'step2/{tag}_striped_rl1/t0', memory, 'T1024k_rl1_s1')))
        pts.append(({}, point('step2/3d_chunked_rl64/t0', 'mem3d', 'T1024k_rl64_s1', placement='chunked')))
        pts.append(({}, point('step2/3d_striped_rl64_kv/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', steps=16)))
    elif stage == 'step3':
        base = dict(memory='mem3d', trace='T1024k_rl64_s1')
        pts.append(({}, point('step3/3d_order_staggered/t0', **base, order='staggered')))
        pts.append(({}, point('step3/3d_single_requester/t0', **base, requesters=1, steps=1)))
        pts.append(({}, point('step3/3d_four_per_requester/t0', memory='mem3d', trace='T1024k_rl64_s64_s1', steps=64)))
        pts.append(({}, point('step3/3d_striped_rl64_seed2/t0', memory='mem3d', trace='T1024k_rl64_s2')))
        pts.append(({}, point('step3/3d_window_owner/t0', **base, window='owner')))      # reference: round-0 behaviour
        pts.append(({}, point('step3/2d_single_requester/t0', memory='hbm', trace='T1024k_rl64_s1', requesters=1, steps=1)))
    elif stage == 'step4':
        # bring-up: one requester, one query, full attention on K+V rows, 3-slot ring
        pts.append(({}, point('step4/bringup_3d_single_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full',
                              requesters=1, steps=1, ndesc=3)))
        # regression: gather only after the vector-unit fix in the model (round 1: 63.3 GB/s, 0.45 us)
        pts.append(({}, point('step4/3d_single_none/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='none', requesters=1, steps=1)))
        # the measurement set: both query models, 3D and 2D, full attention on K+V rows; scores-only on K rows
        for memory in ('mem3d', 'hbm'):
            tag = '3d' if memory == 'mem3d' else '2d'
            for qtag, trace in (('topic', 'T1024k_rl64_s1'), ('qiid', 'T1024k_rl64_qrl1_s1')):
                pts.append(({}, point(f'step4/{tag}_{qtag}_full/t0', memory, trace, rows='kv', compute='full', steps=16)))
                pts.append(({}, point(f'step4/{tag}_{qtag}_scores/t0', memory, trace, rows='k', compute='scores')))
        # ring depth: 2 slots (compute stalls the issue) vs the 3-slot default, 3D topic queries
        pts.append(({}, point('step4/3d_topic_full_ndesc2/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', steps=16, ndesc=2)))
        # diagnostics of the multi-requester hang (2026-11-07): two requesters, full attention
        pts.append(({}, point('step4/diag_3d_two_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=2, steps=2, ndesc=3)))
        pts.append(({}, point('step4/diag_3d_four_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=4, steps=4, ndesc=3)))
        pts.append(({}, point('step4/diag_3d_eight_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=8, steps=8, ndesc=3)))
        # two queries per requester on K+V rows (TCDM budget 2 x 8,192-row lists) with iid queries
        pts.append(({}, point('step4/3d_qiid_full_q2/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=32)))
        # diagnostic of the cluster-10 attention failure (2026-11-07): 16 requesters, one query each, scores only
        pts.append(({}, point('step4/diag_qchk_3d_scores/t0', 'mem3d', 'T1024k_rl64_s1', rows='k', compute='scores', steps=16)))
        # gather-only twins of the full-attention points (K+V rows, same queries) for the hidden-compute metric;
        # the 3D topic twin is round 1's step2/3d_striped_rl64_kv
        pts.append(({}, point('step4/3d_qiid_kv_none/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='none', steps=16)))
        pts.append(({}, point('step4/2d_topic_kv_none/t0', 'hbm', 'T1024k_rl64_s1', rows='kv', compute='none', steps=16)))
        pts.append(({}, point('step4/2d_qiid_kv_none/t0', 'hbm', 'T1024k_rl64_qrl1_s1', rows='kv', compute='none', steps=16)))
        pts.append(({}, point('step4/3d_qiid_kv_none_q2/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='none', steps=32)))
    elif stage == 'step4b':
        # P0 kernel (2026-11-09): S^T = K . Q^T and O^T += V^T . P^T with the keys / d as RedMule rows, softmax on
        # the four Spatz cores. Same points as step 4 (full on K+V rows, 16 queries; scores on K rows, 32 queries).
        pts.append(({}, point('step4b/bringup_3d_single_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full',
                              requesters=1, steps=1, attn='v2')))
        for memory in ('mem3d', 'hbm'):
            tag = '3d' if memory == 'mem3d' else '2d'
            for qtag, trace in (('topic', 'T1024k_rl64_s1'), ('qiid', 'T1024k_rl64_qrl1_s1')):
                pts.append(({}, point(f'step4b/{tag}_{qtag}_full/t0', memory, trace, rows='kv', compute='full', steps=16, attn='v2')))
                pts.append(({}, point(f'step4b/{tag}_{qtag}_scores/t0', memory, trace, rows='k', compute='scores', attn='v2')))
    elif stage == 'step4c':
        # Step 1 of the compute-scaling discussion (2026-11-10): the array shape. P.V as O^T = V^T . P^T (attn v2t)
        # so that both GEMMs have the keys / d as rows; the default 32x16 array as the kernel-form reference,
        # then a tall 64x16 array and an area-neutral 64x8 reshape (one arch line each).
        for v, tag in (({}, 'a32x16'), ({'rh': 64, 'rw': 16}, 'a64x16'), ({'rh': 64, 'rw': 8}, 'a64x8')):
            pts.append((v, point(f'step4c/{tag}_single_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full',
                                 requesters=1, steps=1, attn='v2t')))
            pts.append((v, point(f'step4c/{tag}_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v2t')))
            if tag != 'a32x16':
                pts.append((v, point(f'step4c/{tag}_3d_topic_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', steps=16, attn='v2t')))
    elif stage == 'step4d':
        # Final cluster for the memory study (2026-11-10): byte-based RedMule TCDM accounting (model), a decode-shaped
        # 128x8 array with one pass per W row (1,024 MAC/cycle), kernel v2t. ref* = the 32x16 array re-measured on
        # the byte-accounted model; the 16-requester points reuse the step-4 gather-only twins.
        pts.append(({}, point('step4d/ref32x16_single_v2/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v2')))
        pts.append(({}, point('step4d/ref32x16_single_v2t/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v2t')))
        big = {'rh': 128, 'rw': 8, 'rp': 0}
        pts.append((big, point('step4d/a128x8_single_v2t/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v2t')))
        # v3 = v2t + the two heads of a core interleaved in the softmax + K.Q^T of the next batch under the softmax
        pts.append((big, point('step4d/a128x8_single_v3/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3')))
        pts.append((big, point('step4d/a128x8_single_v3s/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3s')))
        pts.append((big, point('step4d/a128x8_single_v3p/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3p')))
        for memory in ('mem3d', 'hbm'):
            tag = '3d' if memory == 'mem3d' else '2d'
            for qtag, trace in (('topic', 'T1024k_rl64_s1'), ('qiid', 'T1024k_rl64_qrl1_s1')):
                pts.append((big, point(f'step4d/a128x8_{tag}_{qtag}_full/t0', memory, trace, rows='kv', compute='full', steps=16, attn='v3')))
                pts.append((big, point(f'step4d/a128x8_{tag}_{qtag}_scores/t0', memory, trace, rows='k', compute='scores', attn='v3')))
    elif stage == 'step5':
        # Dataflow B (owner computes) on the step-4d cluster: bring-up with one requester (16 owners, one job each),
        # then the eight 16-requester points, then queries in flight 2 on 32-query traces.
        big = {'rh': 128, 'rw': 8, 'rp': 0}
        pts.append((big, point('step5/b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B')))
        pts.append((big, point('step5/b_two/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=2, steps=2, attn='v3', dataflow='B')))
        for memory in ('mem3d', 'hbm'):
            tag = '3d' if memory == 'mem3d' else '2d'
            for qtag, trace in (('topic', 'T1024k_rl64_s1'), ('qiid', 'T1024k_rl64_qrl1_s1')):
                pts.append((big, point(f'step5/b_{tag}_{qtag}_full/t0', memory, trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
                pts.append((big, point(f'step5/b_{tag}_{qtag}_scores/t0', memory, trace, rows='k', compute='scores', attn='v3', dataflow='B')))
        for qif in (1, 2):
            pts.append((big, point(f'step5/b_3d_qiid_full_q2_qif{qif}/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=32, attn='v3', dataflow='B', qif=qif)))
            pts.append((big, point(f'step5/b_3d_topic_full_q2_qif{qif}/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', steps=32, attn='v3', dataflow='B', qif=qif)))
        # dataflow A with two queries per requester on the same cluster, for the in-flight comparison
        pts.append((big, point('step5/a_3d_qiid_full_q2/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=32, attn='v3')))
        pts.append((big, point('step5/a_3d_topic_full_q2/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', steps=32, attn='v3')))
    elif stage == 'step5pq':
        # calibration of the pull-Q protocol (the owner pulls Q with the list; the 4x4 set above pushed Q into the mailbox)
        big = {'rh': 128, 'rw': 8, 'rp': 0}
        pts.append((big, point('step5/pq_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
        pts.append((big, point('step5/pq_b_3d_topic_full/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
    elif stage == 'step5b':
        # eight Spatz cores (one head each) and hardware fp16 bookkeeping: dataflow B towards its channel bound;
        # the hw16_* points run the new kernel on the 4-Spatz cluster to separate the two effects
        big = {'rh': 128, 'rw': 8, 'rp': 0}; s8 = dict(big, spatz=8)
        pts.append((s8, point('step5/s8_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B')))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s8, point(f'step5/s8_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
            pts.append((s8, point(f'step5/s8_a_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3')))
            pts.append((big, point(f'step5/hw16_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
        pts.append((big, point('step5/hw16_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B')))
    elif stage == 'step5pf':
        # timeline runs (kernel markers on, perfetto.json + PNG from the perfetto step): structure, not headline numbers
        s8 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 8}
        pts.append((s8, point('step5/pf_s8_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', trace_stages=1)))
        pts.append((s8, point('step5/pf_s8_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', trace_stages=1)))
        pts.append((s8, point('step5/pf_s8_a_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', trace_stages=1)))
    elif stage == 'step5pre':
        # per-job prefetch of the owner (list, Q, Q^T, first descriptors and first K.Q^T of the next job under the
        # current job; partial returned without waiting), on the 8-Spatz cluster
        s8 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 8}
        pts.append((s8, point('step5/pre_s8_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B')))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s8, point(f'step5/pre_s8_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B')))
        pts.append((s8, point('step5/pre_pf_s8_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', trace_stages=1)))
        pts.append((s8, point('step5/pre_pf_s8_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', trace_stages=1)))
    elif stage == 'step5cc':
        # step 5d: core 0 as the owner's control core (no softmax), softmax on cores 1-8, the next job's state machine in
        # slices beside the softmax; nine Spatz cores and no plain core (variant _s9p0); the A point is the reference on it
        s9 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0}
        pts.append((s9, point('step5/cc_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9, point(f'step5/cc_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4)))
        pts.append((s9, point('step5/cc_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        pts.append((s9, point('step5/cc_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        pts.append((s9, point('step5/cc_s9_a_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3')))
        pts.append((s9, point('step5/cc_pf_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))   # four jobs per owner: the prefetch paths in minutes
        # step 5e: out-of-order retirement of the DMA read bursts (variant _o1: responses released in arrival order, several AXI
        # ids): a remote pull ahead of channel rows no longer holds the rows' data in the reorder buffer
        s9o1 = dict(s9, ooo=1)
        pts.append((s9o1, point('step5/o1_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        pts.append((s9o1, point('step5/o1_pf_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9o1, point(f'step5/o1_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4)))
        pts.append((s9o1, point('step5/o1_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
    elif stage == 'step5d2':
        # step 5e option D: a second DMA engine per cluster for cluster-to-cluster traffic (variant _d2: idma2, the pulls
        # and returns of dataflow B on it with their own sequence numbers), control-core kernel otherwise unchanged
        s9d2 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1}
        pts.append((s9d2, point('step5/d2_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        pts.append((s9d2, point('step5/d2_pf_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9d2, point(f'step5/d2_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4)))
        pts.append((s9d2, point('step5/d2_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, trace_stages=1)))
    elif stage == 'step5m8':
        # the 8x8 mesh: 64 clusters, 64 stacked channels, the 32 queries of the trace on the first 32 clusters
        # (the owners pull Q with the list, so the 64 partial slots and the 3-slot ring fit the 384 KB TCDM)
        m8 = {'rh': 128, 'rw': 8, 'rp': 0, 'mesh': 8}                  # the step-4d cluster on the 8x8 mesh
        for qtag, trace in (('topic', 'T1024k_rl64_s1'), ('qiid', 'T1024k_rl64_qrl1_s1')):
            pts.append((m8, point(f'step5/m8_a_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=32, requesters=32, attn='v3', ctx_mult=64)))
            pts.append((m8, point(f'step5/m8_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=32, requesters=32, attn='v3', dataflow='B', ctx_mult=64)))
    elif stage == 'step5x8':
        # step 5f (2026-11-13): A and B on the SAME cluster settings (nine Spatz cores, no plain core, second DMA engine,
        # variant _s9p0_d2) at 4x4 and 8x8; single-requester points with markers on both meshes for the Perfetto check
        s9d2 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1}
        pts.append((s9d2, point('step5/d2_pf_s9_a_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9d2, point(f'step5/d2_s9_a_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3')))
        # ring-depth sensitivity of B at 4x4 (the 8x8 B kernel must use three slots, see the m8d2 points)
        pts.append((s9d2, point('step5/nd3_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=3, trace_stages=1)))
        pts.append((s9d2, point('step5/nd3_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=3)))
        s8 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 8}                   # the ninth-core sensitivity of A, one requester
        pts.append((s8, point('step5/pf_s8_a_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1)))
        m8d2 = dict(s9d2, mesh=8)                                       # the 8x8 mesh: 64 clusters and channels, 32 requesters
        # B at 64 owners: the 64 partial slots (135 KB) plus the four-slot ring overflow the 384 KB TCDM by 12 KB -> three-slot ring
        pts.append((m8d2, point('step5/m8d2_pf_s9_a_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64)))
        pts.append((m8d2, point('step5/m8d2_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=3, trace_stages=1, ctx_mult=64)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((m8d2, point(f'step5/m8d2_s9_a_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=32, requesters=32, attn='v3', ctx_mult=64)))
            pts.append((m8d2, point(f'step5/m8d2_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=32, requesters=32, attn='v3', dataflow='B', control_core=1, ndesc=3, ctx_mult=64)))
        pts.append((m8d2, point('step5/m8d2_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=32, requesters=32, attn='v3', dataflow='B', control_core=1, ndesc=3, trace_stages=1, ctx_mult=64)))
    elif stage == 'step5m8sb':
        # 8x8 with the scoreboard kernel (2026-11-16): A and B on the same hardware (variant _m8_s9p0_d2_sb; the unit is
        # idle for A), 64-query traces (T..._q64: the 32-query traces extended, same first 32 queries), 64 and 32 requesters;
        # B at 64 owners keeps the three-slot ring (TCDM). Run order = priority: 64-requester iid A / iid B / convoy B first.
        m8sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1}
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        pts.append((m8sb, point('step5/m8sb_pf_s9_a_single/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64)))
        pts.append((m8sb, point('step5/m8sb_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64, **B)))
        for n in (64, 32, 16):
            for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1_q64'), ('topic', 'T1024k_rl64_s1_q64')):
                pts.append((m8sb, point(f'step5/m8sb_s9_a_3d_{qtag}_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64)))
                pts.append((m8sb, point(f'step5/m8sb_s9_b_3d_{qtag}_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64, **B)))
    elif stage == 'step5ks':
        # step 5g (2026-11-13): K/V split descriptors in dataflow B (K.Q^T from the K rows alone, V -> V^T once the V rows
        # land), control-core kernel with the second engine (variant _s9p0_d2), four-slot ring
        s9d2 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1}
        pts.append((s9d2, point('step5/ks_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=1)))
        pts.append((s9d2, point('step5/ks_pf_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=1)))
        pts.append((s9d2, point('step5/ks_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1)))   # no markers: the reference for the marker cost
        # trace_stages=2 (2026-11-16): the fine control-core breakdown (issue / prep / release / wait spans per batch)
        pts.append((s9d2, point('step5/ks_pf2_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=2)))
        pts.append((s9d2, point('step5/ks_pf2_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=2)))
        pts.append((s9d2, point('step5/ks_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1)))   # no markers: the reference-check failure of 2026-11-13 shows only without them
        # the O rescale as an in-place RedMule GEMM (o_rescale_rm=1) instead of core 0's strided vector multiply
        pts.append((s9d2, point('step5/ksr_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, o_rescale_rm=1, trace_stages=1)))
        pts.append((s9d2, point('step5/ksr_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, o_rescale_rm=1)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9d2, point(f'step5/ksr_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, o_rescale_rm=1)))
        pts.append((s9d2, point('step5/ksr_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, o_rescale_rm=1, trace_stages=1)))
        for lvl in (2, 3, 4, 5, 6):                                       # 6 = the transpose never under the back GEMM (front wait covers it)                                          # bisect of the failure: 2 = V^T always deferred, 3 = issue under the back GEMM, 4 = both, 5 = level 1 + P^T readback drain on the softmax cores
            pts.append((s9d2, point(f'step5/ks{lvl}_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=lvl)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9d2, point(f'step5/ks_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1)))
        pts.append((s9d2, point('step5/ks_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=1)))
    elif stage == 'step5sb':
        # step 5h stage 2 (2026-11-13): the cluster scoreboard (variant _sb: counters, start-on-event engines). sbh_* = the
        # step-5g kernel on the new hardware (regression); sb_* = the event-driven kernel (kernel cfg scoreboard=1)
        s9d2sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1}
        pts.append((s9d2sb, point('step5/sbh_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, trace_stages=1)))
        pts.append((s9d2sb, point('step5/sb_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1, trace_stages=1)))
        pts.append((s9d2sb, point('step5/sb_pf2_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1, trace_stages=2)))   # fine core-0 breakdown (open burst per batch)
        pts.append((s9d2sb, point('step5/sb_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)))
        pts.append((s9d2sb, point('step5/sb_pf_s9_b_3d_qiid_r4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', requesters=4, steps=4, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1, trace_stages=1)))
        for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1'), ('topic', 'T1024k_rl64_s1')):
            pts.append((s9d2sb, point(f'step5/sb_s9_b_3d_{qtag}_full/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)))
        pts.append((s9d2sb, point('step5/sb_pf_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1, trace_stages=1)))
    elif stage == 'step5bd':
        # Backdoor preload validation (2026-11-17): filed points rerun with the preload written through the timing-free
        # backdoor bus (the default from now on; SSW_PRELOAD_BACKDOOR=0 restores the NoC preload). Compare rate, window,
        # hot channel and the checks with the NoC-preload records (sb_pf_s9_b_single, sb_s9_b_3d_qiid_full, m8sb_*_qiid_r16).
        s9d2sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1}
        m8sb = dict(s9d2sb, mesh=8)
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        pts.append((s9d2sb, point('step5/bd_sb_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **B4)))
        pts.append((s9d2sb, point('step5/bd_sb_s9_b_3d_qiid_full/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, attn='v3', **B4)))
        pts.append((m8sb, point('step5/bd_m8sb_s9_a_3d_qiid_r16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64)))
        pts.append((m8sb, point('step5/bd_m8sb_s9_b_3d_qiid_r16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, **B8)))
    elif stage == 'step5m8bd':
        # The 8x8 series again with the backdoor preload (2026-11-17, user: "rerun the 8x8 series with the backdoor"): the same
        # 14 points as step5m8sb under new names (m8bd_*), a second realisation of every point from the other initial DRAM state.
        m8sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1}
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        for n in (64, 32, 16):
            for qtag, trace in (('qiid', 'T1024k_rl64_qrl1_s1_q64'), ('topic', 'T1024k_rl64_s1_q64')):
                pts.append((m8sb, point(f'step5/m8bd_s9_a_3d_{qtag}_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64)))
                pts.append((m8sb, point(f'step5/m8bd_s9_b_3d_{qtag}_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64, **B)))
        pts.append((m8sb, point('step5/m8bd_pf_s9_a_single/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64)))
        pts.append((m8sb, point('step5/m8bd_pf_s9_b_single/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64, **B)))
    elif stage == 'step6_4x4':
        # Step 6 phase 0 (2026-11-18, KB DISCUSSION_2026-11-18_skew-sweep-plan): the KV selection distribution sweep on the 4x4
        # to validate the flow (synthetic_selection.py traces, saf_selection_metrics.py, harness audits, plotter). Three traces:
        # the base shape of the real 4x4 iid trace (all 16 owners per query, query peak 2.4, uniform share), a high hot-owner
        # share (0.7 on 4 of 16 owners) and a high query peak (6); A and B on the same hardware, plus A on the real iid trace
        # (B on it is filed: sb_s9_b_3d_qiid_full, 534.6 GB/s). Backdoor preload.
        s9d2sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        for tag in ('share0.25_owners16_peak2.4', 'share0.7_owners16_peak2.4', 'share0.25_owners16_peak6'):
            trace = f'synthetic_1M_4x4_{tag}_seed1_q64'
            pts.append((s9d2sb, point(f'step6/4x4_A_{tag}_seed1_r16/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3')))
            pts.append((s9d2sb, point(f'step6/4x4_B_{tag}_seed1_r16/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', **B4)))
        pts.append((s9d2sb, point('step6/4x4_A_lsa-iid_seed1_r16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3')))
        pts.append((s9d2sb, point('step6/4x4_B_lsa-iid_seed1_r16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **B4)))   # the real-trace B reference with the backdoor preload (the filed one is NoC-preload)
    elif stage in ('step6_8x8_64req', 'step6_8x8_32req', 'step6_8x8_16req'):
        # Step 6 phases 1-2 (2026-11-18): the KV selection distribution sweep on the 8x8, one factor at a time around the base
        # shape of the real iid trace (46 owners per query, query peak 4.1, uniform hot-owner share 0.25 on 16 of 64 owners):
        # hot-owner share {0.25, 0.55, 0.85}, owners per query {16, 46, 64}, query peak {1, 4.1, 16}; A and B on the series
        # hardware, backdoor preload; 64 requesters first (phase 1), then 32 and 16 (phase 2; the metrics are measured on the
        # first 32 / 16 queries). Record word per factor: hot-share-sweep, owners-per-query-sweep, query-peak-sweep.
        n = int(stage.split('_')[2][:-3])
        m8sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        for tag in ('share0.25_owners46_peak4.1', 'share0.55_owners46_peak4.1', 'share0.85_owners46_peak4.1',
                    'share0.25_owners16_peak4.1', 'share0.25_owners64_peak4.1', 'share0.25_owners46_peak1', 'share0.25_owners46_peak16'):
            trace = f'synthetic_1M_8x8_{tag}_seed1_q64'
            pts.append((m8sb, point(f'step6/8x8_A_{tag}_seed1_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64)))
            pts.append((m8sb, point(f'step6/8x8_B_{tag}_seed1_r{n}/t0', 'mem3d', trace, rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64, **B8)))
    elif stage == 'step6_trace':
        # Marker runs for the discussion of the query tail and the busiest owner's channel occupancy (2026-11-19): B on the 8x8
        # base and query-peak-16 traces at 16 requesters with coarse markers (annot instruction, zero cost), converted to Perfetto.
        m8sb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        for tag in ('share0.25_owners46_peak4.1', 'share0.25_owners46_peak16'):
            pts.append((m8sb, point(f'step6/8x8_B_{tag}_seed1_r16_markers/t0', 'mem3d', f'synthetic_1M_8x8_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, trace_stages=1, **B8)))
    elif stage == 'step7_trace_4x4':
        # Marker runs for the user's verification of the step-7 findings in the trace (2026-11-24): the 4x4 real iid trace at
        # 16 requesters with the incremental merge (I1), to set against the baseline marker run of step6_trace_4x4.
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_markers_merge-incremental/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, merge_incremental=1, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_markers_merge-incremental-run-ahead-4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, merge_incremental=1, run_ahead=4, **B4)))   # the job-gap question of 2026-11-24: does depth 4 close the gap before job k+2?
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_markers_early-take/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, **B4)))   # I2b on the stack, for the job-gap check
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_markers_take-first/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1, **B4)))   # I2c on the stack
        pts.append((s9wb, point('step8/4x4_B_lsa-iid_seed1_r16_markers_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, stripe_block=16, merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1, **B4)))   # step 8: the 16-token striping trace (user, 2026-11-24)
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_markers_job-order-rotate/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, job_order=1, **B4)))   # the fair order question of 2026-11-24: each owner starts its job scan at its own slot (baseline otherwise)
    elif stage == 'step8_4x4':
        # Step 8 (2026-11-24, user: handle the channel imbalance directly, in the closed batch that the per-layer sync imposes):
        # lever 1, the striping granularity. The kept step-7 stack (I1 + I8 + I2 + I2b + I2c), the three 4x4 shapes at 16
        # requesters, 128-, 64- and 16-token blocks against the 512-token reference (the step-7 take-first points).
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        stack = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        for sb in (128, 64, 16):
            for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
                pts.append((s9wb, point(f'step8/4x4_B_{tag}_seed1_r16_stripe{sb}/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=sb, **stack, **B4)))
            pts.append((s9wb, point(f'step8/4x4_B_lsa-iid_seed1_r16_stripe{sb}/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=sb, **stack, **B4)))
        # second batch (2026-11-24 15:10): the synthetic shapes define hotness per 512-token block owner, so re-striping dissolves
        # them by construction; the real convoy trace (queries sharing topics, load skew 2.3) is the test of finer striping
        # against real hotness; and the uniform trace at 4- and 1-token blocks finds the locality knee
        for sb in (512, 64, 16):
            pts.append((s9wb, point(f'step8/4x4_B_lsa-convoy_seed1_r16_stripe{sb}/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=sb, **stack, **B4)))
        for sb in (4, 1):
            pts.append((s9wb, point(f'step8/4x4_B_lsa-iid_seed1_r16_stripe{sb}/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=sb, **stack, **B4)))
    elif stage == 'step8_rebench_4x4':
        # Re-benchmark at the 16-token default (user, 2026-11-25): the 4x4, 16 requesters, uniform (real iid) list. The kept-stack
        # B point exists (step8 stripe16, 670.0 GB/s); here its companions: dataflow A, and the plain scoreboard B (before step 7).
        # Both on the _wb variant (the write-path fix touches writes only; A has none across the mesh), so no hardware rebuild.
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        pts.append((s9wb, point('step8/4x4_A_lsa-iid_seed1_r16_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16)))
        pts.append((s9wb, point('step8/4x4_B_lsa-iid_seed1_r16_stripe16_before-step7/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **B4)))
    elif stage == 'step8_8x8':
        # Step 8 on the 8x8 (user, 2026-11-25): 16 requesters, the real iid and convoy lists, dataflow B with the five step-7
        # changes, at 512 / 64 / 16-token striping: the channel balance and the first run of the step-7 changes at 64 owners.
        # 512 KiB local memory: at 64 owners the kernel with the five changes needs 396 KiB (64 result slots of 2 KiB, four job
        # contexts, the arrival ring, the merge state), 12 KiB over the 384 KiB variant (user's rule: up to 512 KiB with a justification)
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            for sb in (512, 64, 16):
                pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r16_stripe{sb}/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=sb, **five, **B8)))
    elif stage == 'step8_trace_8x8':
        # The 8x8 iid point at 512-token striping stalled after its window (2026-11-25 15:40: all 64 clusters past the window, no
        # report line, cores spinning): the same shape with the coarse markers to see where each cluster waits.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        pts.append((m8wb, point('step8/8x8_B_lsa-convoy_seed1_r16_markers_stripe16/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, **five, **B8)))   # the trace the user asked for (2026-11-25)
        for nreq in (32, 64):                                                                                   # the user's trace files (2026-11-25): the 16-token settings at 32 and 64 requesters
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
                pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r{nreq}_markers_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=nreq, requesters=nreq, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, **five, **B8)))
        pts.append((m8wb, point('step8/8x8_B_lsa-iid_seed1_r16_markers_stripe512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=512, trace_stages=1, **five, **B8)))
    elif stage == 'step8_trace_fine':
        # The user's question (2026-11-26): what core 0 does per job and how long each step takes, on the loaded 8x8 (uniform, 64
        # requesters, 16-token blocks) where the owner's control core paces the chip, and on the 4x4 (16 requesters) for comparison.
        # trace_stages=2 = the fine control-core markers (list and Q pulls, context reset, Q^T enqueue, per batch the K and V
        # issues, the three enqueues and the batch-table publish); they add a few register writes per step, so the headline rate
        # of these points is not comparable (coarse marker runs are 1-2 % under the unmarked ones; the fine ones more).
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        pts.append((s9wb, point('step8/4x4_B_lsa-iid_seed1_r16_markers-fine_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, **five, **B4)))
        pts.append((m8wb, point('step8/8x8_B_lsa-iid_seed1_r64_markers-fine_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, **five, **B8)))
    elif stage == 'step8_core0_4x4':
        # Step 8, core 0's per-job work (user's go-ahead 2026-11-26, KB step-8 note §10): the software changes one set at a time on
        # the 4x4 at 16 requesters, 16-token blocks, against the kept five step-7 changes. Set 1 = no output zeroing (the first
        # back GEMM writes from zero), the query transposed by the requester, the take without counter reads.
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        set1 = dict(back_from_zero=1, qt_from_requester=1, cheap_take=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb, point(f'step8/4x4_B_{tag}_seed1_r16_no-zeroing-qt-sent-cheap-take_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **five, **set1, **B4)))
        pts.append((s9wb, point('step8/4x4_B_lsa-iid_seed1_r16_markers-fine_no-zeroing-qt-sent-cheap-take_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, **five, **set1, **B4)))
    elif stage == 'step8_core0_4x4_batch':
        # Set 2 = 96-row batches (gather batch 192: a 64-token job is one batch; +81 KiB of landing slots and buffers, so the 4x4
        # runs on its 512 KiB variant; the set-1 reference is rerun on that variant for a like-for-like comparison).
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        set1 = dict(back_from_zero=1, qt_from_requester=1, cheap_take=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_no-zeroing-qt-sent-cheap-take_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **five, **set1, **B4)))
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_batch96_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, batch=192, **five, **set1, **B4)))
        pts.append((s9wb5, point('step8/4x4_B_lsa-iid_seed1_r16_markers-fine_batch96_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, batch=192, trace_stages=2, **five, **set1, **B4)))
    elif stage == 'step8_core0_4x4_merge':
        # Set 3 = the merge core (Spatz core 8 folds the partials from the pending list and watches job completions; the partial
        # return is a conditioned DMA issued at the open; no arrival ring), on top of sets 1 and 2, 4x4 on the 512 KiB variant.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        all3 = dict(merge_incremental=1, arrival_queue=0, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_merge-core_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **all3, **B4)))
        pts.append((s9wb5, point('step8/4x4_B_lsa-iid_seed1_r16_markers-fine_merge-core_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, **all3, **B4)))
        # 15:30: the merge core with the arrival ring back (one word read per visit instead of a scan of the pending list) and the
        # completion watch on every visit: the pending-list scan grew with the unfolded partials, so the watch (and the contexts
        # it frees) lagged most on the clusters whose partials arrive last, owners done in cluster order 87-162 us at 64 requesters
        all3r = dict(all3, arrival_queue=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_merge-core-ring_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **all3r, **B4)))
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_merge-core-sleep_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, mc_sleep=1, **all3r, **B4)))   # the merge core sleeping between job completions (16:00)
    elif stage == 'step8_core0_8x8':
        # The 8x8 comparison the user asked for: uniform list, 64 requesters, 16-token blocks, with sets 1+2 and with all three,
        # each with a fine-marker twin (core 0's time per job against the §9 trace); convoy with all three.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        set12 = dict(back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192)
        all3 = dict(merge_incremental=1, arrival_queue=0, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1)
        U = ('lsa-iid', 'T1024k_rl64_qrl1_s1_q64')
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_batch96_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, **five, **set12, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers-fine_batch96_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, **five, **set12, **B8)))
        for tag, trace in (U, ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r64_merge-core_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, **all3, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers-fine_merge-core_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, **all3, **B8)))
        all3r = dict(all3, arrival_queue=1)                                                                    # the ring-based merge core (15:30)
        for tag, trace in (U, ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r64_merge-core-ring_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, **all3r, **B8)))
            pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r64_merge-core-sleep_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, mc_sleep=1, **all3r, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers-fine_merge-core-ring_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, **all3r, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers-fine_merge-core-sleep_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, mc_sleep=1, **all3r, **B8)))
    elif stage == 'step8_core0_8x8_diag':
        # 2026-11-26 11:40: the three 8x8 points at 64 requesters (sets 1+2, with and without the merge core) hung at the window
        # start (no engine activity after the preload). Bisect at 16 requesters with the coarse markers, so that the last stage
        # reached shows in the trace: (A) set 1 alone at the default batch, (B) set 1 with 96-row batches.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        set1 = dict(back_from_zero=1, qt_from_requester=1, cheap_take=1)
        U = ('lsa-iid', 'T1024k_rl64_qrl1_s1_q64')
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r16_markers_no-zeroing-qt-sent-cheap-take_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, **five, **set1, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r16_markers_batch96_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, batch=192, **five, **set1, **B8)))
        # 12:20: both pass at 16 requesters (776.7 / 788.5 GB/s). The same two at 64 requesters, where the hang was seen.
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers_no-zeroing-qt-sent-cheap-take_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, **five, **set1, **B8)))
        pts.append((m8wb, point(f'step8/8x8_B_{U[0]}_seed1_r64_markers_batch96_stripe16/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=1, batch=192, **five, **set1, **B8)))
    elif stage == 'step8_core0_4x4_lock':
        # 2026-11-26 14:40: the merge core's lock. The sync-memory ticket serialises the 64 clusters (one shared memory); test the
        # local-memory atomic (1) and Peterson without a fence (2) on the 4x4 uniform point, then the 8x8 with the one that passes.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        all3 = dict(merge_incremental=1, arrival_queue=0, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1)
        for kind, word in ((1, 'lock-local-atomic'), (2, 'lock-peterson')):
            pts.append((s9wb5, point(f'step8/4x4_B_lsa-iid_seed1_r16_merge-core-{word}_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, mc_lock=kind, **all3, **B4)))
    elif stage == 'step8_group_4x4':
        # Owner groups (user's idea 2026-11-26, KB step-8 note §15): pairs on the 4x4 for the functional check and a short
        # comparison against the all-three-sets points (merge core sleeping), 16 requesters, 16-token blocks, 512 KiB variant.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_owner-pairs_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, owner_group=2, **kept, **B4)))
    elif stage == 'step8_group_8x8':
        # Owner groups on the 8x8 at 64 requesters: pairs and quads, uniform and convoy, with a fine-marker twin for each uniform point.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for G, word in ((2, 'owner-pairs'), (4, 'owner-quads')):
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
                pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r64_{word}_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=G, **kept, **B8)))
            pts.append((m8wb, point(f'step8/8x8_B_lsa-iid_seed1_r64_markers-fine_{word}_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=G, trace_stages=2, **kept, **B8)))
    elif stage == 'step8_group_8x8_single':
        # 2026-11-27: why does a remote row cost 0.5-1 us more? One requester on the 8x8 (no other traffic): the request latency
        # without groups and with pairs separates the path's own cost from contention with the partner's engine.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for G, word in ((1, 'single'), (2, 'single-owner-pairs'), (4, 'single-owner-quads')):
            pts.append((m8wb, point(f'step8/8x8_B_lsa-iid_seed1_r1_{word}_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=1, requesters=1, attn='v3', ctx_mult=64, stripe_block=16, owner_group=G, **kept, **B8)))
    elif stage == 'step8_group_8x8_ni128':
        # 2026-11-27: the gather engine's ceiling (~43 GB/s busy, with or without groups) looks like the network interface's
        # outstanding-request cap (64 bursts of 256 B over a ~400 ns round trip = 41 GB/s; every row, local or remote, passes
        # the tile's NI). Same two uniform points at 64 requesters on a variant with 128 outstanding requests per interface.
        m8ni = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'ni': 128}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        pts.append((m8ni, point('step8/8x8_B_lsa-iid_seed1_r64_merge-core-sleep_stripe16-ni128/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, **kept, **B8)))
        pts.append((m8ni, point('step8/8x8_B_lsa-iid_seed1_r64_owner-pairs_stripe16-ni128/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=2, **kept, **B8)))
    elif stage == 'step8_group_4x4_debug':
        # 2026-11-27 12:00 (user: debug the pairs loss on the 4x4): the kept kernel without groups and with pairs, raw traces kept
        # for the row-level matching (engine issue -> channel arrival), plus pairs at 32- and 64-token blocks to test the locality
        # hypothesis (two owners' streams interleaving at a channel break the row-buffer runs; longer blocks restore them).
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        pts.append((s9wb5, point('step8/4x4_B_lsa-iid_seed1_r16_debug-no-groups_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **kept, **B4)))
        for sb in (16, 32, 64):
            pts.append((s9wb5, point(f'step8/4x4_B_lsa-iid_seed1_r16_debug-owner-pairs_stripe{sb}-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=sb, owner_group=2, **kept, **B4)))
    elif stage == 'step8_group_4x4_noc':
        # 2026-11-27 12:30: the pairs loss on the 4x4 sits on the data's way back from the channel into the engine (39 -> 232 ns per
        # row, local and remote alike; the request path and the DRAM unchanged). Two probes: out-of-order retirement of the engine's
        # reorder buffer (variant o1, the rows of two channels arrive interleaved), and a 1024-bit mesh link / port (the engine's one
        # inbound port now merges two response streams).
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        base = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        for var, word in ((dict(base, ooo=1), 'ooo-retire'), (dict(base, lw=1024), 'link1024')):
            pts.append((var, point(f'step8/4x4_B_lsa-iid_seed1_r16_debug-owner-pairs-{word}_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, owner_group=2, **kept, **B4)))
            pts.append((var, point(f'step8/4x4_B_lsa-iid_seed1_r16_debug-no-groups-{word}_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, **kept, **B4)))
    elif stage == 'step8_group_8x8_link1024':
        # 2026-11-27 12:20: on the 4x4 the pairs loss was the tile's 64 B/cycle inbound port merging two full-rate response streams
        # (1024-bit links: return path 232 -> 40 ns, pairs 607 -> 740 GB/s). The same probe on the 8x8 at 64 requesters.
        m8lw = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'lw': 1024}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        U = ('lsa-iid', 'T1024k_rl64_qrl1_s1_q64')
        pts.append((m8lw, point(f'step8/8x8_B_{U[0]}_seed1_r64_merge-core-sleep_stripe16-link1024/t0', 'mem3d', U[1], rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, **kept, **B8)))
        for tag, trace in (U, ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8lw, point(f'step8/8x8_B_{tag}_seed1_r64_owner-pairs_stripe16-link1024/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=2, **kept, **B8)))
    elif stage == 'step8_group_8x8_order':
        # 2026-11-27 13:10 (user's question: how much does the channel order give?): the 4x4 is mixed (uniform -8 %, convoy +11 %);
        # the same two points on the loaded 8x8 (64 requesters, 512-bit links) against pairs in position order (1842 / 1471 GB/s).
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r64_owner-pairs-channel-order_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=2, group_order=1, **kept, **B8)))
    elif stage == 'step8_group_4x4_fifo':
        # 2026-11-27 14:30 (user's hypothesis: a deeper buffer in front of the tile's inbound lane should absorb the two streams'
        # overlap). The router's input FIFOs feed that lane, one per input port (loopback stream and partner's stream in different
        # FIFOs): depth 2 (kept) -> 8 and 64 flits, pairs on the 4x4, uniform and convoy, 16-token blocks, 512-bit links.
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for fifo in (8, 64):
            var = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'fifo': fifo}
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
                pts.append((var, point(f'step8/4x4_B_{tag}_seed1_r16_owner-pairs_stripe16-tcdm512-router-fifo{fifo}/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, owner_group=2, **kept, **B4)))
    elif stage == 'step8_group_4x4_voq':
        # 2026-11-27 14:30: router input FIFOs of 8 / 64 flits gave pairs +3 / +8 % (uniform), +5 / +10 % (convoy) on the 4x4. Is the
        # mechanism head-of-line blocking in the wide router's local input FIFO (the tile's own channel feeds both the loopback and
        # the partner from one FIFO)? Virtual output queues at the kept depth (mode 1: shared capacity) and large ones (mode 2, 8 per output).
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for mode, word in ((1, 'voq-shared'), (2, 'voq-large')):
            var = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'router_mode': mode}
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
                pts.append((var, point(f'step8/4x4_B_{tag}_seed1_r16_owner-pairs_stripe16-tcdm512-router-{word}/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, owner_group=2, **kept, **B4)))
    elif stage == 'step8_group_8x8_fifo':
        # 2026-11-27 14:30: the 64-flit router input FIFOs on the loaded 8x8 (pairs, 64 requesters) against 1842 / 1471 GB/s at depth 2.
        m8f = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'fifo': 64}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8f, point(f'step8/8x8_B_{tag}_seed1_r64_owner-pairs_stripe16-router-fifo64/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, owner_group=2, **kept, **B8)))
    elif stage == 'step9_precomp_4x4':
        # 2026-12-01 step 9 phase 2 (user: the precomputed command block on the 4x4): the job's command words built at take time,
        # the open a loop of posted stores (kernel flag precompute=1); no groups; uniform and convoy at 16 requesters, 16-token
        # blocks, against the kept kernel (674.8 / 614.4 GB/s); fine-marker twins of both kernels for core 0's time per job.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step9/4x4_B_{tag}_seed1_r16_precomputed-block_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, precompute=1, **kept, **B4)))
        pts.append((s9wb5, point('step9/4x4_B_lsa-iid_seed1_r16_markers-fine_precomputed-block_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, precompute=1, **kept, **B4)))
        pts.append((s9wb5, point('step9/4x4_B_lsa-iid_seed1_r16_markers-fine_merge-core-sleep_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, **kept, **B4)))
    elif stage == 'step9_fifo_4x4':
        # 2026-12-02 step 9 unit 1 (user: the job FIFO on the 4x4): the owner's headers in a hardware queue (model job_fifo, variant
        # jf=1), core 0 asleep until a header is pushed and a context is free, no mailbox scan; uniform and convoy at 16 requesters,
        # 16-token blocks, no groups, against the kept kernel (674.8 / 614.4; fine twin 676.1); a fine-marker twin for core 0's steps.
        s9jf = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9jf, point(f'step9/4x4_B_{tag}_seed1_r16_job-fifo_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, job_fifo=1, **kept, **B4)))
        pts.append((s9jf, point('step9/4x4_B_lsa-iid_seed1_r16_markers-fine_job-fifo_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, job_fifo=1, **kept, **B4)))
    elif stage == 'step9_fifo_8x8':
        # 2026-12-02 step 9 unit 1 on the loaded 8x8 (64 requesters, no groups, 512-bit links): the job FIFO against the kept kernel
        # (1606 / 1393 GB/s; fine twin: core 0 ~0.85 us per job, pitch 0.95 us); uniform and convoy, a fine-marker twin for uniform.
        m8jf = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8jf, point(f'step9/8x8_B_{tag}_seed1_r64_job-fifo_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, job_fifo=1, **kept, **B8)))
        pts.append((m8jf, point('step9/8x8_B_lsa-iid_seed1_r64_markers-fine_job-fifo_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, job_fifo=1, **kept, **B8)))
    elif stage == 'step9_cblk_4x4':
        # 2026-12-02 step 9 unit 2 (user: the command-block fetch on the 4x4): the three engine commands of a batch as a 33-word
        # block in local memory and one pointer write (model cmd_fetch, variant cb=1), on top of the job FIFO (jf=1); uniform and
        # convoy at 16 requesters, 16-token blocks, no groups, against the job-FIFO points (712.7 / 634.5; fine twin 706.8).
        # First form (14:45, record word command-block): the whole 33-word block rewritten per batch, 701.2 / 636.1, 0.129 us per batch on
        # core 0 against 0.147 for the direct enqueues. Second form (command-template): the constant words set once per (context, parity)
        # at the window start, 14 batch-specific words per batch.
        s9cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9cb, point(f'step9/4x4_B_{tag}_seed1_r16_job-fifo-command-template_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, cmd_block=1, **kept, **B4)))
        pts.append((s9cb, point('step9/4x4_B_lsa-iid_seed1_r16_markers-fine_job-fifo-command-template_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=2, cmd_block=1, **kept, **B4)))
    elif stage == 'step9_cblk_8x8':
        # 2026-12-02 step 9 unit 2 on the loaded 8x8 (64 requesters, no groups): the command templates on top of the job FIFO,
        # against the job-FIFO points (1755 / 1521; fine twin: open 0.70 us, pitch 0.93 us); uniform, convoy, a fine twin for uniform.
        m8cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            pts.append((m8cb, point(f'step9/8x8_B_{tag}_seed1_r64_job-fifo-command-template_stripe16/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, cmd_block=1, **kept, **B8)))
        pts.append((m8cb, point('step9/8x8_B_lsa-iid_seed1_r64_markers-fine_job-fifo-command-template_stripe16/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, cmd_block=1, **kept, **B8)))
    elif stage == 'step9_trace_convoy_8x8':
        # 2026-12-02 16:00 (user: the convoy trace, why its owners are engine-bound): the convoy 8x8 point with fine markers, with the
        # job FIFO + command templates (1488 GB/s plain) and with the job FIFO alone (1521), for Perfetto.
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1)
        m8cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        m8jf = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1}
        pts.append((m8cb, point('step9/8x8_B_lsa-convoy_seed1_r64_markers-fine_job-fifo-command-template_stripe16/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, cmd_block=1, **kept, **B8)))
        pts.append((m8jf, point('step9/8x8_B_lsa-convoy_seed1_r64_markers-fine_job-fifo_stripe16/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, trace_stages=2, **kept, **B8)))
    elif stage == 'step9_stripe_convoy_8x8':
        # 2026-12-02 17:00 (user's question: finer striping for the convoy list?): offline, the convoy 8x8 rows per owner go from 1.65x the
        # mean at 16 tokens to 1.22x at 8 and 1.12x at 4 (uniform 1.11 -> 1.08 -> 1.04); the cost is DRAM row activations (4x4 uniform at 4
        # tokens: act/entry 0.53 -> 1.31). The convoy 8x8 at 8 and 4 tokens with the job FIFO + command templates (16 tokens: 1488 / 1531).
        m8cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        for sb in (8, 4):
            pts.append((m8cb, point(f'step9/8x8_B_lsa-convoy_seed1_r64_job-fifo-command-template_stripe{sb}/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=sb, **kept, **B8)))
    elif stage == 'step9_slots_convoy_8x8':
        # 2026-12-02 17:30 (user: why the busiest 8x8 channels sit at 72 % while the 4x4's reach 86 %): the heavy owners' gather engines
        # issue rows at 2-3 ns intervals but idle 64 % of their span waiting for a landing slot (the slot of batch g is free after batch
        # g's back GEMM, ~1.5 us after its gather; 3 slots on the 8x8 vs 4 on the 4x4) and the convoy jobs end in small tail batches
        # (96 + 20) that hold a slot for the chain's fixed latency with little data. Three fixes, convoy 8x8 with both units:
        # one more slot (ndesc=4; the 8x8 kernel has 52 KiB of local memory left, one slot is 48), equal batches (116 -> 58 + 58), both.
        B8 = dict(dataflow='B', control_core=1, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        m8cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        for nd, eb, word in ((4, 0, 'four-slots'), (3, 1, 'even-batches'), (4, 1, 'four-slots-even-batches')):
            pts.append((m8cb, point(f'step9/8x8_B_lsa-convoy_seed1_r64_job-fifo-command-template-{word}_stripe16/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=16, ndesc=nd, even_batch=eb, **kept, **B8)))
    elif stage == 'step9_stripe_uniform_8x8':
        # 2026-12-02 17:50: the uniform 8x8 at 8 tokens with both units (16 tokens: 1835), for the striping decision (offline balance 1.11 -> 1.08).
        m8cb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        pts.append((m8cb, point('step9/8x8_B_lsa-iid_seed1_r64_job-fifo-command-template_stripe8/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=8, **kept, **B8)))
    elif stage == 'step9_stripe_baseline_8x8':
        # 2026-12-03 (user: one question at a time; first the striping granularity): the KV cache striped in blocks of 16, 8, 4, 2 and 1
        # tokens on the 8x8 at 64 requesters, uniform and convoy, with the kept kernel of the end of step 8 (no job FIFO, no command
        # templates: the clean baseline). Reported: the workload skew, the aggregate DRAM throughput, the access locality (activations
        # per entry, channel efficiency while active).
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for sb in (16, 8, 4, 2, 1):
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
                pts.append((m8wb, point(f'step9/8x8_B_{tag}_seed1_r64_baseline_stripe{sb}/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=sb, **kept, **B8)))
    elif stage == 'step9_stripe_pair_slots_8x8':
        # 2026-12-03 19:10: the pair gather lost 7-9 % against the kept kernel at 16/8/4 tokens on the 8x8 although the activations
        # per entry halved: the score GEMM now waits for the whole batch, the chain per batch is longer, and three landing slots
        # pace the owner (window +6-8 %, core 0's open time -10 %). The predicted remedy: a fourth slot (ndesc=4, as the four-slots
        # probe of 2026-12-02), pair gather, uniform and convoy at 8 and 4 tokens, same hardware build.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for sb in (8, 4):
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
                pts.append((m8wb, point(f'step9/8x8_B_{tag}_seed1_r64_pair-gather-four-slots_stripe{sb}/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=sb, pair_gather=1, **kept, **B8)))
    elif stage == 'step9_trace_pair_8x8':
        # 2026-12-03 21:00: the pair gather's 4-9 % loss at 16-4 tokens is not the landing-slot count (a fourth slot gave 1445
        # against 1511 with three on the convoy at 8 tokens): coarse-marker twins of the kept kernel and the pair gather, uniform
        # at 8 tokens, for the per-batch chain in the Gantt (where the owner's time goes with one descriptor per batch).
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for word, flags in (('baseline', {}), ('pair-gather', dict(pair_gather=1))):
            pts.append((m8wb, point(f'step9/8x8_B_lsa-iid_seed1_r64_markers_{word}_stripe8/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=8, trace_stages=1, **flags, **kept, **B8)))
    elif stage == 'step9_debug_4x4_baseline':
        # 2026-12-03 15:40: the 8x8 striping baseline (kept kernel, no units) hung after the window barrier (no DRAM transaction
        # up to 4 ms of simulated time, timeout 124 on every point). The no-unit kernel has not run since the 12-02 unit edits:
        # the 4x4 kept point at 16 requesters with coarse markers, to see where it stops.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        pts.append((s9wb5, point('step9/4x4_B_lsa-iid_seed1_r16_markers_baseline_stripe16-tcdm512/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, trace_stages=1, **kept, **B4)))
    elif stage == 'step9_pair_4x4':
        # 2026-12-03 (user: the pair gather, 'go ahead'): the two-destination gather descriptor (model dmdstb + dmcpyi config bit 3;
        # kernel flag pair_gather): one 512 B read per token, the K row landing at the slot and the V row behind it, one descriptor
        # per batch. The 4x4 at 16 requesters, 16-token blocks, kept kernel, uniform and convoy: the harness checks the attention
        # result (correctness of the split landing), then the first numbers against the kept kernel (674.8 / 614.4 GB/s).
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step9/4x4_B_{tag}_seed1_r16_pair-gather_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, pair_gather=1, **kept, **B4)))
    elif stage in ('step10_ceiling_4x4', 'step10_ceiling_8x8'):
        # 2026-12-11 (user: the goal is above 80 % channel bandwidth used while active; protocol note "the goal in numbers"):
        # the DRAM ceiling at 4- and 8-token striping blocks. Every cluster gathers, back to back and with no compute, the rows
        # of every query that live on its own channel (exp2 local_only: the stream an owner serves in dataflow B without the
        # job protocol); dataflow A gather kernel, K+V rows, the owner's batch of 96 tokens, four ring slots so that three
        # descriptors are in flight. The number wanted: used/available while active per channel (plot_saf_channels.py).
        # Same hardware variants as the pitch stages so that the two 4x4 stages share one build, and the two 8x8 stages another.
        if stage == 'step10_ceiling_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1', 16, '4x4'
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1_q64', 64, '8x8'
        for b in (4, 8):
            pts.append((v, point(f'step10/{tag}_A_lsa-iid_seed1_r{n}_local-only_stripe{b}/t0', 'mem3d', trace, rows='kv', compute='none',
                                 steps=n, requesters=n, ctx_mult=n, stripe_block=b, local_only=1, ndesc=4, batch=192)))
    elif stage in ('step10_pitch_4x4', 'step10_pitch_8x8'):
        # 2026-12-11: the pitch anatomy of the uniform point at 4-token blocks, with fine markers: the job pitch of an owner split
        # into control work, chain latency uncovered by the contexts, and gather time (head_blocking.py / job_pitch.py). The
        # kernel of the striping decision (job FIFO + command templates, 16 tokens: 1835 GB/s on the 8x8).
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_pitch_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1', 16, '4x4'
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1_q64', 64, '8x8'
        pts.append((v, point(f'step10/{tag}_B_lsa-iid_seed1_r{n}_markers-fine_job-fifo-command-template_stripe4/t0', 'mem3d', trace, rows='kv',
                             compute='full', steps=n, requesters=n, attn='v3', ctx_mult=n, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage == 'step10_shape_8x8':
        # 2026-12-11 (the user: the cheap test first): the descriptor shape on the uniform 8x8 at 4-token blocks with the job FIFO and
        # the templates (1855 GB/s, 59 % while active). The 8x8 pitch trace showed the engine's queue is not empty between jobs
        # (gather-to-gather gap 0 in the median) and that the loss is in the streaming of two small split descriptors per batch
        # (K pass 36 GB/s, V pass 50) against the ceiling test's one 48 KB descriptor (83 %). The unsplit descriptor is not
        # possible with the scoreboard kernel; what the kernel has: the pair gather (one descriptor per batch, K and V of each
        # token together) and more ring slots (whether queued transfers overlap at all). Three points, same build as the pitch.
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        B = dict(dataflow='B', control_core=1, kv_split=1, scoreboard=1)
        for tag, extra in (('pair-gather_ndesc3', dict(pair_gather=1, ndesc=3)), ('ndesc5', dict(ndesc=5)), ('pair-gather_ndesc5', dict(pair_gather=1, ndesc=5))):
            pts.append((v, point(f'step10/8x8_B_lsa-iid_seed1_r64_job-fifo-command-template_{tag}_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B, **extra)))
    elif stage == 'step10_shape2_8x8':
        # 2026-12-11: ring depth 5 does not fit the 512 KB TCDM (the L1 image 556 KB: a slot is a 48 KB batch buffer); depth 4 does.
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        B = dict(dataflow='B', control_core=1, kv_split=1, scoreboard=1)
        for tag, extra in (('ndesc3', dict(ndesc=3)), ('ndesc4', dict(ndesc=4)), ('pair-gather_ndesc4', dict(pair_gather=1, ndesc=4))):   # ndesc3 = the pitch point without markers, for the DRAM recorder
            pts.append((v, point(f'step10/8x8_B_lsa-iid_seed1_r64_job-fifo-command-template_{tag}_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B, **extra)))
    elif stage in ('step10_feed_4x4', 'step10_feed_8x8'):
        # 2026-12-11 21:00 (the user: go ahead with the fix): feed the engine across the job boundary. The kernel's open no longer
        # waits for the list and Q to land nor for the previous return; the gathers and the front GEMM carry those as conditions
        # (ssw_dataflow_b_sb.h, step 10). Two points per mesh: four contexts (today's) and six, to separate the conditions from
        # the depth. Uniform list, 4-token blocks, job FIFO + templates, no markers (the markers cost 2.5 %).
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_feed_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1', 16, '4x4'
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            trace, n, tag = 'T1024k_rl64_qrl1_s1_q64', 64, '8x8'
        for ra in (4, 6):
            pts.append((v, point(f'step10/{tag}_B_lsa-iid_seed1_r{n}_feed_job-fifo-command-template_ra{ra}_stripe4/t0', 'mem3d', trace, rows='kv',
                                 compute='full', steps=n, requesters=n, attn='v3', ctx_mult=n, stripe_block=4, run_ahead=ra, **kept, **B)))
        if stage == 'step10_feed_8x8':
            # the traced point for the anatomy (fine markers, as the pitch point): six contexts
            pts.append((v, point(f'step10/{tag}_B_lsa-iid_seed1_r{n}_feed_markers-fine_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', trace, rows='kv',
                                 compute='full', steps=n, requesters=n, attn='v3', ctx_mult=n, stripe_block=4, run_ahead=6, trace_stages=2, **kept, **B)))
    elif stage == 'step10_loop_8x8':
        # 2026-12-11: the control core's loop budget. The boundary anatomy of the pitch trace showed core 0 opening job j+1 after the
        # engine ran dry although the context, the take and the list were all early; its exclusive time per job sums to the pitch,
        # and 0.6 us of it is unmarked loop code (the converter's 'bookkeeping'). Six markers on that code (header read and
        # pop, the loop's checks, both lock acquisitions, the wait for the fetch unit, the requester poll); one traced point.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
        pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_feed_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                             compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, run_ahead=6, trace_stages=2, **kept, **B)))
    elif stage in ('step10_mirror_4x4', 'step10_mirror_8x8'):
        # 2026-12-11 night, round two of the goal (80 % while active on the 8x8): the memory-backed job FIFO (the model mirrors every
        # pushed header into a ring in local memory and the fetch unit its completed-block count; kernel jf_mirror=1 reads them
        # there instead of the register port, ~130 cycles a read). Six contexts, the conditions of round one. The hardware is
        # rebuilt by this stage (no --skip-hw). The 8x8 adds the traced point with the loop markers.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_mirror_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_memory-fifo_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_memory-fifo_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_memory-fifo_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_lean_4x4', 'step10_lean_8x8'):
        # 2026-12-11 night, round three of the goal: the instrumented loop showed the register port cheap (header 0.034 us) and the
        # unmarked 0.4 us per job to be core 0's own scalar code (two divisions by the context count, the requester poll's call,
        # the open's prelude and tail); the six-context trace showed the second DMA engine serialising five small transfers per
        # job at ~0.17 us each. Options: arrival_queue=0 (no ticket, no ring write), one_return=1 (the partial as one transfer,
        # flag last), lean_loop=1 (running indices, the poll behind a guard); jf_mirror=1 as in round two (same hardware).
        kept = dict(merge_incremental=1, arrival_queue=0, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_lean_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_one-return-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_one-return-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_one-return-lean-loop_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_lean2_4x4', 'step10_lean2_8x8'):
        # 2026-12-11 night, round four: round three's 8x8 fell to 1575 GB/s with the arrival scan in place of the ticket ring (the
        # merge core polls 64 landing flags per visit and also issues the returns). The ring is kept (arrival_queue=1): the return
        # is the one data transfer (head + O^T) and the ring word, four transfers per job; the lean loop stays.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_lean2_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_one-return-ring-lean-loop_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_ni_4x4', 'step10_ni_8x8'):
        # 2026-12-11 night, round five: four rounds on core 0 and the second engine's transfer count moved nothing; the second engine
        # moves the same 4.6 KB per job in every round and its pull latency scales with the pulls in flight (0.57 us at four
        # contexts, 2.1 at six), so it is byte-bound on the shared network interface (64 outstanding requests per tile, which the
        # streaming gather fills). The round-four kernel on a variant with 256 outstanding requests per interface.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_ni_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_ni256_one-return-ring-lean-loop_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage == 'step10_ceiling64_8x8':
        # 2026-12-11 night, round five's question: the 8x8 at 64-row jobs stays at 63.5 % while active with the interface at 256
        # outstanding (the 4x4 went to 96 %), so the ceiling for 16-KB descriptors (64 rows) is measured as the ceiling stage did
        # for 48-KB ones: local only, no compute, four ring slots, 4-token blocks, on the 256-outstanding variant.
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256}
        pts.append((v, point('step10/8x8_A_lsa-iid_seed1_r64_local-only-ni256-64-row-descriptors_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv', compute='none',
                             steps=64, requesters=64, ctx_mult=64, stripe_block=4, local_only=1, ndesc=4, batch=64)))
    elif stage in ('step10_ra_4x4', 'step10_ra_8x8'):
        # 2026-12-11 night, round six: the second engine's latency is structural (its inbound data queues behind the local DRAM
        # stream on the tile's 64 B/cycle port: 2.6 us at any outstanding count), so the lead time must cover it: with six
        # contexts the take runs a median 2.6 us ahead, late half the time. Eight and ten contexts on round five's variant and kernel.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, one_return=1, lean_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_ra_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_ni256_one-return-ring-lean-loop_job-fifo-command-template_ra10_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, run_ahead=10, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256}
            for ra in (8, 10):
                pts.append((v, point(f'step10/8x8_B_lsa-iid_seed1_r64_ni256_one-return-ring-lean-loop_job-fifo-command-template_ra{ra}_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                     compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, run_ahead=ra, **kept, **B)))
    elif stage in ('step10_voq_4x4', 'step10_voq_8x8'):
        # 2026-12-11 night, round seven: the pulls' latency grows with the number in flight at any lead time (round six: eight
        # contexts, no gain); the 2026-11-03 gather study measured the mechanism: under an all-to-all pattern the mesh's
        # input-queued routers block head of line (real in RTL), and the router mode with large virtual output queues recovers
        # remote pairs to 98 % of their bound. The pulls and returns are all-to-all. Round four's kernel on that router mode.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_voq_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_voq-ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_voq-ni256_one-return-ring-lean-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_voq-ni256_one-return-ring-lean-loop_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_ret1_4x4', 'step10_ret1_8x8'):
        # 2026-12-11 night, round eight: the pull latency did not move under the VOQ router mode (2.9 us), so the queueing is not in
        # the mesh; the kernel's condition waits for the pull's retirement on engine 2's single in-order queue, behind every earlier
        # return and pull (twelve in flight). The protocol's rule (counters per kind need an in-order queue per kind): the partial
        # returns on the gather engine, engine 2 keeps the pulls. Round seven's variant and kernel plus ret_engine1.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine1=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_ret1_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_voq-ni256_returns-on-gather-engine_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_voq-ni256_returns-on-gather-engine_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_voq-ni256_returns-on-gather-engine_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_ret3_4x4', 'step10_ret3_8x8'):
        # 2026-12-11 night, round nine: with the pulls alone on engine 2 they land in 0.12 us (round eight); the returns are the slow
        # transfer and poison any in-order queue they share (on the gather engine: 56 %). A queue per kind: the third DMA engine
        # (variant d3) carries the partial returns, engine 2 the pulls, the gather engine the gathers. Round seven's variant plus d3.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_ret3_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_third-engine-returns_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_third-engine-returns_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_third-engine-returns_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_defer_4x4', 'step10_defer_8x8'):
        # 2026-12-11 night, round ten: round nine's trace (74.9 %): the list lands 1 us early, the returns are off the shared queues,
        # and the tensor unit's single in-order queue is the pacer (the score GEMM of job j+1 behind the back GEMM of job j: the unit
        # idles through the 0.35 us softmax latency every job; the score GEMM starts 1.05 us after its K landed). A7/A8 in software:
        # a batch's back GEMM is enqueued in the next batch's block, after that batch's score GEMM (defer_back). Round nine's variant.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_defer_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_deferred-back-gemm_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_deferred-back-gemm_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_deferred-back-gemm_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_lean_open_4x4', 'step10_lean_open_8x8'):
        # 2026-12-11 night, round eleven: round ten's trace: the deferral freed the tensor unit (the score GEMM starts when K lands) but
        # the command block fill grew from 0.088 to 0.197 us per job (the pending record's loads and stores, three cycles each under
        # the gather's TCDM traffic) and core 0's loop (0.84 us) paces the 0.67 us gather again. The lean open: the pending record
        # as six precomputed words, the parity buffer words in the templates, the counter bases hoisted once per open. Same options.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_lean_open_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_lean-open_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_lean-open_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_lean-open_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_cb_loop_4x4', 'step10_cb_loop_8x8'):
        # 2026-12-11 night, round twelve: the lean open bought 0.03 us (block fill 0.166, pitch 0.82, 74.2 %); core 0's loop paces the
        # 0.70 us gather, its memory accesses at ~5 cycles each under the engines' TCDM traffic. The protocol's looped command block
        # (layer B): the fetch unit adds a per-word stride x the batch index to a 33-word template, core 0 writes five words per
        # batch (the query condition, the V^T's slot threshold, the pending back GEMM's buffer, the index, the pointer).
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, cb_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_cb_loop_4x4':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_looped-blocks_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_looped-blocks_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, trace_stages=2, **kept, **B)))   # 2026-12-12: the 4x4 with markers (the row-count diagnosis)
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_looped-blocks_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_looped-blocks_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_packed_4x4_ni64', 'step10_packed_8x8', 'step10_control_4x4_ni64', 'step10_egress_8x8'):
        # 2026-12-18, the packed gather request (the EIADES TX idea): eight rows of a descriptor in one read request, so an
        # interface entry carries 2 KiB; position order, 4-token blocks, round fifteen's kernel. The 4x4 at 64 outstanding
        # (83.2 % plain) first, then the 8x8 (77.1 %).
        # 2026-12-19: the first pk8 point ran with the engines at 1 (the cluster arch lacked the field) and the memory-side
        # bridge queue at 512: 812 GB/s against 694. So: a control of the plain model at the old queue (control), the packed
        # request proper, and on the 8x8 the queue alone (egress8) beside the packed request (whose queue follows the packing).
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, fold_core=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage == 'step10_packed_8x8':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1, 'pk': 8}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_packed8_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        elif stage == 'step10_egress_8x8':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1, 'eg': 8}
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_egress8_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        elif stage == 'step10_control_4x4_ni64':
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 64, 'router_mode': 2, 'd3': 1}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_fold-core_control_position-order_ni64_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
        else:
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 64, 'router_mode': 2, 'd3': 1, 'pk': 8}
            pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_fold-core_packed8_position-order_ni64_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
    elif stage in ('step10_bank_order_4x4_ni64', 'step10_bank_order_4x4', 'step10_bank_order_8x8', 'step10_bank_order_4x4_ni128', 'step10_position_order_4x4_ni128', 'step10_row_order_4x4_ni64', 'step10_row_order_4x4_ni128', 'step10_layout_skew_4x4_ni64', 'step10_pipe_order_4x4_ni64', 'step10_pipe_order_4x4_ni128', 'step10_layout_skew2_4x4_ni64', 'step10_block8_position_4x4_ni64', 'step10_block8_bank_order_4x4_ni64'):
        # 2026-12-18, the bank-aware list order (user's idea): each owner job's 4-token blocks dealt round-robin over the eight
        # bank sets of the channel's address map; the test is the 4x4 at 64 outstanding (83 % with position order), the controls
        # the 4x4 at 256 (99 %) and the 8x8 at 256 (77 %, its loss being the job boundaries). Round fifteen's kernel.
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, fold_core=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        ni = 64 if stage.endswith('_ni64') else (128 if stage.endswith('_ni128') else 256)
        bo = 0 if stage.startswith('step10_position_order') else (2 if stage.startswith('step10_row_order') else (3 if stage.startswith('step10_pipe_order') else 1))
        sb = 8 if stage.startswith('step10_block8') else 4
        if stage.startswith('step10_block8_position'): bo = 0
        skew = 2 if stage.startswith('step10_layout_skew2') else (1 if stage.startswith('step10_layout_skew') else 0)
        if skew: bo = 0
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': ni, 'router_mode': 2, 'd3': 1}
        if stage.endswith('_8x8'):
            v['mesh'] = 8
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_bank-order_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, bank_order=1, **kept, **B)))
        else:
            tag = ('block8_' if sb == 8 else '') + ({0: '', 1: 'layout-skew_', 2: 'layout-skew2_'}[skew]) + {0: 'position-order', 1: 'bank-order', 2: 'row-order', 3: 'pipe-order'}[bo] + ('' if ni == 256 else f'_ni{ni}')
            pts.append((v, point(f'step10/4x4_B_lsa-iid_seed1_r16_fold-core_{tag}_job-fifo-command-template_ra6_stripe{sb}/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=sb, bank_order=bo, layout_skew=skew, **kept, **B)))
    elif stage == 'step10_fold_core_4x4_ni64':
        # 2026-12-14, for the DRAM latency note: round fifteen's 4x4 with the old interface depth (64 outstanding), recorded
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, fold_core=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 64, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_fold-core_ni64_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
    elif stage == 'step10_fold_core_4x4':
        # 2026-12-12 round fifteen's 4x4 check (the memory rule: the 4x4 after the 8x8 series of a kernel change)
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, fold_core=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/4x4_B_lsa-iid_seed1_r16_fold-core_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=16, stripe_block=4, **kept, **B)))
    elif stage in ('step10_fold_core_8x8_short', 'step10_fold_core_8x8', 'step10_fold_core_8x8_traced'):
        # 2026-12-12 round fifteen: the requester's folds (64 x 0.28 us per window on the merge core) held the owner's returns and
        # the contexts behind them (a 7-us owner stall on a requester cluster of the short point); the folds on a core of their own
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, fold_core=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        if stage.endswith('_short'):
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        else:
            if not stage.endswith('_traced'):
                pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                     compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_fold-core_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage == 'step10_ra8_8x8_short':
        # 2026-12-12: the owners sleep for a free context (6 us of 58 per window); eight contexts on round eleven's kernel, short 8x8
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=8, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_lean-open_short16_job-fifo-command-template_ra8_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
    elif stage == 'step10_pair_8x8_short':
        # 2026-12-12 round fifteen: the gather engine keeps about one transfer's rows outstanding (~68 of 256 B) against 0.43 us
        # latency, 38 GB/s; the pair gather (one 512 B request per token for K and V) doubles the bytes per outstanding request
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, pair_gather=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_pair-gather_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
    elif stage in ('step10_gather_ahead_c_8x8_short', 'step10_gather_ahead_c_8x8'):
        # 2026-12-12 round fourteen, third form: two ahead with three slots, the slot free after the score GEMM and the V^T of its
        # previous batch (they read it), not its back GEMM
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, gather_ahead=2, slot_free_early=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        if stage.endswith('_short'):
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_early-slot_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        else:
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_early-slot_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_early-slot_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage == 'step10_gather_ahead_b_8x8_short':
        # 2026-12-12 round fourteen, second form: two ahead with three slots idled the engine (the held gather of g+2 at the head waits
        # for back(g-1)); here one ahead with three slots, and two ahead with four slots (48 KB more local memory)
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        for a, nd in ((1, 3), (2, 4)):
            B = dict(dataflow='B', control_core=1, ndesc=nd, kv_split=1, scoreboard=1)
            pts.append((v, point(f'step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-{a}_ndesc{nd}_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, gather_ahead=a, **kept, **B)))
    elif stage in ('step10_gather_ahead_8x8_short', 'step10_gather_ahead_8x8'):
        # 2026-12-12 round fourteen: the gathers of a job issued two jobs ahead (at the open of job j-2), so that the gather engine
        # holds two transfers instead of one (it was latency-bound at ~40 GB/s with a mean occupancy of one 64-row transfer, busy 96 %)
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, gather_ahead=2)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        if stage.endswith('_short'):
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        else:
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_gather-ahead-2_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage in ('step10_send_mc_8x8_short', 'step10_send_mc_8x8'):
        # 2026-12-12 round thirteen: the requester's send (query transpose, merge state, 64 header pushes, 3.5 us on core 0 at the
        # window start, the owner's first job at 4.25 us) moves to the merge core, idle until 5 us, in a rotated owner order
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, send_on_mc=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        if stage.endswith('_short'):
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_send-on-merge-core_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
        else:
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_send-on-merge-core_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
            pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_send-on-merge-core_markers-loop_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=4, trace_stages=2, **kept, **B)))
    elif stage == 'step10_rob_8x8_short':
        # 2026-12-12: the gather engine paces (busy 0.96, the control core's pitch 0.66 us under the 0.70 us gather); a deeper reorder
        # buffer on the short 8x8 with round eleven's kernel (rh 128 -> 256)
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 256, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_lean-open_short16_rob256_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
    elif stage == 'step10_prio_8x8_short':
        # 2026-12-12: the upper-bound experiment on the control core's memory accesses — the cores' accesses skip the banks' busy
        # time (core_prio=1) — on the short 8x8 with round eleven's kernel, against the same point without the flag
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        for cp in (0, 1):
            v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1, 'cp': cp}
            pts.append((v, point(f'step10/8x8_B_lsa-iid_seed1_r64_lean-open_short16{"_core-priority" if cp else ""}_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                                 compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
    elif stage == 'step10_cb_loop_8x8_short':
        # 2026-12-12: the fast path of the looped block runs only on one-batch jobs of the first job's row count, which the 4x4's
        # three-batch jobs never are; this point exercises it on the 8x8 mesh with 16 requesters (16 jobs per owner, a quarter of
        # the window, about 15 minutes) as the quick test before the hour-long full point
        kept = dict(merge_incremental=1, arrival_queue=1, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1,
                    cheap_take=1, batch=192, merge_core=1, mc_sleep=1, job_fifo=1, cmd_block=1, jf_mirror=1, run_ahead=6, one_return=1, lean_loop=1, ret_engine3=1, defer_back=1, cb_loop=1)
        B = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        v = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512, 'jf': 1, 'cb': 1, 'ni': 256, 'router_mode': 2, 'd3': 1}
        pts.append((v, point('step10/8x8_B_lsa-iid_seed1_r64_looped-blocks_short16_job-fifo-command-template_ra6_stripe4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1_q64', rows='kv',
                             compute='full', steps=16, requesters=16, attn='v3', ctx_mult=64, stripe_block=4, **kept, **B)))
    elif stage == 'step9_stripe_pair_8x8':
        # 2026-12-03: the striping sweep of step9_stripe_baseline_8x8 (16, 8, 4, 2, 1 tokens; uniform and convoy; 64 requesters;
        # kept kernel) with the pair gather, the only change against the baseline points: skew, aggregate DRAM throughput and
        # access locality side by side.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for sb in (16, 8, 4, 2, 1):
            for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
                pts.append((m8wb, point(f'step9/8x8_B_{tag}_seed1_r64_pair-gather_stripe{sb}/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, stripe_block=sb, pair_gather=1, **kept, **B8)))
    elif stage == 'step8_group_4x4_order':
        # 2026-11-27 12:15 (user's idea): with pairs, cluster 0 reads channel 0 then channel 1, cluster 1 reads 1 then 0 (the job's
        # rows channel by channel, opposite directions in the two members), against the position order (606.9 GB/s) on the 4x4.
        s9wb5 = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        kept = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=0, back_from_zero=1, qt_from_requester=1, cheap_take=1, batch=192, merge_core=1, mc_sleep=1)
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1'), ('lsa-convoy', 'T1024k_rl64_s1')):
            pts.append((s9wb5, point(f'step8/4x4_B_{tag}_seed1_r16_owner-pairs-channel-order_stripe16-tcdm512/t0', 'mem3d', trace, rows='kv', compute='full', steps=16, requesters=16, attn='v3', stripe_block=16, owner_group=2, group_order=1, **kept, **B4)))
    elif stage in ('step8_8x8_r32', 'step8_8x8_r64'):
        # Step 8 on the 8x8 at 32 and 64 requesters (user, 2026-11-25): iid and convoy, 512 / 64 / 16-token striping, dataflow B
        # with the five step-7 changes, 512 KiB local memory; the loaded chip, where the channels should be the wall.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1, 'tcdm': 512}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        five = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, early_take=1, fold_budget=1)
        nreq = 32 if stage.endswith('r32') else 64
        for tag, trace in (('lsa-iid', 'T1024k_rl64_qrl1_s1_q64'), ('lsa-convoy', 'T1024k_rl64_s1_q64')):
            for sb in (512, 64, 16):
                pts.append((m8wb, point(f'step8/8x8_B_{tag}_seed1_r{nreq}_stripe{sb}/t0', 'mem3d', trace, rows='kv', compute='full', steps=nreq, requesters=nreq, attn='v3', ctx_mult=64, stripe_block=sb, **five, **B8)))
    elif stage == 'step6_trace_4x4':
        # Marker run for the user's question of 2026-11-23 (why dataflow B's channels are idle for part of the window on the
        # uniform trace): B on the 4x4 real iid trace at 16 requesters, coarse markers, same settings as the headline point.
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        pts.append((s9wb, point('step6/4x4_B_lsa-iid_seed1_r16_markers_whole-burst/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, **B4)))
    elif stage in ('step6_whole_burst_4x4', 'step6_whole_burst_8x8_64req', 'step6_whole_burst_8x8_32req', 'step6_whole_burst_8x8_16req'):
        # Step-6 B points re-measured with the corrected write path (2026-11-19, KB DISCUSSION_2026-11-19_remote-write-serialisation.md
        # §5 item 4): the same traces and settings as step6_4x4 / step6_8x8_*req, variant _wb, point names with _whole-burst; the
        # A points stay (reads are untouched: the 44 owners' jobs of the single-requester trace were identical before and after).
        # 8x8 at 64 requesters also re-measures B on the real traces (iid, convoy) for the charts' reference points.
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        if stage.endswith('4x4'):
            s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
            for tag in ('share0.25_owners16_peak2.4', 'share0.7_owners16_peak2.4', 'share0.25_owners16_peak6'):
                pts.append((s9wb, point(f'step6/4x4_B_{tag}_seed1_r16_whole-burst/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **B4)))
            pts.append((s9wb, point('step6/4x4_B_lsa-iid_seed1_r16_whole-burst/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **B4)))
        else:
            n = int(stage.split('_')[4][:-3])
            m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1}
            for tag in ('share0.25_owners46_peak4.1', 'share0.55_owners46_peak4.1', 'share0.85_owners46_peak4.1',
                        'share0.25_owners16_peak4.1', 'share0.25_owners64_peak4.1', 'share0.25_owners46_peak1', 'share0.25_owners46_peak16'):
                pts.append((m8wb, point(f'step6/8x8_B_{tag}_seed1_r{n}_whole-burst/t0', 'mem3d', f'synthetic_1M_8x8_{tag}_seed1_q64', rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64, **B8)))
            if n == 64:
                for word, trace in (('iid', 'T1024k_rl64_qrl1_s1_q64'), ('convoy', 'T1024k_rl64_s1_q64')):
                    pts.append((m8wb, point(f'step6/8x8_B_lsa-{word}_seed1_r64_whole-burst/t0', 'mem3d', trace, rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, **B8)))
    elif stage == 'step7_4x4':
        # Step 7 I1 (2026-11-20, KB DISCUSSION_2026-11-19_step7-plan-owner-pipeline §8): the incremental merge (kernel cfg
        # merge_incremental=1) tried on the 4x4 first (user's rule: no crash, no hang, numbers), on the corrected write path
        # (variant _wb): B base, B query-peak 6, B real iid at 16 requesters (their befores are the step6 _whole-burst points),
        # and the single requester with markers, with its before on the old merge in the same stage.
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_merge-incremental/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', merge_incremental=1, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_merge-incremental/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', merge_incremental=1, **B4)))
        for word, inc in (('whole-burst', 0), ('merge-incremental', 1)):
            pts.append((s9wb, point(f'step7/4x4_B_single_markers_{word}/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, merge_incremental=inc, **B4)))
        # I8 (2026-11-20): the arrival ring (kernel cfg arrival_queue=1, with the incremental merge) on the same four points
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_arrival-queue/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', merge_incremental=1, arrival_queue=1, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_arrival-queue/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', merge_incremental=1, arrival_queue=1, **B4)))
        pts.append((s9wb, point('step7/4x4_B_single_markers_arrival-queue/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, merge_incremental=1, arrival_queue=1, **B4)))
        # I3 (2026-11-20): heaviest job first (kernel cfg heavy_first=1), on top of I1 + I8
        I3 = dict(merge_incremental=1, arrival_queue=1, heavy_first=1)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_heavy-first/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I3, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_heavy-first/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I3, **B4)))
        pts.append((s9wb, point('step7/4x4_B_single_markers_heavy-first/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **I3, **B4)))
        # I2 (2026-11-20): run-ahead depth 4 (kernel cfg run_ahead=4, fixed by the user's decision, no sweep), on top of I1 + I8 + I3
        I2 = dict(merge_incremental=1, arrival_queue=1, heavy_first=1, run_ahead=4)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_run-ahead-4/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_run-ahead-4/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2, **B4)))
        pts.append((s9wb, point('step7/4x4_B_single_markers_run-ahead-4/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **I2, **B4)))
        # I2 without I3 (2026-11-20): heavy-first cost 1-2 % at 16 requesters (owners serve the big jobs first and the small pieces of
        # other queries wait behind them), so the run-ahead depth is also measured with the plain send order
        I2n = dict(merge_incremental=1, arrival_queue=1, run_ahead=4)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_run-ahead-4-no-heavy-first/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2n, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_run-ahead-4-no-heavy-first/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2n, **B4)))
        # I2b (2026-11-24, user: a waiting header and a free context mean the pulls go out now): early take on the kept stack
        I2e = dict(I2n, early_take=1)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_early-take/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2e, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_early-take/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2e, **B4)))
        pts.append((s9wb, point('step7/4x4_B_single_markers_early-take/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **I2e, **B4)))
        # I2c (2026-11-24, user: the owner role has priority over the requester role's folds): one fold per poll visit, on I2e
        I2f = dict(I2e, fold_budget=1)
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step7/4x4_B_{tag}_seed1_r16_take-first/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2f, **B4)))
        pts.append((s9wb, point('step7/4x4_B_lsa-iid_seed1_r16_take-first/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I2f, **B4)))
        pts.append((s9wb, point('step7/4x4_B_single_markers_take-first/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **I2f, **B4)))
        # I7 (2026-11-20): partials announced by a header and pulled by the receiver (partial_pull=1), then the row-wise reducers
        # (reduce_tree=1); on the kept stack I1 + I8 + I2 (heavy-first off)
        s9wb5 = dict(s9wb, tcdm=512)                                   # 512 KiB local memory (user: feasible with a justification): four contexts, the landing ring, per-key merge state
        for word, extra in (('partial-pull', dict(partial_pull=1)), ('reduce-tree', dict(partial_pull=1, reduce_tree=1))):
            I7 = dict(merge_incremental=1, arrival_queue=1, run_ahead=4, **extra)
            for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
                pts.append((s9wb5, point(f'step7/4x4_B_{tag}_seed1_r16_{word}/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I7, **B4)))
            pts.append((s9wb5, point(f'step7/4x4_B_lsa-iid_seed1_r16_{word}/t0', 'mem3d', 'T1024k_rl64_qrl1_s1', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **I7, **B4)))
            pts.append((s9wb5, point(f'step7/4x4_B_single_markers_{word}/t0', 'mem3d', 'T1024k_rl64_s1', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, **I7, **B4)))
    elif stage == 'step7_8x8':
        # Step 7 I1 on the 8x8 (E1 of the plan): the single requester with markers and the five B points at 64 requesters that
        # span the space (base, 64 and 16 owners per query, hot-owner share 0.85, query peak 16), incremental merge, corrected
        # write path; their befores are the step6 _whole-burst points and the step6 single marker point.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        pts.append((m8wb, point('step7/8x8_B_single_markers_merge-incremental/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64, merge_incremental=1, **B8)))
        for tag in ('share0.25_owners46_peak4.1', 'share0.25_owners64_peak4.1', 'share0.25_owners16_peak4.1', 'share0.85_owners46_peak4.1', 'share0.25_owners46_peak16'):
            pts.append((m8wb, point(f'step7/8x8_B_{tag}_seed1_r64_merge-incremental/t0', 'mem3d', f'synthetic_1M_8x8_{tag}_seed1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, merge_incremental=1, **B8)))
    elif stage == 'step6_stall_trace':
        # Diagnosis of the apparent hangs of 2026-11-20 (KB DISCUSSION_2026-11-19_remote-write-serialisation.md §6): the four
        # re-measured B points that stopped making progress, rerun with the coarse markers. Outcome: not a kernel hang; every
        # cluster had finished its window, and the post-window report phase (64 global barriers, one cluster at a time printing
        # ~1300 characters through the remote console register at ~100 ns each = 138 us per cluster, 8.8 ms of idle simulated
        # time with the memory recorder sampling all along) crawled for hours. Fixed by the annotation report channel
        # (SSW_REPORT_ANNOT, workload.py report_annot, default on): the result lines travel as packed `annot` events. Kept for
        # the record; the baseline points themselves are completed by the step6_whole_burst_8x8_{16,32}req stages.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        for tag, n in (('share0.25_owners64_peak4.1', 16), ('share0.25_owners46_peak1', 16), ('share0.25_owners46_peak16', 16), ('share0.25_owners46_peak16', 32)):
            pts.append((m8wb, point(f'step6/8x8_B_{tag}_seed1_r{n}_markers_whole-burst/t0', 'mem3d', f'synthetic_1M_8x8_{tag}_seed1_q64', rows='kv', compute='full', steps=n, requesters=n, attn='v3', ctx_mult=64, trace_stages=1, **B8)))
    elif stage == 'step6_write_burst_check':
        # Validation of the NoC write-path fix (2026-11-19, KB DISCUSSION_2026-11-19_remote-write-serialisation.md §0): variant
        # _wb = a plain write is one burst with one address flit (before: per-beat bursts, two wide flits per 64 B). Points that
        # repeat filed runs for a before/after: the 8x8 single-requester B (filed m8bd_pf_s9_b_single 192.2 GB/s, 10.9 us), the
        # two 16-requester marker runs, the 8x8 base B at 64 requesters (1304.6), and the 4x4 quick pair + A base.
        m8wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'mesh': 8, 'sb': 1, 'wb': 1}
        s9wb = {'rh': 128, 'rw': 8, 'rp': 0, 'spatz': 9, 'plain': 0, 'dma2': 1, 'sb': 1, 'wb': 1}
        B8 = dict(dataflow='B', control_core=1, ndesc=3, kv_split=1, scoreboard=1)
        B4 = dict(dataflow='B', control_core=1, ndesc=4, kv_split=1, scoreboard=1)
        pts.append((m8wb, point('step6/8x8_B_single_markers_whole-burst/t0', 'mem3d', 'T1024k_rl64_s1_q64', rows='kv', compute='full', requesters=1, steps=1, attn='v3', trace_stages=1, ctx_mult=64, **B8)))
        for tag in ('share0.25_owners46_peak4.1', 'share0.25_owners46_peak16'):
            pts.append((m8wb, point(f'step6/8x8_B_{tag}_seed1_r16_markers_whole-burst/t0', 'mem3d', f'synthetic_1M_8x8_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', trace_stages=1, ctx_mult=64, **B8)))
        pts.append((m8wb, point('step6/8x8_B_share0.25_owners46_peak4.1_seed1_r64_whole-burst/t0', 'mem3d', 'synthetic_1M_8x8_share0.25_owners46_peak4.1_seed1_q64', rows='kv', compute='full', steps=64, requesters=64, attn='v3', ctx_mult=64, **B8)))
        for tag in ('share0.25_owners16_peak2.4', 'share0.25_owners16_peak6'):
            pts.append((s9wb, point(f'step6/4x4_B_{tag}_seed1_r16_whole-burst/t0', 'mem3d', f'synthetic_1M_4x4_{tag}_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3', **B4)))
        pts.append((s9wb, point('step6/4x4_A_share0.25_owners16_peak2.4_seed1_r16_whole-burst/t0', 'mem3d', 'synthetic_1M_4x4_share0.25_owners16_peak2.4_seed1_q64', rows='kv', compute='full', steps=16, requesters=16, attn='v3')))
    else:
        raise ValueError(stage)
    return pts


def run_stage(stage, args):
    env = dict(os.environ, SOFTHIER_DATA_NOC='floonoc_v2')
    pts = stage_points(stage)
    if args.only:
        pts = [(v, p) for v, p in pts if any(s == p['name'].split('/')[1] or s == p['name'] for s in args.only)]   # exact point names (a substring match once launched the 8x8 points with the 4x4 set, 2026-11-13)
    groups = {}
    for v, p in pts:
        name, path = X8.variant_arch(**v)
        groups.setdefault(name, (path, []))[1].append(p)
    for vname, (arch, plist) in groups.items():
        X.ARCH, X.RAW = arch, RAWS / vname
        todo = [p for p in plist if not (X.RAW / 'lsa' / p['name'] / 'saf.json').exists()]
        if not todo:
            continue
        marker = RAWS / '_installed.txt'
        installed = marker.read_text().strip() if marker.exists() else None
        if not args.report_only and not (args.skip_hw and installed == vname):   # a report-only pass never touches the installed hardware model
            hw = X.RAW / '_hw'; hw.mkdir(parents=True, exist_ok=True)
            marker.write_text('building\n')
            with (hw / 'hw.log').open('w') as log:
                subprocess.run(['bash', str(X.STEP), 'hw'], env=dict(env, SSW_OUTPUT=str(hw), SSW_ARCH=str(arch), SSW_KERNEL='x'),
                               check=True, stdout=log, stderr=subprocess.STDOUT)
            marker.write_text(vname + '\n')
            print(f'HW_BUILT {vname}', flush=True)
        built = []
        for i, p in enumerate(todo):
            o = X.RAW / 'lsa' / p['name']
            for stale in ('exp2.json', 'exp3.json', 'exp8.json'):
                if (o / stale).exists():
                    (o / stale).unlink()
            if args.report_only:                                    # the simulation ran: redo the report and the record only
                built.append((p, o)); print(f'REPORT_ONLY {vname} {p["name"]}', flush=True); continue
            try:
                out = X.build(p, env, p['ctx'])
            except subprocess.CalledProcessError as e:
                print(f'FAILED build {vname} {p["name"]}: {e} (see build.log)', flush=True)
                continue
            built.append((p, out))
            print(f'BUILT {vname} {p["name"]} ({i + 1}/{len(todo)})', flush=True)

        def work(item):
            p, out = item
            if args.report_only:
                with (out / 'report.log').open('w') as log:
                    X.sh(env, out, 'report', log=log)
            else:
                X.run_and_report(out, env)
            if 'trace_stages' in p.get('extra', ''):
                with (out / 'perfetto.log').open('w') as log:
                    X.sh(env, out, 'perfetto', log=log)
            rec = X8.metrics(p, out)
            rec.update({k: p[k] for k in ('trace', 'placement', 'rows', 'order', 'steps')})
            rec['window'] = p.get('window', 'owner')
            rec['requester_clusters'] = p['requesters']
            rec.update({k: p.get(k) for k in ('compute', 'heads', 'ndesc')})
            rec['attn'] = p.get('attn', 'v1'); rec['dataflow'] = p.get('dataflow', 'A'); rec['qif'] = p.get('qif', 1)
            res = json.loads((out / 'results.json').read_text())['results'][0]
            att = res.get('attention')
            rec['attention'] = {k: att[k] for k in ('pass', 'queries', 'max_dev', 'cycles', 'compute_share_of_window',
                                                      'cycles_per_batch')} if att else None
            rec['variant_arch'] = vname
            (out / 'saf.json').write_text(json.dumps(rec) + '\n')
            print(f"DONE {vname} {p['name']} agg={rec['agg_gbps']:.1f}GB/s bound={rec['static_bound_gbps']:.0f} "
                  f"mesh/useful={rec['mesh_bytes_per_useful_byte']:.2f} lat={rec['lat_mean']:.0f}ns q={rec['queue_depth_mean']:.1f}", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            for f in [pool.submit(work, it) for it in built]:
                f.result()
    print(f'STAGE_DONE {stage}', flush=True)


def collect():
    recs = []
    for f in sorted(RAWS.glob('*/lsa/*/*/*/saf.json')):
        r = json.loads(f.read_text())
        wl = json.loads((f.parent / 'results.json').read_text())['workload']['exp2']   # what the run really used
        r['window'], r['order'] = wl.get('window', 'owner'), wl.get('order', r['order'])
        recs.append(r)
    if not recs:
        print('nothing to collect'); return
    rows = []
    for r in recs:
        rq, eps = r['requesters'], r['endpoints']
        b = r['static_bound_gbps']
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
            'point': r['point'], 'variant_arch': r['variant_arch'], 'memory': r['memory'], 'trace': r['trace'],
            'placement': r['placement'], 'rows': r['rows'], 'order': r['order'], 'window': r.get('window', 'owner'), 'steps': r['steps'],
            'compute': r.get('compute') or 'none', 'ndesc': r.get('ndesc') or (3 if (r.get('compute') or 'none') != 'none' else 2),
            'attn': r.get('attn') or 'v1', 'dataflow': r.get('dataflow') or 'A', 'qif': r.get('qif') or 1,
            'attn_pass': (r.get('attention') or {}).get('pass'),
            'compute_share': (r.get('attention') or {}).get('compute_share_of_window'),
            'cyc_per_batch_compute': ((r.get('attention') or {}).get('cycles_per_batch') or {}).get('cyc_compute'),
            'attn_max_do_rel': ((r.get('attention') or {}).get('max_dev') or {}).get('o_rel'),
            'requester_clusters': r['requester_clusters'], 'K_total': r['K_total'],
            'span_ns': r['span_ns'], 'agg_gbps': r['agg_gbps'], 'static_bound_gbps': b,
            'eta_vs_static_bound': r['agg_gbps'] / b if b != float('inf') else None,
            'per_endpoint_gbps_min': min(x['gbps'] for x in eps), 'per_endpoint_gbps_max': max(x['gbps'] for x in eps),
            'act_per_entry': r['act_per_entry'], 'queue_depth_mean': r['queue_depth_mean'],
            'lat_mean_ns': r['lat_mean'], 'lat_p95_ns_max': max(x['lat_p95'] for x in rq),
            'hot_return_link_gbps': r['hot_return_link_gbps'], 'mesh_bytes_per_useful_byte': r['mesh_bytes_per_useful_byte'],
            'requester_span_min_ns': min(x['dur_ns'] for x in rq), 'requester_span_max_ns': max(x['dur_ns'] for x in rq),
            'sim_wall_s': r['sim_wall_s']}.items()})
    out = DEST / 'results'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'COLLECTED {len(rows)} runs -> {out / "results.csv"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('step10_packed_4x4_ni64', 'step10_packed_8x8', 'step10_control_4x4_ni64', 'step10_egress_8x8', 'step10_block8_position_4x4_ni64', 'step10_block8_bank_order_4x4_ni64', 'step10_layout_skew2_4x4_ni64', 'step10_pipe_order_4x4_ni64', 'step10_pipe_order_4x4_ni128', 'step10_layout_skew_4x4_ni64', 'step10_row_order_4x4_ni64', 'step10_row_order_4x4_ni128', 'step10_bank_order_4x4_ni128', 'step10_position_order_4x4_ni128', 'step10_bank_order_4x4_ni64', 'step10_bank_order_4x4', 'step10_bank_order_8x8', 'step10_fold_core_4x4_ni64', 'step10_fold_core_4x4', 'step10_fold_core_8x8_short', 'step10_fold_core_8x8', 'step10_fold_core_8x8_traced', 'step10_ra8_8x8_short', 'step10_pair_8x8_short', 'step10_gather_ahead_c_8x8_short', 'step10_gather_ahead_c_8x8', 'step10_gather_ahead_b_8x8_short', 'step10_gather_ahead_8x8_short', 'step10_gather_ahead_8x8', 'step10_send_mc_8x8_short', 'step10_send_mc_8x8', 'step10_rob_8x8_short', 'step10_prio_8x8_short', 'step10_cb_loop_8x8_short', 'step2', 'step3', 'step4', 'step4b', 'step4c', 'step4d', 'step5', 'step5pq', 'step5b', 'step5pf', 'step5pre', 'step5cc', 'step5d2', 'step5m8', 'step5x8', 'step5ks', 'step5sb', 'step5m8sb', 'step5bd', 'step5m8bd', 'step6_4x4', 'step6_8x8_64req', 'step6_8x8_32req', 'step6_8x8_16req', 'step6_trace', 'step6_write_burst_check', 'step6_whole_burst_4x4', 'step6_whole_burst_8x8_64req', 'step6_whole_burst_8x8_32req', 'step6_whole_burst_8x8_16req', 'step7_4x4', 'step7_8x8', 'step6_stall_trace', 'step6_trace_4x4', 'step7_trace_4x4', 'step8_4x4', 'step8_rebench_4x4', 'step8_8x8', 'step8_8x8_r32', 'step8_8x8_r64', 'step8_trace_8x8', 'step8_trace_fine', 'step8_core0_4x4', 'step8_core0_4x4_batch', 'step8_core0_4x4_merge', 'step8_core0_8x8', 'step8_core0_8x8_diag', 'step8_core0_4x4_lock', 'step8_group_4x4', 'step8_group_8x8', 'step8_group_8x8_single', 'step8_group_8x8_ni128', 'step8_group_4x4_debug', 'step8_group_4x4_noc', 'step8_group_8x8_link1024', 'step8_group_4x4_order', 'step8_group_8x8_order', 'step8_group_4x4_fifo', 'step8_group_4x4_voq', 'step8_group_8x8_fifo', 'step9_precomp_4x4', 'step9_fifo_4x4', 'step9_fifo_8x8', 'step9_cblk_4x4', 'step9_cblk_8x8', 'step9_trace_convoy_8x8', 'step9_stripe_convoy_8x8', 'step9_slots_convoy_8x8', 'step9_stripe_uniform_8x8', 'step9_stripe_baseline_8x8', 'step9_pair_4x4', 'step9_stripe_pair_8x8', 'step9_debug_4x4_baseline', 'step9_stripe_pair_slots_8x8', 'step9_trace_pair_8x8', 'step10_ceiling_4x4', 'step10_ceiling_8x8', 'step10_pitch_4x4', 'step10_pitch_8x8', 'step10_shape_8x8', 'step10_shape2_8x8', 'step10_feed_4x4', 'step10_feed_8x8', 'step10_loop_8x8', 'step10_mirror_4x4', 'step10_mirror_8x8', 'step10_lean_4x4', 'step10_lean_8x8', 'step10_lean2_4x4', 'step10_lean2_8x8', 'step10_ni_4x4', 'step10_ni_8x8', 'step10_ceiling64_8x8', 'step10_ra_4x4', 'step10_ra_8x8', 'step10_voq_4x4', 'step10_voq_8x8', 'step10_ret1_4x4', 'step10_ret1_8x8', 'step10_ret3_4x4', 'step10_ret3_8x8', 'step10_defer_4x4', 'step10_defer_8x8', 'step10_lean_open_4x4', 'step10_lean_open_8x8', 'step10_cb_loop_4x4', 'step10_cb_loop_8x8', 'collect'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--skip-hw', action='store_true')
    ap.add_argument('--report-only', action='store_true', help='no build, no run: analyze an existing run again and write its record')
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    if a.stage != 'collect':
        run_stage(a.stage, a)
    collect()


if __name__ == '__main__':
    sys.exit(main())
