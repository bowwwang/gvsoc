#!/usr/bin/env python3
"""Offline estimate of the DRAM row activations per gathered row (step 9, 2026-12-04): replay every channel's request sequence
as the owner's engine issues it (jobs in the owner's order, batches of 96 tokens, the K pass then the V pass of a batch, or the
pair gather's one pass of K row then V row per token) through an open-page model of the channel's 64 banks under the stacked
channel's address mapping (32 B units over 2 pseudo-channels x 4 bank groups = 8 bank pairs, bank-group high bit 13, bank bits
16-17, row bits 14-15 and 18+). A 256 B row touches one bank of every pair; a touched bank whose open row differs costs one
activation. Three controller models: in order; first-ready (a full row hit among the next W requests is served first, W the
controller's queue); and the same with W = 48. Compared with the measured activations per row of the run's record.
Usage: estimate_saf_activations.py T0_DIR [T0_DIR ...] [--window 16] [--csv out.csv]"""
import argparse, json, sys
from collections import deque
from pathlib import Path

NODE_SPACE = 0xc0000000


def relayout(a, layout, b):
    """Channel address of a row under another layout than the interleaved one it was recorded with (same block and striping):
    interleaved k0 v0 k1 v1 ... per block; attached k0..k(b-1) v0..v(b-1) per block; detached8k: 32 tokens' K rows in one 8 KiB
    region, their V rows in the next (different bank-group half); detached64k: 64 KiB of K blocks, then 64 KiB of their V
    blocks (different banks)."""
    if layout == 'interleaved': return a
    blk = b * 512; j, off = divmod(a, blk); m, kv = divmod(off, 512); kv //= 256
    if layout == 'attached': return j * blk + kv * b * 256 + m * 256
    if layout == 'detached8k':
        per = max(1, 32 // b); S, q = divmod(j, per); return S * 16384 + kv * 8192 + q * b * 256 + m * 256
    if layout == 'detached64k':
        per = max(1, 256 // b); S, q = divmod(j, per); return S * 131072 + kv * 65536 + q * b * 256 + m * 256
    if layout == 'detachedfar':                  # all K blocks, then all V blocks 16 MiB further: the same banks, other rows
        return kv * (16 << 20) + j * b * 256 + m * 256
    raise ValueError(layout)


def channel_sequences(m, pair, layout='interleaved'):
    """{owner: [channel-local row addresses in issue order]}"""
    base = m['gather_base']; tb = m['token_bytes']; bk = m['batch_tokens'] // 2
    b = int((m.get('kernel') or {}).get('stripe_block', 16) or 16)
    seq = {}
    for u in m['users']:                                        # jobs in requester order (the arrival order, approximately)
        for segs in u.get('segments', []):
            for o, off, ntok in segs:
                idx = u['address_indices'][off:off + 2 * ntok]
                s = seq.setdefault(o, [])
                for b0 in range(0, ntok, bk):
                    nk = min(bk, ntok - b0); blk = idx[2 * b0:2 * b0 + 2 * nk]; K, V = blk[:nk], blk[nk:]
                    if pair:
                        for i in K:
                            a = (base + i * tb) % NODE_SPACE; s.append(relayout(a, layout, b)); s.append(relayout(a + tb, layout, b))
                    else:
                        for i in K: s.append(relayout((base + i * tb) % NODE_SPACE, layout, b))
                        for i in V: s.append(relayout((base + i * tb) % NODE_SPACE, layout, b))
    return seq


def sequences_by_placement(m, pair, layout, placement, seed=0):
    """{channel: [channel-local row addresses in issue order]} with the blocks placed by `placement`: 'striped' (block i on
    channel i mod 64, as recorded) or 'random' (channel from a random permutation of the block ids, as the harness's random
    mode; a block's slot in its channel is its rank among the channel's blocks). The jobs are rebuilt from each query's
    tokens: per (query, channel) the tokens in position order, batches of 96, the K pass then the V pass (or the pair's one
    pass). Also returns the rows per channel for the skew."""
    import numpy as np
    tb = m['token_bytes']; bk = m['batch_tokens'] // 2
    b = int((m.get('kernel') or {}).get('stripe_block', 16) or 16)
    nch = len(m['hbm_node_layout']); ctx = m['architecture'].get('context', None)
    # a recorded row index is a physical row of the striped placement: channel = address / node space, then the block's slot
    # in the channel, the token inside the block and the K/V half; the position follows from block id = slot * 64 + channel
    def position(idx):
        a = idx * tb; c = a // NODE_SPACE; local = a % NODE_SPACE; slot_, off = divmod(local, b * 512)
        return (slot_ * nch + c) * b + off // 512
    total = max(position(int(i)) for u in m['users'] for i in u['address_indices']) + 1
    n_blocks = -(-total // b)
    if placement == 'random':
        perm = np.random.default_rng(seed).permutation(n_blocks); chan = perm % nch
    elif placement == 'permuted-rounds':             # the user's scheme (2026-12-04): every round of 64 consecutive blocks is
        rng = np.random.default_rng(seed)              # dealt to the 64 channels in a fresh random order, one block per channel
        n_rounds = -(-n_blocks // nch)
        chan = np.concatenate([rng.permutation(nch) for _ in range(n_rounds)])[:n_blocks]
    elif placement.startswith('rotated'):            # skewed interleaving: round r is shifted by r * s channels (c = (i + s * (i // N)) mod N)
        s = int(placement[len('rotated'):] or 1); i = np.arange(n_blocks); chan = (i + s * (i // nch)) % nch
    elif placement == 'xor':                         # XOR-hashed interleaving: the round's bits folded into the channel index
        i = np.arange(n_blocks); r = i // nch; chan = (i % nch) ^ (r % nch) ^ ((r // nch) % nch)
    else:
        chan = np.arange(n_blocks) % nch
    order = np.argsort(chan, kind='stable'); slot = np.empty(n_blocks, dtype=np.int64)
    # rank within the channel: blocks sorted by channel keep their id order inside each channel
    counts = np.bincount(chan, minlength=nch); starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    slot[order] = np.arange(n_blocks) - np.repeat(starts, counts)
    seq = {c: [] for c in range(nch)}; rows = np.zeros(nch)
    for u in m['users']:
        toks = sorted({position(int(i)) for i in u['address_indices']})
        by_ch = {}
        for s in toks: by_ch.setdefault(int(chan[s // b]), []).append(s)
        for c, ts in by_ch.items():
            rows[c] += 2 * len(ts)
            for b0 in range(0, len(ts), bk):
                batch = ts[b0:b0 + bk]
                addr = [int(slot[s // b]) * b * 512 + (s % b) * 512 for s in batch]
                if pair:
                    for a in addr: seq[c].append(relayout(a, layout, b)); seq[c].append(relayout(a + tb, layout, b))
                else:
                    for a in addr: seq[c].append(relayout(a, layout, b))
                    for a in addr: seq[c].append(relayout(a + tb, layout, b))
    return seq, rows


HIT_KINDS = ('miss (page opened)', 'hit: the previous request, the next token of the same block',
             'hit: the previous request, another block of the same region', 'hit: opened earlier in the same pass',
             'hit: opened by the other pass of the batch', 'hit: opened by an earlier batch or job')


def hit_sources(m, pair, layout, placement, seed=0):
    """Share of the page accesses by what opened the page (one entry per bank a row touches): a miss, or a hit on a page
    opened by the previous request (the next token of the same block, i.e. consecutive positions, or another block of the
    same 8 KiB region), earlier in the same pass, by the other pass of the same batch, or by an earlier batch or job."""
    import numpy as np
    tb = m['token_bytes']; bk = m['batch_tokens'] // 2; b = int((m.get('kernel') or {}).get('stripe_block', 16) or 16); nch = len(m['hbm_node_layout'])
    def position(idx):
        a = idx * tb; c = a // NODE_SPACE; local = a % NODE_SPACE; slot_, off = divmod(local, b * 512)
        return (slot_ * nch + c) * b + off // 512
    total = max(position(int(i)) for u in m['users'] for i in u['address_indices']) + 1; n_blocks = -(-total // b)
    if placement == 'random': chan = np.random.default_rng(seed).permutation(n_blocks) % nch
    elif placement == 'permuted-rounds':
        rng = np.random.default_rng(seed); chan = np.concatenate([rng.permutation(nch) for _ in range(-(-n_blocks // nch))])[:n_blocks]
    else: chan = np.arange(n_blocks) % nch
    order = np.argsort(chan, kind='stable'); slot = np.empty(n_blocks, dtype=np.int64)
    counts = np.bincount(chan, minlength=nch); starts = np.concatenate(([0], np.cumsum(counts)[:-1])); slot[order] = np.arange(n_blocks) - np.repeat(starts, counts)
    stats = {k: 0 for k in HIT_KINDS}
    for c in range(nch):
        seq = []                                                  # (address, position, job, batch, pass)
        for ju, u in enumerate(m['users']):
            ts = sorted(s for s in {position(int(i)) for i in u['address_indices']} if int(chan[s // b]) == c)
            for bi, b0 in enumerate(range(0, len(ts), bk)):
                batch = ts[b0:b0 + bk]; addr = [(relayout(int(slot[s // b]) * b * 512 + (s % b) * 512, layout, b), s) for s in batch]
                if pair:
                    for a, s in addr: seq.append((a, s, ju, bi, 0)); seq.append((relayout(int(slot[s // b]) * b * 512 + (s % b) * 512 + tb, layout, b), s, ju, bi, 0))
                else:
                    seq += [(a, s, ju, bi, 0) for a, s in addr] + [(relayout(int(slot[s // b]) * b * 512 + (s % b) * 512 + tb, layout, b), s, ju, bi, 1) for a, s in addr]
        open_row = {}; opener = {}; prev = None
        for a, s, ju, bi, ps in seq:
            region = a >> 13
            for bank, row in banks_of(a):
                if open_row.get(bank) == row:
                    oj, ob, op = opener[bank]
                    if prev is not None and region == prev[0] and prev[1:4] == (ju, bi, ps):
                        stats[HIT_KINDS[1] if s == prev[4] + 1 or s == prev[4] else HIT_KINDS[2]] += 1
                    elif (oj, ob, op) == (ju, bi, ps): stats[HIT_KINDS[3]] += 1
                    elif (oj, ob) == (ju, bi): stats[HIT_KINDS[4]] += 1
                    else: stats[HIT_KINDS[5]] += 1
                else:
                    stats[HIT_KINDS[0]] += 1; open_row[bank] = row; opener[bank] = (ju, bi, ps)
            prev = (region, ju, bi, ps, s)
    tot = sum(stats.values())
    return {k: 100.0 * v / tot for k, v in stats.items()}


def banks_of(a):
    """the (bank, row) pairs a 256 B row at channel address a touches: one bank per pair"""
    bg_hi = (a >> 13) & 1; bank = (a >> 16) & 3; row = ((a >> 14) & 3) | ((a >> 18) << 2)
    return [((k, bg_hi, bank), row) for k in range(8)]


def replay(seq, window):
    open_row = {}; acts = 0
    if window <= 1:
        for a in seq:
            for b, r in banks_of(a):
                if open_row.get(b) != r: acts += 1; open_row[b] = r
        return acts
    pend = deque(); it = iter(seq)
    for a in it:
        pend.append(a)
        if len(pend) >= window: break
    while pend:
        pick = None
        for j, a in enumerate(pend):                          # first-ready: the oldest request whose rows are all open
            if all(open_row.get(b) == r for b, r in banks_of(a)): pick = j; break
        if pick is None: pick = 0
        a = pend[pick]; del pend[pick]
        for b, r in banks_of(a):
            if open_row.get(b) != r: acts += 1; open_row[b] = r
        nxt = next(it, None)
        if nxt is not None: pend.append(nxt)
    return acts


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+'); ap.add_argument('--window', type=int, default=16); ap.add_argument('--csv', default=None)
    ap.add_argument('--layout', default='interleaved', choices=('interleaved', 'attached', 'detached8k', 'detached64k', 'detachedfar'), help='estimate another layout than the recorded one')
    ap.add_argument('--placement', default=None, choices=('striped', 'random', 'permuted-rounds', 'rotated1', 'rotated3', 'rotated17', 'rotated32', 'xor'), help='rebuild the jobs under this block placement (striped = the recorded round robin; random = hashed channels; permuted-rounds = each round of 64 blocks dealt in a fresh random order; seed 0)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hit-sources', default=None, help='write the share of page accesses by what opened the page to this csv (uses --placement, default striped)')
    a = ap.parse_args(); rows = []
    if a.hit_sources:
        import csv
        with open(a.hit_sources, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['point', 'placement', 'seed'] + list(HIT_KINDS))
            for run in a.runs:
                t0 = Path(run); m = json.loads((t0 / 'workload.json').read_text()); pair = bool(int((m.get('kernel') or {}).get('pair_gather', 0) or 0))
                hs = hit_sources(m, pair, a.layout, a.placement or 'striped', a.seed)
                w.writerow([t0.parent.name, a.placement or 'striped', a.seed] + [f'{hs[k]:.2f}' for k in HIT_KINDS])
                print(t0.parent.name, ' '.join(f'{v:.1f}' for v in hs.values()), flush=True)
        return
    for run in a.runs:
        t0 = Path(run); m = json.loads((t0 / 'workload.json').read_text())
        pair = bool(int((m.get('kernel') or {}).get('pair_gather', 0) or 0))
        r = json.loads((t0 / 'saf.json').read_text()) if (t0 / 'saf.json').exists() else {}
        if a.placement:
            seq, rows_per_ch = sequences_by_placement(m, pair, a.layout, a.placement, a.seed); skew = float(rows_per_ch.max() / rows_per_ch.mean())
        else:
            seq = channel_sequences(m, pair, a.layout); skew = None
        nrows = sum(len(s) for s in seq.values())
        est = {}
        for name, w in (('in-order', 1), (f'first-ready W={a.window}', a.window), ('first-ready W=48', 48)):
            est[name] = sum(replay(s, w) for s in seq.values()) / nrows
        meas = r.get('act_per_entry')
        line = {'point': t0.parent.name, 'layout': a.layout, 'placement': a.placement or 'recorded', 'skew': skew, 'pair': pair, 'rows': nrows, 'measured': meas, **est}
        rows.append(line)
        print(f"{t0.parent.name:52s} {a.layout:12s} {a.placement or 'recorded':9s}" + (f" skew {skew:.3f}" if skew else "") + f" rows {nrows:7d} measured {meas if meas is None else f'{meas:.2f}':>5} " + ' '.join(f'{k} {v:.2f}' for k, v in est.items()), flush=True)
    if a.csv:
        import csv
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
