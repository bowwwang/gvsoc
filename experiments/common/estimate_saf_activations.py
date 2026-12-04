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


def channel_sequences(m, pair):
    """{owner: [channel-local row addresses in issue order]}"""
    base = m['gather_base']; tb = m['token_bytes']; bk = m['batch_tokens'] // 2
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
                            a = base + i * tb; s.append(a % NODE_SPACE); s.append(a % NODE_SPACE + tb)
                    else:
                        for i in K: s.append((base + i * tb) % NODE_SPACE)
                        for i in V: s.append((base + i * tb) % NODE_SPACE)
    return seq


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
    a = ap.parse_args(); rows = []
    for run in a.runs:
        t0 = Path(run); m = json.loads((t0 / 'workload.json').read_text())
        pair = bool(int((m.get('kernel') or {}).get('pair_gather', 0) or 0))
        r = json.loads((t0 / 'saf.json').read_text()) if (t0 / 'saf.json').exists() else {}
        seq = channel_sequences(m, pair); nrows = sum(len(s) for s in seq.values())
        est = {}
        for name, w in (('in-order', 1), (f'first-ready W={a.window}', a.window), ('first-ready W=48', 48)):
            est[name] = sum(replay(s, w) for s in seq.values()) / nrows
        meas = r.get('act_per_entry')
        line = {'point': t0.parent.name, 'pair': pair, 'rows': nrows, 'measured': meas, **est}
        rows.append(line)
        print(f"{t0.parent.name:52s} rows {nrows:7d} measured {meas if meas is None else f'{meas:.2f}':>5} " + ' '.join(f'{k} {v:.2f}' for k, v in est.items()), flush=True)
    if a.csv:
        import csv
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
