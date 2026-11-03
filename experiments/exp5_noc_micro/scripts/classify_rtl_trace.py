#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment 5: classify every missing transfer on router 0's E and N outputs from the RTL trace
(tb_exp5 +TRACE=1, h2 case). Classes for an idle output o in a cycle:
  hol        every valid input head wants the other output (the head blocks flits behind it)
  no_valid   no input head is valid
  ready_low  a head wants o but o's downstream is not ready
  other      a head wants o and o is ready, yet nothing moved (must be 0 for a work-conserving router)
"""
import re
import sys
from collections import Counter

CROSSBAR = '--crossbar' in sys.argv
for f in [a for a in sys.argv[1:] if not a.startswith('--')]:
    cls = {'E': Counter(), 'N': Counter()}
    for line in open(f):
        m = re.match(r'(\d+) \| W (\d) (\S) (\d) \| S (\d) (\S) (\d) \| E (\d) (\d) \| N (\d) (\d)', line)
        c, wv, ww, wm, sv, sw, sm, ev, er, nv, nr = m.groups()
        heads = [w for v, w in ((wv, ww), (sv, sw)) if v == '1']
        moved = [w for v, w, mv in ((wv, ww, wm), (sv, sw, sm)) if v == '1' and mv == '1']
        for o, valid, ready in (('E', ev, er), ('N', nv, nr)):
            if CROSSBAR:
                # crossbar level (input FIFO head -> output): needed when an output FIFO sits behind it
                if o in moved:
                    cls[o]['transfer'] += 1
                elif not heads:
                    cls[o]['no_valid'] += 1
                elif o not in heads:
                    cls[o]['hol'] += 1
                else:
                    cls[o]['blocked_head_wants_o'] += 1   # output FIFO full / lost arbitration
                continue
            if valid == '1' and ready == '1':
                cls[o]['transfer'] += 1
            elif not heads:
                cls[o]['no_valid'] += 1
            elif o not in heads:
                cls[o]['hol'] += 1
            elif ready == '0':
                cls[o]['ready_low'] += 1
            else:
                cls[o]['other'] += 1
    print(f, {o: dict(v) for o, v in cls.items()})
