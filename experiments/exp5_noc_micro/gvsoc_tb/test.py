# SPDX-License-Identifier: Apache-2.0
"""Experiment 5 GVSoC micro-benchmarks on the SoftHier FlooNoC v2 router.

Routers on row y = 1 at x = 1..N; the sink sits east of the last router (border position), so every
flit routes straight east. Sources inject single-flit wide read-response flits (is_rsp) into router
inputs: 'left' (west), 'down' (south, like an edge-row HBM NI), 'up', 'local'.

Cases (target parameter `case`):
  p1          S->R->sink, always ready
  p2a/b/c     p1 with sink ready patterns: short stall / periodic 4-on-4-off / long stall then release
  p3          2->1 merge (west + south)            p4_3, p4_4   3->1 / 4->1 merge
  p5          p3 + long sink stall then release
  p6a         S->R0->R1->sink                       p6b          p6a + south injection at R1
  p7_N        parking lot, N routers: west source at R0, south source at R1..R(N-1)
  p7f_N       parking lot with a south source at every router incl. R0 (corner-like)
Mixed-destination (head-of-line) cases, flits choose among several sinks (random 50/50 unless 'd'):
  h1          one source (west) -> R0 -> {east sink, north sink}: control
  h2 / h2d    two sources (west, south) -> R0 -> {east, north}: a 2x2 input-queued switch (random / alternating)
  hc          R0 (west + south sources) -> R1 (south source); north sinks at R0 and R1, east sink after R1
  hc4         edge-row bridge: 4 routers, west source + south source at every router, north sinks everywhere
"""
import gvsoc.systree
import gvsoc.runner
import vp.clock_domain
from gvrun.parameter import TargetParameter
from pulp.chips.soft_hier_old.floonoc_v2.floonoc_v2 import FloonocRouterV2

RIGHT, LEFT, UP, DOWN, LOCAL = 0, 1, 2, 3, 4
MODE = [0]          # exp6 router mode (0 FIFO, 1 shared-capacity VOQ, 2 large VOQ), set by Chip
WARM = 200          # sink ready patterns start here
LONG_STALL = '0' * 200


class MicroSource(gvsoc.systree.Component):
    def __init__(self, parent, name, src_id, dest, nb_flits, rate=1.0, start=1, dests='', dest_random=True):
        super().__init__(parent, name)
        self.add_sources(['micro_source.cpp'])
        for k, v in (('src_id', src_id), ('dest_x', dest[0]), ('dest_y', dest[1]), ('nb_flits', nb_flits),
                     ('start_cycle', start), ('rate', float(rate)), ('dests', dests), ('dest_random', dest_random)):
            self.add_property(k, v)

    def o_OUTPUT(self, itf):
        self.itf_bind('output', itf, signature='floonoc_link')


class MicroSink(gvsoc.systree.Component):
    def __init__(self, parent, name, queue, expected, pattern='', repeat=False, start=WARM, log='sink.log', end_cycle=0):
        super().__init__(parent, name)
        self.add_sources(['micro_sink.cpp'])
        for k, v in (('queue', queue), ('expected', expected), ('ready_pattern', pattern), ('ready_repeat', repeat),
                     ('ready_start', start), ('log', log), ('end_cycle', end_cycle)):
            self.add_property(k, v)

    def i_INPUT(self):
        return gvsoc.systree.SlaveItf(self, 'input', signature='floonoc_link')


def topology(case):
    """(number of routers, [(router index, input dir)], sink pattern, repeat)."""
    if case == 'p1':
        return 1, [(0, LEFT)], '', False
    if case == 'p2a':
        return 1, [(0, LEFT)], '111001111111', False
    if case == 'p2b':
        return 1, [(0, LEFT)], '11110000', True
    if case == 'p2c':
        return 1, [(0, LEFT)], LONG_STALL, False
    if case == 'p3':
        return 1, [(0, LEFT), (0, DOWN)], '', False
    if case == 'p4_3':
        return 1, [(0, LEFT), (0, DOWN), (0, UP)], '', False
    if case == 'p4_4':
        return 1, [(0, LEFT), (0, DOWN), (0, UP), (0, LOCAL)], '', False
    if case == 'p5':
        return 1, [(0, LEFT), (0, DOWN)], LONG_STALL, False
    if case == 'p6a':
        return 2, [(0, LEFT)], '', False
    if case == 'p6b':
        return 2, [(0, LEFT), (1, DOWN)], '', False
    if case.startswith('p7f_'):
        n = int(case[4:])
        return n, [(0, LEFT)] + [(i, DOWN) for i in range(n)], '', False
    if case.startswith('p7_'):
        n = int(case[3:])
        return n, [(0, LEFT)] + [(i, DOWN) for i in range(1, n)], '', False
    raise ValueError(case)


HOL = {   # case: (routers, [(router, input dir, sink keys)], north-sink routers, random)
    'h1': (1, [(0, LEFT, 'E N0')], [0], True),
    'h2': (1, [(0, LEFT, 'E N0'), (0, DOWN, 'E N0')], [0], True),
    'h2d': (1, [(0, LEFT, 'E N0'), (0, DOWN, 'N0 E')], [0], False),
    'hc': (2, [(0, LEFT, 'E N0 N1'), (0, DOWN, 'E N0 N1'), (1, DOWN, 'E N1')], [0, 1], True),
    # edge-row bridge (P8-lite): 4 routers, a west source and an HBM-like south source at every router;
    # each flit leaves the row north at any later router or continues east
    'hc4': (4, [(0, LEFT, 'E N0 N1 N2 N3')] + [(i, DOWN, ' '.join(['E'] + [f'N{j}' for j in range(i, 4)])) for i in range(4)],
            [0, 1, 2, 3], True),
}
HOL_END = 6000


class Bench(gvsoc.systree.Component):
    def __init__(self, parent, name, case, queue, nb_flits, rate):
        super().__init__(parent, name)
        if case in HOL:
            self.hol(case, queue, rate)
            return
        n, srcs, pattern, repeat = topology(case)
        dim_x, dim_y = n + 2, 3
        routers = [FloonocRouterV2(self, f'router_{i}', x=i + 1, y=1, dim_x=dim_x, dim_y=dim_y, queue_size=queue, mode=MODE[0])
                   for i in range(n)]
        for i in range(n - 1):
            routers[i].o_OUTPUT(RIGHT, routers[i + 1].i_INPUT(LEFT))
        sink = MicroSink(self, 'sink', queue=queue, expected=len(srcs) * nb_flits, pattern=pattern, repeat=repeat)
        routers[-1].o_OUTPUT(RIGHT, sink.i_INPUT())
        for k, (r, d) in enumerate(srcs):
            s = MicroSource(self, f'src_{k}', src_id=k, dest=(n + 1, 1), nb_flits=nb_flits, rate=rate)
            s.o_OUTPUT(routers[r].i_INPUT(d))


    def hol(self, case, queue, rate):
        n, srcs, norths, rnd = HOL[case]
        dim_x, dim_y = n + 2, 3
        routers = [FloonocRouterV2(self, f'router_{i}', x=i + 1, y=1, dim_x=dim_x, dim_y=dim_y, queue_size=queue, mode=MODE[0])
                   for i in range(n)]
        for i in range(n - 1):
            routers[i].o_OUTPUT(RIGHT, routers[i + 1].i_INPUT(LEFT))
        pos = {'E': (n + 1, 1)}
        east = MicroSink(self, 'sink_E', queue=queue, expected=0, log='sink_E.log', end_cycle=HOL_END)
        routers[-1].o_OUTPUT(RIGHT, east.i_INPUT())
        for r in norths:
            pos[f'N{r}'] = (r + 1, 2)
            sk = MicroSink(self, f'sink_N{r}', queue=queue, expected=0, log=f'sink_N{r}.log')
            routers[r].o_OUTPUT(UP, sk.i_INPUT())
        for k, (r, d, keys) in enumerate(srcs):
            dests = ';'.join(f'{pos[x][0]}:{pos[x][1]}' for x in keys.split())
            s = MicroSource(self, f'src_{k}', src_id=k, dest=pos['E'], nb_flits=10 * HOL_END, rate=rate,
                            dests=dests, dest_random=rnd)
            s.o_OUTPUT(routers[r].i_INPUT(d))


class Chip(gvsoc.systree.Component):
    def __init__(self, parent, name=None):
        super().__init__(parent, name)
        case = TargetParameter(self, name='case', value='p1', description='micro-benchmark case').get_value()
        queue = TargetParameter(self, name='queue', value=2, description='router input queue size', cast=int).get_value()
        nb = TargetParameter(self, name='nb_flits', value=4000, description='flits per source', cast=int).get_value()
        rate = TargetParameter(self, name='rate', value=1.0, description='offered rate per source', cast=float).get_value()
        MODE[0] = TargetParameter(self, name='mode', value=0, description='router mode (exp6)', cast=int).get_value()
        clock = vp.clock_domain.Clock_domain(self, 'clock', frequency=1000000000)
        bench = Bench(self, 'bench', case, queue, nb, rate)
        clock.o_CLOCK(bench.i_CLOCK())


class Target(gvsoc.runner.Target):
    gapy_description = 'Experiment 5 FlooNoC micro-benchmarks'
    model = Chip
    name = 'test'
