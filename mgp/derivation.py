import math
import random
import sys
import time

from mgp.archives import Archive, BAStructure, BBAStructure, fbba_candidates
from mgp.ic import IC
from mgp.merge import Merge
from mgp.objects import INCOMPLETE, OPERATOR, SEMANTIC, marked_copy
from mgp.strategies import Strategy
from mgp.values import Evaluator

IM, EM = 'IM', 'EM'


class LimitError(RuntimeError):
    pass


def memory_mb():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        info.restype = wintypes.BOOL
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not info(current(), ctypes.byref(c), c.cb):
            raise OSError('GetProcessMemoryInfo failed: the memory limit cannot be checked')
        return c.PagefileUsage / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Derivation:
    def __init__(self, s, dataset, derivation_seed, workspace, evaluated_observer=None):
        self.s = s
        self.ds = dataset
        self.g = random.Random(derivation_seed)
        self.v = Evaluator(dataset.y, s.feedback)
        self.ic = IC(s, self.v, random.Random(self.g.getrandbits(63)))
        self.merge = Merge(s, self.ic)
        self.merge.observer = evaluated_observer
        self.strategy = Strategy(s)
        self.ws = list(workspace)
        self.best = None
        self.n_merges = self.n_im = self.n_em = self.em_fallback = self.im_fallback = 0
        self.last = None
        self.stop_reason = None
        self.elite_observer = None
        self.start = time.perf_counter()
        self.cpu_start = time.process_time()
        self.ba, self.bba = BAStructure(self), BBAStructure(self)
        for x in self.ws:
            self.update_best(x)
            self.ba.observe(x)
            self.bba.observe(x)
        self.BA = self.BBA = self.FBBA = None
        self.close_seconds = 0.0

    def elite_error(self, x):
        if x.kind == SEMANTIC:
            return self.v.guide_error(x)
        if not self.s.elite_incomplete:
            return None
        if x.kind == INCOMPLETE:
            return self.v.guide_error(x.semantic)
        return math.inf

    def find_elite(self):
        elite, best = None, None
        for i, x in enumerate(self.ws):
            e = self.elite_error(x)
            if e is not None and (elite is None or e < best):
                elite, best = i, e
        if self.elite_observer is not None:
            self.elite_observer(self.ws, elite)
        return elite

    def update_best(self, x):
        if x.kind == SEMANTIC:
            if self.best is None:
                self.best = x
            elif self.v.best_error(x) < self.v.best_error(self.best):
                self.best = x

    def can(self, i, move, counts):
        if move == IM:
            return self.strategy.n_im_moves(self.ws[i]) > 0
        return self.strategy.has_em_partner(i, self.ws, counts)

    def kind_counts(self):
        counts = {SEMANTIC: 0, OPERATOR: 0, INCOMPLETE: 0}
        for x in self.ws:
            counts[x.kind] += 1
        return counts

    def one_merge(self):
        s, g, ws = self.s, self.g, self.ws
        self.strategy.new_merge(ws)
        counts = self.kind_counts()
        elite = None
        if s.esel > 0 or s.esur > 0:
            elite = self.find_elite()
        move = EM
        if s.p_im > 0:
            if len(ws) == 1:
                move = IM
            elif g.random() < s.p_im:
                move = IM
        first = None
        if elite is not None:
            if self.can(elite, move, counts):
                if g.random() < s.esel:
                    first = elite
            elif move == IM:
                if s.esel_over_im:
                    if self.can(elite, EM, counts):
                        if g.random() < s.esel:
                            first, move = elite, EM
            else:
                if s.esel_over_em:
                    if self.can(elite, IM, counts):
                        if g.random() < s.esel:
                            first, move = elite, IM
        if first is None and move == IM:
            if s.sure_im:
                candidates = [i for i in range(len(ws)) if self.can(i, IM, counts)]
                if candidates:
                    first = g.choice(candidates)
                else:
                    move = EM
                    self.em_fallback += 1
            else:
                i = g.randrange(len(ws))
                if self.can(i, IM, counts):
                    first = i
                else:
                    move = EM
                    self.em_fallback += 1
        if first is None:
            candidates = [i for i in range(len(ws)) if self.can(i, EM, counts)]
            if candidates:
                first = g.choice(candidates)
            else:
                move = IM
                self.im_fallback += 1
                first = g.choice([i for i in range(len(ws)) if self.can(i, IM, counts)])
        if move == IM:
            x = ws[first]
            path, sub = self.strategy.pick_im_move(x, g)
            left, right = sub, marked_copy(x, path)
            if s.im_rand_order:
                if g.random() < 0.5:
                    left, right = right, left
            removed = [first]
            if s.esur_in_im:
                if first == elite:
                    if g.random() < s.esur:
                        removed = []
            self.n_im += 1
            details = {'move': IM, 'first': first, 'path': path}
        else:
            if self.strategy.constructive:
                partners = self.strategy.em_partners(first, ws)
                second = partners[g.randrange(len(partners))]
            else:
                second = g.randrange(len(ws) - 1)
                if second >= first:
                    second += 1
            left, right = ws[first], ws[second]
            if s.em_rand_order:
                if g.random() < 0.5:
                    left, right = right, left
            removed = [first, second]
            if elite in removed:
                if g.random() < s.esur:
                    removed.remove(elite)
            self.n_em += 1
            details = {'move': EM, 'first': first, 'second': second}
        new = self.merge.merge(left, right)
        for i in sorted(removed, reverse=True):
            ws.pop(i)
        ws.append(new)
        self.n_merges += 1
        self.last = dict(details, left=left, right=right, new=new, removed=removed, elite=elite)
        if new.kind == SEMANTIC:
            self.update_best(new)
            self.ba.observe(new)
        self.bba.observe(new)

    def stop(self):
        s, ws = self.s, self.ws
        if len(ws) == 1:
            if s.im_terminate_on_one:
                return 'single_object'
            if s.p_im == 0:
                return 'single_object'
        if self.n_merges >= s.merge_limit:
            return 'merge_limit'
        if len(ws) >= 2 and not self.strategy.constructive:
            return None
        counts = self.kind_counts()
        for i in range(len(ws)):
            if self.can(i, EM, counts) or self.can(i, IM, counts):
                return None
        return 'no_move'

    def check_limits(self):
        if time.perf_counter() - self.start > self.s.time_limit_seconds:
            raise LimitError('time')
        if self.n_merges % 16 == 0 and memory_mb() > self.s.memory_mb:
            raise LimitError('memory')

    def steps(self):
        while True:
            self.stop_reason = self.stop()
            if self.stop_reason is not None:
                break
            self.one_merge()
            self.check_limits()
            yield self
        self.close()

    def run(self):
        for _ in self.steps():
            pass
        return self

    def close(self):
        t = time.perf_counter()
        k = self.s.single_archive_max_size
        self.BA = Archive(k).fill(self.ba.candidates())
        self.BBA = Archive(k).fill(self.bba.candidates())
        self.FBBA = Archive(k).fill(fbba_candidates(self, self.best))
        self.close_seconds = time.perf_counter() - t
