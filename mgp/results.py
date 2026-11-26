import io
import time
import zlib
from functools import lru_cache

import numpy as np

from mgp.problems import PROBLEMS, catalog
from mgp.symbolic import key, label, terms_key
from mgp.values import compute, rmse

ARCHIVES = ('BA', 'BBA', 'FBBA')


@lru_cache(maxsize=None)
def catalog_keys(target):
    problem = PROBLEMS[target]
    return {terms_key(terms).text: identifier for identifier, terms in catalog(problem)}


@lru_cache(maxsize=None)
def target_key(target):
    return terms_key(PROBLEMS[target].terms)


class Observer:
    def __init__(self, s, dataset, target, save_evaluated=False):
        self.s, self.ds, self.kt = s, dataset, target_key(target)
        self.built = False
        self.evaluated = set() if save_evaluated else None
        self.seconds = 0.0

    def __call__(self, node):
        t = time.perf_counter()
        if not self.built:
            if rmse(node.values, self.ds.y_clean) <= self.s.perfect_fit_tolerance:
                self.built = key(node, self.s) == self.kt
        if self.evaluated is not None:
            self.evaluated.add(key(node, self.s).h)
        self.seconds += time.perf_counter() - t


def evaluate_on(n, x):
    memo = {}
    stack = [n]
    while stack:
        m = stack[-1]
        if m.identity in memo:
            stack.pop()
            continue
        if not m.children:
            memo[m.identity] = np.asarray(x[m.name], dtype=float)
            stack.pop()
            continue
        missing = [c for c in m.children if c.identity not in memo]
        if missing:
            stack.extend(missing)
            continue
        a, b = (memo[c.identity] for c in m.children)
        memo[m.identity] = compute(m.op, a, b)
        stack.pop()
    return memo[n.identity]


def mask(archive, bits):
    m = 0
    for entry in archive.entries:
        i = bits.get(entry.key.text)
        if i is not None:
            m |= 1 << i
    return m


def compact_entries(archive, bits):
    entries = sorted(archive.entries, key=lambda e: e.arrival)
    h = np.array([e.key.h for e in entries], dtype=np.int64)
    s = np.array([e.score for e in entries], dtype=np.float64)
    b = np.array([bits.get(e.key.text, -1) for e in entries], dtype=np.int16)
    return h, s, b


def compress(**arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def results(der, target, obs):
    s, ds, best = der.s, der.ds, der.best
    bits = catalog_keys(target)
    r = {'merges': der.n_merges, 'stop': der.stop_reason, 'n_im': der.n_im, 'n_em': der.n_em, 'em_fallback': der.em_fallback,
         'im_fallback': der.im_fallback, 'ic_decisions': der.ic.decisions, 'ms_decisions': der.merge.ms_decisions,
         'evaluations': der.merge.evaluations, 'revisit_evaluations': der.merge.revisit_evaluations,
         'revisit_cut_merges': der.merge.revisit_cut_merges, 'built': int(obs.built)}
    total = time.perf_counter() - der.start
    archives = der.ba.seconds + der.bba.seconds + der.close_seconds
    r.update(cpu_total=time.process_time() - der.cpu_start, time_total=total, time_archives=archives, time_observation=obs.seconds,
             time_search=total - archives - obs.seconds)
    if best is not None:
        k = key(best, s)
        test_error = rmse(evaluate_on(best, ds.x_test), ds.y_test)
        r.update(train_error=der.v.error(best), clean_error=rmse(best.values, ds.y_clean), test_error=test_error,
                 numerical=int(test_error <= s.perfect_fit_tolerance), symbolic=int(k == target_key(target)),
                 best_key=k.h, best=label(k)[:300])
    for name in ARCHIVES:
        archive = getattr(der, name)
        r[name + '_entries'] = len(archive.entries)
        r[name + '_mask'] = mask(archive, bits)
    entries = None
    if s.save_entries:
        arrays = {}
        for name in ARCHIVES:
            arrays[name + '_h'], arrays[name + '_s'], arrays[name + '_b'] = compact_entries(getattr(der, name), bits)
        entries = compress(**arrays)
    evaluated = None
    if obs.evaluated is not None:
        evaluated = zlib.compress(np.array(sorted(obs.evaluated), dtype=np.int64).tobytes())
    return r, entries, evaluated
