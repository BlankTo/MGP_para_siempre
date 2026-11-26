import numpy as np

from mgp.merge import expression
from mgp.objects import SEMANTIC
from mgp.values import rmse


def same_values(a, b):
    return np.allclose(a.values, b.values, rtol=1e-9, atol=1e-12, equal_nan=True)


class Recorder:
    def __init__(self, der, compare):
        self.der = der
        self.steps = []
        self.fingerprint = 0
        self.stats = {k: 0 for k in ('ic', 'ic_real', 'ic_equiv', 'elite', 'elite_real', 'elite_equiv')}
        self.stats.update({'first_' + k: None for k in ('ic_real', 'ic_equiv', 'elite_real', 'elite_equiv')})
        if compare:
            der.ic.observer = self.ic
            der.elite_observer = self.elite

    def _mark(self, kind):
        self.stats[kind] += 1
        if self.stats['first_' + kind] is None:
            self.stats['first_' + kind] = self.der.n_merges + 1

    def ic(self, candidates, chosen):
        y = self.der.ds.y_clean
        clean, best = None, None
        for o, _ in candidates.distinct():
            e = rmse(o.values, y)
            if clean is None or e < best:
                clean, best = o, e
        self.stats['ic'] += 1
        if clean is not chosen:
            self._mark('ic_equiv' if same_values(clean, chosen) else 'ic_real')

    def elite(self, ws, i):
        y = self.der.ds.y_clean
        j, best = None, None
        for k, x in enumerate(ws):
            if x.kind == SEMANTIC:
                e = rmse(x.values, y)
                if j is None or e < best:
                    j, best = k, e
        self.stats['elite'] += 1
        if i != j and i is not None and j is not None:
            self._mark('elite_equiv' if same_values(ws[i], ws[j]) else 'elite_real')

    def step(self):
        u = self.der.last
        move = (u['move'], u['first'], u.get('second'), tuple(u.get('path') or ()), expression(u['new']))
        self.fingerprint = hash((self.fingerprint,) + move)
        self.steps.append(self.fingerprint)


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(reference, recorder, reference_evaluated, evaluated):
    union = len(evaluated | reference_evaluated)
    common = len(evaluated & reference_evaluated)
    return dict(recorder.stats, identical=int(recorder.steps == reference.steps), first_divergence=first_divergence(reference.steps, recorder.steps),
                jaccard=common / union if union else 1.0, contained=common / len(evaluated) if evaluated else 1.0)
