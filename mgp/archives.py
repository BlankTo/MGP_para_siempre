import time

import numpy as np

from mgp.objects import INCOMPLETE, SEMANTIC
from mgp.symbolic import key


class Entry:
    __slots__ = ('key', 'representative', 'score', 'arrival', 'individual', 'inherited', 'occurrences')

    def __init__(self, k, representative, arrival):
        self.key, self.representative, self.arrival = k, representative, arrival
        self.score = self.individual = self.inherited = 0.0
        self.occurrences = 0


class Archive:
    def __init__(self, k):
        self.k = k
        self.entries = []

    def fill(self, candidates):
        ranked = sorted(candidates, key=lambda e: (-e.score, e.arrival))
        self.entries = ranked if self.k is None else ranked[:self.k]
        return self


def archivable(x, s):
    if x.kind != SEMANTIC:
        return False
    if x.op is None:
        if not s.archive_atoms:
            return False
    v = x.values
    if np.any(np.isinf(v)):
        return False
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return False
    if not s.archive_constants:
        if finite.size >= 2 and np.all(finite == finite[0]):
            return False
        if not key(x, s).has_variables:
            return False
    return True


def value_children(n):
    return (n.semantic,) if n.kind == INCOMPLETE else n.children


class BAStructure:
    def __init__(self, der):
        self.der = der
        self.best = {}
        self.seconds = 0.0

    def observe(self, x):
        t = time.perf_counter()
        if archivable(x, self.der.s):
            k = key(x, self.der.s)
            q = self.der.v.quality(x)
            entry = self.best.get(k.text)
            if entry is None:
                entry = self.best[k.text] = Entry(k, x, len(self.best))
                entry.score = q
            elif q > entry.score:
                entry.representative, entry.score = x, q
        self.seconds += time.perf_counter() - t

    def candidates(self):
        return list(self.best.values())


class BBAStructure:
    def __init__(self, der):
        self.der = der
        self.births = []
        self.registered = set()
        self.seen = {}
        self.seconds = 0.0

    def observe(self, x):
        t = time.perf_counter()
        stack = [(x, False)]
        while stack:
            n, ready = stack.pop()
            if id(n) in self.seen:
                continue
            if not ready:
                stack.append((n, True))
                below = list(n.operands())
                if n.kind == SEMANTIC:
                    below.extend(n.children)
                elif n.kind == INCOMPLETE:
                    below.append(n.semantic)
                stack.extend((c, False) for c in below if id(c) not in self.seen)
                continue
            self.seen[id(n)] = n
            if n.kind == SEMANTIC and n.identity not in self.registered:
                self.registered.add(n.identity)
                self.births.append(n)
        self.seconds += time.perf_counter() - t

    def candidates(self):
        s, v = self.der.s, self.der.v
        entries, received = {}, {}
        keys = {}
        for n in self.births:
            if archivable(n, s):
                k = key(n, s)
                keys[n.identity] = k
                if k.text not in entries:
                    entries[k.text] = Entry(k, n, len(entries))
        for n in reversed(self.births):
            q = v.quality(n)
            from_above = received.pop(n.identity, {})
            k = keys.get(n.identity)
            if k is not None:
                entry = entries[k.text]
                entry.individual += q
                entry.inherited += s.bb_alpha * sum(value * s.bb_decay ** d for d, value in from_above.items())
                entry.occurrences += 1
            for c in n.children:
                target = received.setdefault(c.identity, {})
                target[1] = target.get(1, 0.0) + q
                for d, value in from_above.items():
                    target[d + 1] = target.get(d + 1, 0.0) + value
        for entry in entries.values():
            entry.score = entry.individual + entry.inherited
        return list(entries.values())


def fbba_candidates(der, best):
    if best is None:
        return []
    s, v = der.s, der.v

    def children(n):
        if n.copy_of is not None:
            return (n.copy_of,)
        return value_children(n)

    ordered, visited, stack = [], set(), [(best, False)]
    while stack:
        n, ready = stack.pop()
        if ready:
            if id(n) not in visited:
                visited.add(id(n))
                ordered.append(n)
            continue
        if id(n) in visited:
            continue
        stack.append((n, True))
        stack.extend((c, False) for c in children(n) if id(c) not in visited)
    count, incoming = {id(best): 1}, {id(best): {}}
    entries = {}
    for n in reversed(ordered):
        c = count.get(id(n), 0)
        coefficients = incoming.get(id(n), {})
        transparent = n.copy_of is not None
        semantic = n.kind == SEMANTIC
        q = v.quality(n) if semantic else 0.0
        if semantic and not transparent and archivable(n, s):
            k = key(n, s)
            entry = entries.get(k.text)
            if entry is None:
                entry = entries[k.text] = Entry(k, n, len(entries))
            entry.individual += q * c
            entry.occurrences += c
            entry.inherited += s.fbb_alpha * sum(value * s.fbb_decay ** d for d, value in coefficients.items())
        if semantic and not transparent:
            outgoing = {d + 1: value for d, value in coefficients.items()}
            outgoing[1] = outgoing.get(1, 0.0) + q * c
        else:
            outgoing = coefficients
        for ch in children(n):
            count[id(ch)] = count.get(id(ch), 0) + c
            target = incoming.setdefault(id(ch), {})
            for d, value in outgoing.items():
                target[d] = target.get(d, 0.0) + value
    for entry in entries.values():
        entry.score = entry.individual + entry.inherited
    return list(entries.values())
