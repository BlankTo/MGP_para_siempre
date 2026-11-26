class Candidates:
    def __init__(self):
        self.segments = []
        self.n = 0

    @classmethod
    def of(cls, objects):
        c = cls()
        c.segments.append(('objects', list(objects)))
        c.n = len(objects)
        return c

    def add_list(self, ops, mapping):
        self.segments.append(('list', ops, mapping))
        self.n += len(ops)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        for s in self.segments:
            k = len(s[1])
            if i < k:
                return s[1][i] if s[0] == 'objects' else s[2][s[1][i]]
            i -= k
        raise IndexError(i)

    def distinct(self):
        seen, out, base = set(), [], 0
        for s in self.segments:
            if s[0] == 'objects':
                pairs = [(o, base + i) for i, o in enumerate(s[1])]
            else:
                pairs = [(s[2][symbol], base + s[1].first[symbol]) for symbol in s[1].distinct()]
            for o, p in pairs:
                if id(o) not in seen:
                    seen.add(id(o))
                    out.append((o, p))
            base += len(s[1])
        return out


class IC:
    def __init__(self, s, evaluator, generator):
        self.s, self.v, self.g = s, evaluator, generator
        self.revisit = s.strategy == 'revisit_ic'
        self.decisions = 0
        self.observer = None

    def choose(self, candidates):
        n = len(candidates)
        if n == 1:
            return candidates[0], 0
        self.decisions += 1
        if self.g.random() >= self.s.fitness_probability:
            position = self.g.randrange(n)
            chosen = candidates[position]
        else:
            chosen, position, best = None, None, None
            for o, p in candidates.distinct():
                e = self.v.guide_error(o)
                if chosen is None or e < best:
                    chosen, position, best = o, p, e
        if self.observer is not None:
            self.observer(candidates, chosen)
        if self.revisit:
            copy = chosen.copy()
            copy.alternatives = tuple(o for o, _ in candidates.distinct())
            copy.chosen = chosen
            copy.variants = None
            return copy, position
        return chosen, position
