from itertools import chain

from mgp.ic import Candidates
from mgp.objects import CODES, INCOMPLETE, OPERATOR, SEMANTIC, Incomplete, Operator, OperatorList, Semantic, selection_copy, set_operands
from mgp.values import compute

_ATOMS = {'x1': 11, 'x2': 12}


class Deferred:
    __slots__ = ('original', 'context', 'result')

    def __init__(self, original, context):
        self.original, self.context, self.result = original, context, None


class Variant:
    __slots__ = ('obj', 'changes', 'level', 'pieces')

    def __init__(self, obj, changes, level, pieces):
        self.obj, self.changes, self.level, self.pieces = obj, changes, level, pieces


class Stream:
    __slots__ = ('items', 'gen', 'done')

    def __init__(self, gen):
        self.items, self.gen, self.done = [], gen, False

    def get(self, i):
        while len(self.items) <= i and not self.done:
            try:
                self.items.append(next(self.gen))
            except StopIteration:
                self.done = True
        return self.items[i] if i < len(self.items) else None

    def upto(self, level):
        i = 0
        while True:
            v = self.get(i)
            if v is None or v.level > level:
                return
            yield v
            i += 1

    def reaches(self, level):
        i = 0
        while True:
            v = self.get(i)
            if v is None:
                return False
            if v.level >= level:
                return True
            i += 1


def is_completion(a, b):
    if a.kind == OPERATOR or b.kind == OPERATOR:
        return False
    return a.kind == INCOMPLETE or b.kind == INCOMPLETE


def expression(n):
    if n.kind == OPERATOR:
        return hash((8, n.ops.signature, n.atomic))
    if n.kind == INCOMPLETE:
        return hash((7, n.head.ops.signature, expression(n.semantic)))
    stack = [n]
    while stack:
        m = stack[-1]
        if 'expression' in m.cache:
            stack.pop()
            continue
        if not m.children:
            m.cache['expression'] = hash((9, _ATOMS[m.name]))
            stack.pop()
            continue
        missing = [c for c in m.children if 'expression' not in c.cache]
        if missing:
            stack.extend(missing)
            continue
        m.cache['expression'] = hash((CODES[m.op],) + tuple(c.cache['expression'] for c in m.children))
        stack.pop()
    return n.cache['expression']


class Merge:
    def __init__(self, s, ic):
        self.s, self.ic = s, ic
        self.revisit = s.strategy == 'revisit_ic'
        self.ms_decisions = 0
        self.evaluations = 0
        self.revisit_evaluations = 0
        self.revisit_cut_merges = 0
        self.cut = False
        self.observer = None
        self._streams, self._decisions = {}, {}

    def merge(self, left, right):
        if self.revisit and is_completion(left, right):
            new, construction = self.merge_revisit(left, right)
        else:
            new, construction = self.merge_base(left, right)
        return set_operands(new, left, right, construction)

    def computed(self, op, s1, s2, replay=False):
        if replay:
            self.revisit_evaluations += 1
        self.evaluations += 1
        new = Semantic.computed(op, (s1, s2), compute(op, s1.values, s2.values))
        if self.observer is not None:
            self.observer(new)
        return new

    def merge_base(self, a, b, replay=False):
        if a.kind == SEMANTIC and b.kind == SEMANTIC:
            chosen, position = self.ic.choose(Candidates.of([a, b]))
            return selection_copy(chosen), ('selection', 0 if position == 0 else 1)

        if a.kind == OPERATOR and b.kind == OPERATOR:
            if a.atomic != b.atomic:
                self.ms_decisions += 1
                k = 0 if a.atomic else 1
                return Operator.from_list((a, b)[k].ops, True), ('keep', k)
            if a.arity != b.arity:
                self.ms_decisions += 1
                k = 0 if a.arity < b.arity else 1
                return Operator.from_list((a, b)[k].ops, (a, b)[k].atomic), ('keep', k)
            return Operator.from_list(OperatorList.concat(a.ops, b.ops), False), ('concat',)

        if a.kind == OPERATOR or b.kind == OPERATOR:
            k = 0 if a.kind == OPERATOR else 1
            head, other = (a, b) if k == 0 else (b, a)
            if other.kind == INCOMPLETE:
                self.ms_decisions += 1
                return Incomplete.new(other.semantic, head), ('head_change', k)
            return Incomplete.new(other, head), ('incomplete', k)

        sa = a.semantic if a.kind == INCOMPLETE else a
        sb = b.semantic if b.kind == INCOMPLETE else b
        candidates = Candidates()
        done = {}
        if a.kind == INCOMPLETE:
            candidates.add_list(a.head.ops, self._mapping(a.head.ops, sa, sb, done, replay))
        if b.kind == INCOMPLETE:
            first, second = (sb, sa) if self.s.complete_into_hole else (sa, sb)
            candidates.add_list(b.head.ops, self._mapping(b.head.ops, first, second, done, replay))
        chosen, position = self.ic.choose(candidates)
        n_a = len(a.head.ops) if a.kind == INCOMPLETE else 0
        if a.kind == INCOMPLETE and position < n_a:
            return chosen, ('completion', 0, position)
        return chosen, ('completion', 1, position - n_a)

    def _mapping(self, ops, first, second, done, replay):
        mapping = {}
        for symbol in ops.distinct():
            k = (symbol, id(first), id(second))
            if k not in done:
                done[k] = self.computed(symbol, first, second, replay)
            mapping[symbol] = done[k]
        return mapping

    def _heads(self, a, b, done, replay):
        sa = a.semantic if a.kind == INCOMPLETE else a
        sb = b.semantic if b.kind == INCOMPLETE else b
        out = []
        if a.kind == INCOMPLETE:
            out.append((a.head.ops, self._mapping(a.head.ops, sa, sb, done, replay), 0))
        if b.kind == INCOMPLETE:
            first, second = (sb, sa) if self.s.complete_into_hole else (sa, sb)
            out.append((b.head.ops, self._mapping(b.head.ops, first, second, done, replay), 1))
        return out

    def merge_revisit(self, left, right):
        self.cut = False
        vl, vr = self.variants(left), self.variants(right)
        pairs = sorted(((i, j) for j in range(len(vr)) for i in range(len(vl))), key=lambda p: (p[0] + p[1], p[1]))
        candidates, construction, kept, done = Candidates(), {}, {}, {}
        for n, (i, j) in enumerate(pairs):
            if n == self.s.revisit_ic_pairs:
                self.cut = True
                break
            for ops, mapping, k_head in self._heads(vl[i][0], vr[j][0], done, i > 0 or j > 0):
                unique = {}
                for symbol, obj in mapping.items():
                    e = expression(obj)
                    if e not in kept:
                        kept[e] = obj
                        construction[id(obj)] = ('completion', k_head, ops.first[symbol])
                    unique[symbol] = kept[e]
                candidates.add_list(ops, unique)
        if self.cut:
            self.revisit_cut_merges += 1
        chosen, _ = self.ic.choose(candidates)
        original = chosen.chosen if chosen.chosen is not None else chosen
        return chosen, construction[id(original)]

    def variants(self, x):
        if x.variants is not None:
            items, touched = x.variants
            self.cut = self.cut or touched
            return items
        if x.kind == INCOMPLETE:
            inner = self.variants(x.semantic)
            items = [(x, 0, -1)] + [(Incomplete.new(v, x.head), c, p) for v, c, p in inner[1:]]
            touched = x.semantic.variants[1]
        elif x.kind == OPERATOR:
            items, touched = [(x, 0, -1)], False
        else:
            stream = self._stream(x)
            cap = self.s.revisit_ic_variants
            items = [(x, 0, -1)]
            while len(items) < cap:
                v = stream.get(len(items) - 1)
                if v is None:
                    break
                items.append((v.obj, len(v.changes), v.level))
            touched = stream.get(cap - 1) is not None
        x.variants = (items, touched)
        self.cut = self.cut or touched
        return items

    def _stream(self, n):
        item = self._streams.get(id(n))
        if item is None or item[0] is not n:
            item = self._streams[id(n)] = (n, Stream(self._produce(n)))
        return item[1]

    def _produce(self, n):
        seen = {expression(n)}
        if n.alternatives:
            source = self._choice_variants(n)
        elif n.children:
            source = self._node_variants(n)
        else:
            return
        for v in source:
            e = expression(v.obj)
            if e not in seen:
                seen.add(e)
                yield v

    def _choice_variants(self, n):
        key = id(n.alternatives)
        entries = [n.chosen] + [a for a in n.alternatives if a is not n.chosen]
        for entry in entries[1:]:
            obj = self._resolve(entry)
            w = self._choice(obj, tuple(obj if a is entry else a for a in n.alternatives))
            yield Variant(w, {key: entry}, 0, {id(n): (n, w)})
        level = 1
        while True:
            deeper = False
            for entry in entries:
                stream = self._stream(self._resolve(entry))
                for x in stream.upto(level - 1):
                    if x.level == level - 1:
                        yield self._through(n, key, entry, x)
                deeper = deeper or stream.reaches(level)
            if not deeper:
                return
            level += 1

    def _choice(self, obj, alternatives):
        w = obj.copy()
        w.alternatives, w.chosen, w.variants = alternatives, obj, None
        return w

    def _through(self, n, key, entry, x):
        changes = dict(x.changes)
        if entry is not n.chosen:
            changes[key] = entry
        context = {'changes': changes, 'pieces': dict(x.pieces)}
        w = self._choice(x.obj, tuple(x.obj if a is entry else Deferred(a, context) for a in n.alternatives))
        pieces = dict(x.pieces)
        pieces[id(n)] = (n, w)
        return Variant(w, changes, x.level + 1, pieces)

    def _node_variants(self, n):
        c1, c2 = n.children
        s1, s2 = self._stream(c1), self._stream(c2)
        level = 0
        while True:
            for v2 in chain((None,), s2.upto(level)):
                for v1 in chain((None,), s1.upto(level)):
                    if v1 is None and v2 is None:
                        continue
                    if max(v.level for v in (v1, v2) if v is not None) == level:
                        v = self._combine(n, (c1, c2), (v1, v2), level)
                        if v is not None:
                            yield v
            if not (s1.reaches(level + 1) or s2.reaches(level + 1)):
                return
            level += 1

    def _combine(self, n, children, chosen, level):
        changes, pieces = {}, {}
        for v in chosen:
            if v is None:
                continue
            for k, entry in v.changes.items():
                if changes.get(k, entry) is not entry:
                    return None
                changes[k] = entry
            pieces.update(v.pieces)
        sides = []
        for c, v in zip(children, chosen):
            obj = c if v is None else v.obj
            other = {k: e for k, e in changes.items() if v is None or k not in v.changes}
            if other and not self._decisions_of(c).isdisjoint(other):
                obj = self._apply(obj, {'changes': other, 'pieces': pieces})
            sides.append(obj)
        obj = self.computed(n.op, sides[0], sides[1], replay=True)
        pieces = dict(pieces)
        pieces[id(n)] = (n, obj)
        return Variant(obj, changes, level, pieces)

    def _decisions_of(self, n):
        stack = [n]
        while stack:
            m = stack[-1]
            item = self._decisions.get(id(m))
            if item is not None and item[0] is m:
                stack.pop()
                continue
            below = (m.chosen,) if m.alternatives else m.children
            missing = [c for c in below if self._decisions.get(id(c), (None,))[0] is not c]
            if missing:
                stack.extend(missing)
                continue
            out = frozenset().union(*(self._decisions[id(c)][1] for c in below))
            if m.alternatives:
                out = out | {id(m.alternatives)}
            self._decisions[id(m)] = (m, out)
            stack.pop()
        return self._decisions[id(n)][1]

    def _resolve(self, entry):
        if not isinstance(entry, Deferred):
            return entry
        if entry.result is None:
            entry.result = self._apply(self._resolve(entry.original), entry.context)
        return entry.result

    def _apply(self, root, context):
        changes, pieces = context['changes'], context['pieces']
        memo = {k: r for k, (_, r) in pieces.items()}
        stack = [root]
        while stack:
            node = stack[-1]
            k = id(node)
            if k in memo:
                stack.pop()
                continue
            if node.alternatives:
                entry = changes.get(id(node.alternatives))
                selected = node.chosen if entry is None else entry
                choice = self._resolve(selected)
                if id(choice) not in memo:
                    stack.append(choice)
                    continue
                r = memo[id(choice)]
                if entry is None and r is choice:
                    memo[k] = node
                else:
                    memo[k] = self._choice(r, tuple(r if a is selected else Deferred(a, context) for a in node.alternatives))
                    pieces[k] = (node, memo[k])
                stack.pop()
                continue
            if not node.children:
                memo[k] = node
                stack.pop()
                continue
            missing = [c for c in node.children if id(c) not in memo]
            if missing:
                stack.extend(missing)
                continue
            a, b = (memo[id(c)] for c in node.children)
            if a is node.children[0] and b is node.children[1]:
                memo[k] = node
            else:
                memo[k] = self.computed(node.op, a, b, replay=True)
                pieces[k] = (node, memo[k])
            stack.pop()
        return memo[id(root)]
