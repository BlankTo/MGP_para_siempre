SEMANTIC, OPERATOR, INCOMPLETE = 'semantic', 'operator', 'incomplete'
INDEX = {SEMANTIC: 0, OPERATOR: 1, INCOMPLETE: 2}
CODES = {'+': 1, '-': 2, '*': 3, '/': 4}
_MODULUS = (1 << 61) - 1
_BASE = 1_000_003


def _add(a, b, kind):
    c = [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    c[INDEX[kind]] += 1
    return tuple(c)


def _minus(counts, kind):
    c = list(counts)
    c[INDEX[kind]] -= 1
    return tuple(c)


class OperatorList:
    __slots__ = ('left', 'right', 'symbol', 'n', 'first', 'signature')

    @classmethod
    def atom(cls, symbol):
        ops = object.__new__(cls)
        ops.left = ops.right = None
        ops.symbol, ops.n, ops.first = symbol, 1, {symbol: 0}
        ops.signature = CODES[symbol]
        return ops

    @classmethod
    def concat(cls, a, b):
        ops = object.__new__(cls)
        ops.left, ops.right, ops.symbol, ops.n = a, b, None, a.n + b.n
        ops.first = dict(a.first)
        for symbol, i in b.first.items():
            ops.first.setdefault(symbol, a.n + i)
        ops.signature = (a.signature * pow(_BASE, b.n, _MODULUS) + b.signature) % _MODULUS
        return ops

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        node = self
        while node.symbol is None:
            if i < node.left.n:
                node = node.left
            else:
                i -= node.left.n
                node = node.right
        return node.symbol

    def distinct(self):
        return sorted(self.first, key=self.first.get)

    def text(self, limit=6):
        if self.n <= limit:
            return ' | '.join(self[i] for i in range(self.n))
        return ' | '.join(self.distinct()) + f' ({self.n})'


class Node:
    __slots__ = ('left', 'right', 'accessible', 'counts', 'construction', 'variants')
    kind = None

    def copy(self):
        new = object.__new__(type(self))
        for cls in type(self).__mro__:
            for name in getattr(cls, '__slots__', ()):
                if hasattr(self, name):
                    setattr(new, name, getattr(self, name))
        return new

    def _init(self, counts):
        self.left = self.right = None
        self.accessible = True
        self.counts = counts
        self.construction = ('atom',)
        self.variants = None

    @property
    def leaf(self):
        return self.left is None

    def operands(self):
        return () if self.left is None else (self.left, self.right)


class Semantic(Node):
    __slots__ = ('values', 'children', 'op', 'name', 'identity', 'copy_of', 'alternatives', 'chosen', 'cache')
    kind = SEMANTIC

    @classmethod
    def atom(cls, name, values):
        s = object.__new__(cls)
        s._init((1, 0, 0))
        s.values, s.children, s.op, s.name = values, (), None, name
        s.identity, s.copy_of, s.alternatives, s.chosen, s.cache = object(), None, (), None, {}
        return s

    @classmethod
    def computed(cls, op, children, values):
        s = cls.atom(None, values)
        s.op, s.children = op, tuple(children)
        s.construction = None
        return s

    @property
    def original(self):
        node = self
        while node.copy_of is not None:
            node = node.copy_of
        return node


class Operator(Node):
    __slots__ = ('ops', 'atomic')
    kind = OPERATOR

    @classmethod
    def atom(cls, symbol):
        return cls.from_list(OperatorList.atom(symbol), True)

    @classmethod
    def from_list(cls, ops, atomic):
        o = object.__new__(cls)
        o._init((0, 1, 0))
        o.ops, o.atomic = ops, atomic
        return o

    @property
    def arity(self):
        return 2


class Incomplete(Node):
    __slots__ = ('semantic', 'head')
    kind = INCOMPLETE

    @classmethod
    def new(cls, semantic, head):
        i = object.__new__(cls)
        i._init((0, 0, 1))
        i.semantic, i.head = semantic, head
        return i


def selection_copy(chosen):
    c = chosen.copy()
    c.copy_of = chosen
    return c


def set_operands(node, left, right, construction):
    node.left, node.right = left, right
    node.accessible = True
    node.counts = _add(left.counts, right.counts, node.kind)
    node.construction = construction
    node.variants = None
    return node


def marked_copy(x, path):
    root = x.copy()
    nodes = [root]
    node = root
    for step in path:
        child = (node.right if step else node.left).copy()
        if step:
            node.right = child
        else:
            node.left = child
        nodes.append(child)
        node = child
    kind = node.kind
    for n in nodes:
        n.counts = _minus(n.counts, kind)
    node.accessible = False
    return root


def pick_by_rank(x, allowed, rank):
    path = []
    node = x
    while True:
        for step in (1, 0):
            child = node.right if step else node.left
            c = sum(child.counts[INDEX[k]] for k in allowed)
            if rank >= c:
                rank -= c
                continue
            path.append(step)
            if child.accessible and child.kind in allowed:
                if rank == 0:
                    return path, child
                rank -= 1
            node = child
            break
        else:
            raise RuntimeError('inconsistent sub-object counts')


def nodes_in_order(x):
    stack = [(x, ())]
    out = []
    while stack:
        node, path = stack.pop()
        if path:
            out.append((path, node))
        if not node.leaf:
            stack.append((node.left, path + (0,)))
            stack.append((node.right, path + (1,)))
    return out


def _operand(n, k):
    return n.right if k else n.left


def _semantic_node(i):
    while i.kind == INCOMPLETE:
        kind, k = i.construction
        i = _operand(i, 1 - k)
    return i


def _completion_values(k_head, v, into_hole):
    first, second = v.children
    if into_hole and k_head == 1:
        return second, first
    return first, second


def _completion_reading(n, v, into_hole):
    if v.op is None or len(v.children) != 2:
        return None
    for k_head in (0, 1):
        head_owner = _operand(n, k_head)
        if head_owner.kind != INCOMPLETE:
            continue
        position = head_owner.head.ops.first.get(v.op)
        if position is None:
            continue
        values = _completion_values(k_head, v, into_hole)
        if all(_explains(_semantic_node(_operand(n, j)), values[j], into_hole) for j in (0, 1)):
            return k_head, position
    return None


def _explains(m, v, into_hole):
    if v.identity is m.identity:
        return True
    c = m.construction
    if c[0] == 'selection':
        return _explains(m.left, v, into_hole) or _explains(m.right, v, into_hole)
    if c[0] == 'completion':
        return _completion_reading(m, v, into_hole) is not None
    return False


def active(x, into_hole=False):
    out = set()
    stack = []

    def operand(n, p, k):
        return _operand(n, k), p + (k,)

    def semantic_part(i, p, v):
        kind, k = i.construction
        other, q = operand(i, p, 1 - k)
        stack.append(('value' if kind == 'incomplete' else 'semantic_of', other, q, None, v))

    def whole_incomplete(i, p, v):
        if i.semantic.identity is v.identity:
            out.add(p)
        head, q = operand(i, p, i.construction[1])
        stack.append(('operator', head, q, None, None))
        semantic_part(i, p, v)

    def completion(n, p, k_head, position, v):
        values = _completion_values(k_head, v, into_hole)
        for j in (0, 1):
            op, q = operand(n, p, j)
            if op.kind != INCOMPLETE:
                stack.append(('value', op, q, None, values[j]))
            elif j == k_head:
                stack.append(('used_head', op, q, position, values[j]))
            else:
                stack.append(('semantic_of', op, q, None, values[j]))

    if x.kind == SEMANTIC:
        stack.append(('value', x, (), None, x))
    elif x.kind == OPERATOR:
        stack.append(('operator', x, (), None, None))
    else:
        stack.append(('incomplete', x, (), None, x.semantic))
    while stack:
        mode, n, p, position, v = stack.pop()
        c = n.construction
        if mode == 'value':
            if v.identity is n.identity:
                out.add(p)
                if c[0] == 'selection':
                    stack.append(('value', *operand(n, p, c[1]), None, v))
                elif c[0] == 'completion':
                    completion(n, p, c[1], c[2], v)
            elif c[0] == 'selection':
                for j in (0, 1):
                    if _explains(_operand(n, j), v, into_hole):
                        stack.append(('value', *operand(n, p, j), None, v))
                        break
            elif c[0] == 'completion':
                reading = _completion_reading(n, v, into_hole)
                if reading is not None:
                    completion(n, p, *reading, v)
        elif mode == 'operator':
            out.add(p)
            if c[0] == 'concat':
                stack.append(('operator', *operand(n, p, 0), None, None))
                stack.append(('operator', *operand(n, p, 1), None, None))
            elif c[0] == 'keep':
                stack.append(('operator', *operand(n, p, c[1]), None, None))
        elif mode == 'incomplete':
            whole_incomplete(n, p, v)
        elif mode == 'semantic_of':
            semantic_part(n, p, v)
        elif mode == 'used_head':
            head, q = operand(n, p, c[1])
            if len(head.ops) == 1:
                whole_incomplete(n, p, v)
            else:
                stack.append(('position', head, q, position, None))
                semantic_part(n, p, v)
        elif mode == 'position':
            if len(n.ops) == 1:
                stack.append(('operator', n, p, None, None))
            elif c[0] == 'concat':
                if position < len(n.left.ops):
                    stack.append(('position', *operand(n, p, 0), position, None))
                else:
                    stack.append(('position', *operand(n, p, 1), position - len(n.left.ops), None))
            elif c[0] == 'keep':
                stack.append(('position', *operand(n, p, c[1]), position, None))
    out.discard(())
    return out
