from mgp.objects import INCOMPLETE, INDEX, OPERATOR, SEMANTIC, active, nodes_in_order, pick_by_rank

KINDS = (SEMANTIC, OPERATOR, INCOMPLETE)


class Strategy:
    def __init__(self, s):
        self.s = s
        self.constructive = s.strategy == 'constructive'
        self.allowed_with = {k: tuple(u for u in KINDS if self.allowed_kinds(k, u)) for k in KINDS}
        self._moves = {}

    def allowed_kinds(self, a, b):
        return not self.constructive or frozenset((a, b)) in self.s.allowed_pairs

    def allowed(self, a, b):
        return self.allowed_kinds(a.kind, b.kind)

    def new_merge(self, workspace):
        alive = {id(x) for x in workspace}
        self._moves = {k: v for k, v in self._moves.items() if k in alive}

    def _active_moves(self, x):
        item = self._moves.get(id(x))
        if item is None or item[0] is not x:
            act = active(x, self.s.complete_into_hole)
            allowed = self.allowed_with[x.kind]
            moves = [(p, n) for p, n in nodes_in_order(x) if n.accessible and n.kind in allowed and p in act]
            item = self._moves[id(x)] = (x, moves)
        return item[1]

    def n_im_moves(self, x):
        if self.s.p_im == 0 or x.leaf:
            return 0
        if self.s.im_dead_branches:
            return sum(x.left.counts[INDEX[k]] + x.right.counts[INDEX[k]] for k in self.allowed_with[x.kind])
        return len(self._active_moves(x))

    def pick_im_move(self, x, g):
        if self.s.im_dead_branches:
            return pick_by_rank(x, self.allowed_with[x.kind], g.randrange(self.n_im_moves(x)))
        moves = self._active_moves(x)
        return moves[g.randrange(len(moves))]

    def em_partners(self, i, workspace):
        x = workspace[i]
        return [j for j, y in enumerate(workspace) if j != i and self.allowed(x, y)]

    def has_em_partner(self, i, workspace, kind_counts):
        if not self.constructive:
            return len(workspace) > 1
        k = workspace[i].kind
        return any(kind_counts[u] - (u == k) > 0 for u in self.allowed_with[k])
