import hashlib

import sympy
from sympy import QQ, field
from sympy.polys import rings
from sympy.polys.heuristicgcd import heugcd
from sympy.polys.polyerrors import HeuristicGCDFailed

from mgp.objects import SEMANTIC


def _gcd_ZZ(f, g):
    try:
        return heugcd(f, g)
    except HeuristicGCDFailed:
        return f.ring.dmp_inner_gcd(f, g)


rings.PolyElement._gcd_ZZ = _gcd_ZZ

_FIELD, _X1, _X2 = field('x1,x2', QQ)
_GENERATORS = {'x1': _X1, 'x2': _X2}


class Key:
    __slots__ = ('fraction', 'guards', 'text', 'h', 'undefined', 'has_variables')

    def __init__(self, text, fraction=None, guards=frozenset(), undefined=False, has_variables=True):
        self.fraction, self.guards, self.undefined, self.has_variables = fraction, guards, undefined, has_variables
        self.text = text if not guards else text + '  [' + ', '.join(sorted(guards)) + ' != 0]'
        self.h = int.from_bytes(hashlib.sha256(self.text.encode()).digest()[:8], 'big', signed=True)

    def __eq__(self, other):
        return isinstance(other, Key) and self.text == other.text

    def __hash__(self):
        return self.h


UNDEFINED = Key('undefined', undefined=True, has_variables=False)


def _terms(f):
    return len(f.numer.terms()) + len(f.denom.terms())


def _degree(p):
    return max((sum(m) for m in p.monoms()), default=0)


def _has_variables(f):
    return _degree(f.numer) > 0 or _degree(f.denom) > 0


def from_fraction(f, guards=frozenset()):
    return Key(str(f), f, frozenset(guards), has_variables=_has_variables(f))


def division_guards(p, s):
    if p.is_ground:
        return frozenset()
    if _degree(p) > s.sympy_guard_max_degree or len(p.terms()) > s.sympy_guard_max_terms:
        return frozenset({str(p.monic())})
    out = set()
    for factor, _ in p.factor_list()[1]:
        if factor.is_ground:
            continue
        factor = factor.monic()
        variables = {i for m in factor.monoms() for i, e in enumerate(m) if e}
        if len(variables) == 1:
            if sympy.Poly(factor.as_expr()).count_roots() == 0:
                continue
        out.add(str(factor))
    return frozenset(out)


def _fallback(op, ka, kb):
    return Key(f'h:{op}:{ka.h}:{kb.h}', None, ka.guards | kb.guards)


def combine(op, ka, kb, s):
    if ka.undefined or kb.undefined:
        return UNDEFINED
    fa, fb = ka.fraction, kb.fraction
    if fa is None or fb is None:
        return _fallback(op, ka, kb)
    if _terms(fa) * _terms(fb) > s.sympy_rational_max_cost:
        return _fallback(op, ka, kb)
    if max(_degree(fa.numer), _degree(fa.denom)) + max(_degree(fb.numer), _degree(fb.denom)) > s.sympy_max_power:
        return _fallback(op, ka, kb)
    guards = ka.guards | kb.guards
    if op == '+':
        f = fa + fb
    elif op == '-':
        f = fa - fb
    elif op == '*':
        f = fa * fb
    else:
        if fb == 0:
            return UNDEFINED
        guards = guards | division_guards(fb.numer, s)
        f = fa / fb
    k = from_fraction(f, guards)
    if _terms(f) > s.sympy_rational_max_nodes:
        k.fraction = None
    return k


def key(x, s):
    if x.kind != SEMANTIC:
        return None
    k = x.cache.get('key')
    if k is not None:
        return k
    stack = [x]
    while stack:
        n = stack[-1]
        if 'key' in n.cache:
            stack.pop()
            continue
        if n.op is None and not n.children:
            n.cache['key'] = from_fraction(_GENERATORS[n.name] + 0)
            stack.pop()
            continue
        missing = [c for c in n.children if 'key' not in c.cache]
        if missing:
            stack.extend(missing)
            continue
        a, b = n.children
        n.cache['key'] = combine(n.op, a.cache['key'], b.cache['key'], s)
        stack.pop()
    return x.cache['key']


def terms_key(terms):
    f = _FIELD(0)
    for variable, power, sign in terms:
        f = f + sign * _GENERATORS[variable] ** power
    return from_fraction(f)


def label(k):
    if k is None:
        return ''
    if k.fraction is not None:
        text = sympy.sstr(k.fraction.as_expr())
        return text if not k.guards else text + '  [' + ', '.join(sorted(k.guards)) + ' != 0]'
    return k.text
