from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Problem:
    name: str
    formula: str
    variables: tuple
    domain: tuple
    terms: tuple

    def evaluate(self, x):
        y = 0.0
        for variable, power, sign in self.terms:
            y = y + sign * x[variable] ** power
        return y


def _polynomial(powers, variable='x1'):
    return tuple((variable, p, 1) for p in powers)


PROBLEMS = {p.name: p for p in (
    Problem('g1', 'x1 + x1^2', ('x1',), (-1.0, 1.0), _polynomial((1, 2))),
    Problem('g2', 'x1^2 + x2^2', ('x1', 'x2'), (0.0, 1.0), (('x1', 2, 1), ('x2', 2, 1))),
    Problem('nguyen_1', 'x1 + x1^2 + x1^3', ('x1',), (-1.0, 1.0), _polynomial(range(1, 4))),
    Problem('nguyen_2', 'x1 + x1^2 + x1^3 + x1^4', ('x1',), (-1.0, 1.0), _polynomial(range(1, 5))),
    Problem('nguyen_3', 'x1 + ... + x1^5', ('x1',), (-1.0, 1.0), _polynomial(range(1, 6))),
    Problem('nguyen_4', 'x1 + ... + x1^6', ('x1',), (-1.0, 1.0), _polynomial(range(1, 7))),
    Problem('nguyen_12', 'x1^4 - x1^3 + x2^2 - x2', ('x1', 'x2'), (0.0, 1.0), (('x1', 4, 1), ('x1', 3, -1), ('x2', 2, 1), ('x2', 1, -1))),
    Problem('nguyen_12_half', 'x1^4 - x1^3 + x2^2/2 - x2', ('x1', 'x2'), (0.0, 1.0), (('x1', 4, 1), ('x1', 3, -1), ('x2', 2, 0.5), ('x2', 1, -1))),
    Problem('g1_const', 'x1 + x1^2 + 1', ('x1',), (-1.0, 1.0), (('x1', 1, 1), ('x1', 2, 1), ('x1', 0, 1))),
)}


def building_block(problem, indices):
    terms = []
    for i in indices:
        variable, power, sign = problem.terms[i]
        terms.append((variable, power, sign if len(indices) > 1 else 1))
    return tuple(terms)


def catalog(problem):
    items = []
    n = len(problem.terms)
    for size in range(1, n + 1):
        for indices in combinations(range(n), size):
            identifier = sum(1 << i for i in indices)
            items.append((identifier, building_block(problem, indices)))
    return items


def lexical(problem):
    return frozenset(1 << i for i, (_, power, _) in enumerate(problem.terms) if power == 1)


def label(terms):
    out = ''
    for variable, power, sign in terms:
        if power == 0:
            text = f'{abs(sign):g}'
        else:
            text = variable if power == 1 else f'{variable}**{power}'
            if abs(sign) != 1:
                text = f'{abs(sign):g}*{text}'
        out += (' - ' if sign < 0 else ' + ') + text
    return out[3:] if out.startswith(' + ') else out.strip()
