import random

from mgp.objects import Operator, Semantic


def counts(n0, ratio):
    a, b = map(int, ratio.split(':'))
    n_op = n0 * a // (a + b)
    return n_op, n0 - n_op


def initial_workspace(n0, ratio, x, operators, workspace_seed):
    n_op, n_var = counts(n0, ratio)
    g = random.Random(workspace_seed)
    names = list(x)
    workspace = [Semantic.atom(name, x[name]) for name in (g.choice(names) for _ in range(n_var))]
    workspace += [Operator.atom(g.choice(operators)) for _ in range(n_op)]
    g.shuffle(workspace)
    return workspace
