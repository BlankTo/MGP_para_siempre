import math

import numpy as np

from mgp.objects import SEMANTIC


def compute(op, a, b):
    undefined = np.isnan(a) | np.isnan(b)
    failed = np.isinf(a) | np.isinf(b)
    if op == '/':
        undefined = undefined | (b == 0)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore', under='ignore'):
        if op == '+':
            r = a + b
        elif op == '-':
            r = a - b
        elif op == '*':
            r = a * b
        elif op == '/':
            r = a / b
        else:
            raise ValueError(f'unknown operator {op}')
    failed = failed | (~np.isfinite(r) & ~undefined)
    if op in ('*', '/'):
        zeros = r == 0
        if zeros.any():
            failed = failed | (zeros & np.isfinite(a) & (a != 0) & np.isfinite(b) & (b != 0))
    r = np.where(failed, np.inf, np.where(undefined, np.nan, r))
    r.setflags(write=False)
    return r


def rmse(values, target):
    if values.shape != target.shape or values.size == 0:
        return math.inf
    if np.any(np.isinf(values)) or np.any(np.isinf(target)):
        return math.inf
    if not np.array_equal(np.isnan(values), np.isnan(target)):
        return math.inf
    finite = np.isfinite(target)
    if not np.any(finite):
        return math.inf
    if not np.all(finite):
        values, target = values[finite], target[finite]
    with np.errstate(over='ignore', invalid='ignore'):
        errors = np.abs(values - target)
    if not np.all(np.isfinite(errors)):
        scale = max(float(np.max(np.abs(values))), float(np.max(np.abs(target))))
        errors = values / scale - target / scale
        with np.errstate(over='ignore'):
            return float(scale * np.sqrt(np.mean(errors ** 2)))
    scale = float(np.max(errors))
    if scale == 0:
        return 0.0
    return float(scale * np.sqrt(np.mean((errors / scale) ** 2)))


class Evaluator:
    def __init__(self, y, feedback):
        self.y = y
        self.feedback = feedback
        finite = y[np.isfinite(y)]
        self.rms = rmse(np.zeros_like(finite), finite) or 1.0

    def error(self, x):
        if x.kind != SEMANTIC:
            return math.inf
        e = x.cache.get('error')
        if e is None:
            e = x.cache['error'] = rmse(x.values, self.y)
        return e

    def guide_error(self, x):
        e = self.error(x)
        return e if self.feedback == 'normal' else -e

    def best_error(self, x):
        e = self.error(x)
        return -e if self.feedback == 'inverted_all' else e

    def quality(self, x):
        e = self.error(x)
        if self.feedback == 'normal':
            return 0.0 if math.isinf(e) else 1.0 / (1.0 + e / self.rms)
        if e == 0:
            return 0.0
        if math.isinf(e):
            return 1.0
        return 1.0 / (1.0 + self.rms / e)
