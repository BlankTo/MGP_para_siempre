from dataclasses import dataclass

import numpy as np

from mgp.problems import PROBLEMS


@dataclass
class Dataset:
    x: dict
    y: np.ndarray
    y_clean: np.ndarray
    x_test: dict
    y_test: np.ndarray


def read_only(values):
    values = np.array(values, dtype=float)
    values.setflags(write=False)
    return values


def points(n, domain, variables, generator):
    lo, hi = domain
    values = {}
    for name in variables:
        u = (generator.permutation(n) + generator.random(n)) / n
        values[name] = read_only(lo + (hi - lo) * u)
    return values


def rms(values):
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite ** 2))) if finite.size else 0.0


def make_dataset(target, s, seeds):
    problem = PROBLEMS[target]
    x = points(s.sample_count, problem.domain, problem.variables, np.random.default_rng(seeds['dataset']))
    y_clean = read_only(problem.evaluate(x))
    finite = np.isfinite(y_clean)
    z = np.random.default_rng(seeds['noise']).standard_normal(int(finite.sum()))
    y = np.array(y_clean)
    if s.labels == 'target':
        y[finite] = y_clean[finite] + s.noise_level * rms(y_clean) * z
    else:
        y[finite] = rms(y_clean) * z
    if s.train_points is not None:
        n = s.train_points
        x = {name: read_only(v[:n]) for name, v in x.items()}
        y, y_clean = y[:n], y_clean[:n]
    x_test = points(s.test_sample_count, problem.domain, problem.variables, np.random.default_rng(seeds['test']))
    return Dataset(x, read_only(y), read_only(y_clean), x_test, read_only(problem.evaluate(x_test)))
