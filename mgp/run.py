from mgp.dataset import make_dataset
from mgp.derivation import Derivation
from mgp.results import Observer, results
from mgp.seeds import derivation_seeds
from mgp.workspace import initial_workspace


def prepare(s, target, d, r):
    seeds = derivation_seeds(s, target, d, r)
    ds = make_dataset(target, s, seeds)
    ws = initial_workspace(s.n0, s.ratio, ds.x, s.operators, seeds['workspace'])
    return seeds, ds, ws


def new_derivation(s, target, d, r, save_evaluated=False):
    seeds, ds, ws = prepare(s, target, d, r)
    obs = Observer(s, ds, target, save_evaluated)
    return Derivation(s, ds, seeds['derivation'], ws, obs), obs


def one_derivation(s, target, d, r, save_evaluated=False):
    der, obs = new_derivation(s, target, d, r, save_evaluated)
    der.run()
    return der, results(der, target, obs)
