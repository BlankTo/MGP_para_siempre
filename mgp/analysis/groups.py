import math

import numpy as np

from mgp.analysis import data as V
from mgp.analysis.stats import ORDER, SN, STRATS, TN, measures, present

NS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000]
ARCHS = [('ba', 'BA_mask', 'BA'), ('bb', 'BBA_mask', 'BBA'), ('fb', 'FBBA_mask', 'FBBA')]
KEYS = list(V.FACTORS)
COVERAGE = ('component', 'cooccurrence', 'composite')


def group_size(path):
    return int(V.meta(path)['group_size'])


def measure(target):
    def meas(u):
        m = measures(target, np.asarray(u, dtype=np.uint64))
        return {g: m[g] for g in COVERAGE}
    return meas


def growth(masks_by_group, n_grid, meas):
    u = np.bitwise_or.accumulate(masks_by_group, axis=1)[:, [k - 1 for k in n_grid]]
    vals = meas(u.ravel())
    return {g: (100 * np.asarray(v, dtype=float).reshape(u.shape).mean(axis=0)).tolist() for g, v in vals.items()}


def bounded(masks, meas):
    u = np.asarray(masks, dtype=np.uint64)
    vals = meas(u.ravel())
    return {g: (100 * np.asarray(v, dtype=float).reshape(u.shape).mean(axis=0)).tolist() for g, v in vals.items()}


def frame(path, target, filters=None):
    size = group_size(path)
    R2 = V.where(V.derivations(path, target), filters)
    n = R2.groupby(['case_id', 'pool']).rep.transform('size')
    return R2[n == size].sort_values(['case_id', 'pool', 'rep']), size


def group_growth(path, target, filters=None, final=None):
    from mgp.analysis import capacity
    R2, size = frame(path, target, filters)
    meas = measure(target)
    ns = [n for n in NS if n <= size]
    if final is not None:
        pm = capacity.prefix_masks(path, target, final, ns, [a for a, _, _ in ARCHS], keep=sorted(set(R2.case_id)))
    res = {}
    strategies = present(STRATS, R2.strategy)
    for s in strategies:
        y = R2[R2.strategy == s]
        P = len(y) // size
        if not P:
            continue
        for k, col, an in ARCHS:
            if final is None:
                curve = growth(y[col].to_numpy(dtype=np.uint64).reshape(P, size), ns, meas)
            else:
                curve = bounded([pm[g][k] for g in sorted(set(zip(y.case_id, y.pool))) if g in pm], meas)
            for g, v in curve.items():
                res[f'{s}|{an}|{g}'] = v
            res[f'{s}|{an}|groups'] = P
    return {'n': ns, 'values': res, 'strategies': strategies, 'group_size': size}


def novelty(path, target, pools=None):
    nmax = group_size(path)
    strategy_of = dict(zip(V.cases(path).case_id, V.cases(path).strategy))
    by = {}
    for cid, pool, r, keys in V.evaluated(path, target, pools):
        by.setdefault((cid, pool), []).append(keys)
    curves, sizes = {}, {}
    for (cid, pool), v in by.items():
        if len(v) != nmax:
            continue
        d = np.concatenate(v)
        r = np.concatenate([np.full(len(x), k, np.int32) for k, x in enumerate(v)])
        o = np.lexsort((r, d))
        d, r = d[o], r[o]
        first = r[np.r_[True, d[1:] != d[:-1]]]
        s = strategy_of[cid]
        curves.setdefault(s, []).append(np.bincount(first, minlength=nmax))
        sizes.setdefault(s, []).append(np.array([len(x) for x in v]))
    n = np.arange(1, nmax + 1)
    stats = {}
    curves = {s: curves[s] for s in present(STRATS, curves)}
    for s in curves:
        new, size = np.stack(curves[s]).astype(float), np.stack(sizes[s]).astype(float)
        m = new.mean(axis=0)
        k = 9 if nmax > 10 else 0
        slope = np.polyfit(np.log10(n[k:]), np.log10(np.maximum(m[k:], 1e-9)), 1)[0]
        stats[s] = {'groups': len(new), 'first': float(m[0]), 'last100': float(m[-100:].mean()), 'evaluated_mean': float(size.mean()),
                    'distinct_total': float(new.sum(axis=1).mean()), 'decline_per_tenfold': float(100 * (1 - 10 ** slope))}
    return curves, stats


def seconds(frame, time):
    if time == 'search':
        return frame.time_search
    return frame.time_search + frame.time_archives


def config_times(path6, target, time):
    t6 = V.derivations(path6, target)
    t6 = t6.assign(seconds=seconds(t6, time))
    tm = t6.groupby(KEYS).seconds.mean()
    return {(s, float(im), int(size), ratio, float(e), float(u)): float(v) for (s, im, size, ratio, e, u), v in tm.items()}


def group_time(path, path6, target, filters=None, time='search_and_archives', final=None):
    from mgp.analysis import capacity
    R2, size = frame(path, target, filters)
    meas = measure(target)
    T6 = config_times(path6, target, time)
    NT = list(range(1, size + 1)) if final is None else sorted({int(round(x)) for x in np.logspace(0, np.log10(size), 40)})

    def at(c, g, n):
        return float(c[g][int(np.searchsorted(NT, min(n, size), side='right')) - 1])
    if final is not None:
        pm = capacity.prefix_masks(path, target, final, NT, ['bb'], keep=sorted(set(R2.case_id)))
    curves = []
    for cid, y in R2.groupby('case_id'):
        P = len(y) // size
        k = (y.strategy.iat[0], float(y.im.iat[0]), int(y['size'].iat[0]), y.ratio.iat[0], float(y.esel.iat[0]), float(y.esur.iat[0]))
        if k not in T6:
            continue
        if final is None:
            g = growth(y['BBA_mask'].to_numpy(dtype=np.uint64).reshape(P, size), NT, meas)
        else:
            g = bounded([pm[q]['bb'] for q in sorted(set(zip(y.case_id, y.pool))) if q in pm], meas)
        curves.append({'cfg': k, 't': max(T6[k], 1e-9), 'groups': P, **g})
    B = np.logspace(-3, 4, 85)
    strategies = present(STRATS, [c['cfg'][0] for c in curves])
    res = {'budgets_s': B.tolist(), 'configurations': len(curves), 'strategies': strategies}
    res['by_config'] = {f'{b:g}s': [{'cfg': list(c['cfg']), 'n': b / c['t'], **{g: at(c, g, b / c['t']) for g in COVERAGE}}
                                    for c in curves if b / c['t'] >= 1] for b in (1.0, 10.0)}
    for s in strategies:
        cs = [c for c in curves if c['cfg'][0] == s]
        stop = max(size * c['t'] for c in cs)
        for g in COVERAGE:
            best, arg = [], []
            for b in B:
                vals = []
                for c in cs:
                    n = b / c['t']
                    if n < 1:
                        continue
                    vals.append((at(c, g, n), c['cfg']))
                if not vals or b > stop:
                    best.append(None)
                    arg.append(None)
                else:
                    v, a = max(vals, key=lambda x: x[0])
                    best.append(v)
                    arg.append(list(a))
            res[f'{s}|{g}'] = best
            res[f'{s}|{g}|config'] = arg
        res[f'{s}|t_ms'] = [1000 * min(c['t'] for c in cs), 1000 * max(c['t'] for c in cs)]
    return res


def frame7(path):
    X = V.derivations(path)
    return X.sort_values(['target', 'strategy', 'case_id', 'pool', 'rep']).reset_index(drop=True)


def configs7(X):
    out = []
    cfgs = X[KEYS].drop_duplicates()
    for s in present(STRATS, cfgs.strategy):
        c = cfgs[cfgs.strategy == s]
        varying = [k for k in KEYS if k != 'strategy' and c[k].nunique() > 1]
        for row in c.sort_values(varying or KEYS).itertuples(index=False):
            v = dict(zip(KEYS, row))
            label = SN[s] + ''.join(f', {v[k]}' if k == 'ratio' else f', {k} {v[k]:g}' if k != 'size' else f', $N_0={v[k]}$' for k in varying)
            mask = np.ones(len(X), dtype=bool)
            for k in KEYS:
                mask &= (X[k] == v[k]).to_numpy()
            out.append((label, mask))
    return out


def recovery7(X):
    X = X.copy()
    X['train'] = X.train_error.astype(float).fillna(math.inf)
    X['test'] = X.test_error.astype(float).fillna(math.inf)
    X['sym'] = (X.symbolic == 1).astype(int)
    X['num'] = X.numerical
    out = []
    for t in present(ORDER, X.target):
        for label, mask in configs7(X[X.target == t]):
            y = X[X.target == t][mask]
            if not len(y):
                continue
            g = y.groupby('pool')
            best = y.loc[g.train.idxmin()]
            p = y.num.mean()
            out.append({'target': TN[t], 'strategy': label, 'groups': int(g.ngroups), **{k: 100 * float(y[k].mean()) for k in ('built', 'num', 'sym')},
                        **{f'groups_{k}': int(g[k].max().sum()) for k in ('built', 'num', 'sym')}, 'best_train': float(best.train.mean()),
                        'best_test': float(best.test.mean()), 'half_num': None if p == 0 else (1.0 if p >= 0.5 else math.log(2) / -math.log(1 - p))})
    return out


def coverage_growth7(X, target='nguyen_12', permutations=50, seed=20261105, final=None, path7=None):
    from mgp.analysis import capacity
    X = X[X.target == target].sort_values(['strategy', 'case_id', 'pool', 'rep']).reset_index(drop=True)
    meas = measure(target)
    rng = np.random.default_rng(seed)
    res = {}
    size = None
    strategies = []
    for s, mask in configs7(X):
        strategies.append(s)
        y = X[mask]
        size = int(y.groupby('pool').size().iloc[0])
        P = y.pool.nunique()
        perms = [rng.permutation(size) for _ in range(permutations)]
        ns = [n for n in NS if n <= size]
        if final is not None:
            orders = tuple(tuple(int(i) for i in p) for p in perms)
            pm = capacity.prefix_masks(path7, target, final, ns, [a for a, _, _ in ARCHS], keep=sorted(set(y.case_id)), orders=orders)
        for k, col, an in ARCHS:
            if final is None:
                m = y[col].to_numpy(dtype=np.uint64).reshape(P, size)
                seqs = np.concatenate([m[:, p] for p in perms], axis=0)
                curve = growth(seqs, ns, meas)
            else:
                curve = bounded([o[k] for q in sorted(set(zip(y.case_id, y.pool))) if q in pm for o in pm[q]], meas)
            for g, v in curve.items():
                res[f'{s}|{an}|{g}'] = v
            res[f'{s}|{an}|groups'] = P
    return {'n': [n for n in NS if size and n <= size], 'values': res, 'strategies': strategies, 'group_size': size}
