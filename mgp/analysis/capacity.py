import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import config
from mgp.analysis import data as V
from mgp.analysis.stats import STRATS, measures, present

GOALS = ('component', 'cooccurrence', 'composite')
STATIC = {'ba': ('BA', 'max'), 'bb': ('BBA', 'sum'), 'fb': ('FBBA', 'sum')}
TITLES = {'BA': 'BA', 'BBA': 'BBA', 'FBBA': 'FBBA'}
ONE = np.uint64(1)


def ks(capacity_k):
    k = tuple(capacity_k)
    return k + (2 * k[-1],)


def ksn(capacity_k):
    return ks(capacity_k) + (None,)


def load(blob):
    with np.load(io.BytesIO(blob)) as z:
        out = {}
        for label, _ in STATIC.values():
            out[label] = (z[label + '_h'], z[label + '_s'], z[label + '_b'])
        return out


def bits_mask(bits):
    b = np.asarray(bits)
    b = b[b >= 0]
    if not b.size:
        return np.uint64(0)
    return np.bitwise_or.reduce(np.left_shift(ONE, b.astype(np.uint64)))


def cover(target, masks):
    v = measures(target, np.asarray(masks, dtype=np.uint64))
    return {g: 100.0 * float(np.nanmean(np.asarray(v[g], dtype=float))) for g in GOALS}


def top(scores, K):
    entries = np.arange(len(scores))
    ranked = entries[np.lexsort((entries, -scores.astype(float)))]
    return np.sort(ranked if K is None else ranked[:K])


def group_archive(plist, K, how, bitu, U):
    idx = np.concatenate([p[0] for p in plist])
    sc = np.concatenate([p[1] for p in plist]).astype(float)
    first = np.full(U, np.iinfo(np.int64).max)
    np.minimum.at(first, idx, np.arange(len(idx)))
    if how == 'max':
        val = np.full(U, -np.inf)
        np.maximum.at(val, idx, sc)
    else:
        val = np.zeros(U)
        np.add.at(val, idx, sc)
    present_ = np.flatnonzero(first < np.iinfo(np.int64).max)
    sel = present_[np.lexsort((first[present_], -val[present_]))]
    return bits_mask(bitu[sel if K is None else sel[:K]])


def identities(ders, label):
    uniq, inv = np.unique(np.concatenate([d[label][0] for d in ders]), return_inverse=True)
    bitu = np.full(len(uniq), -1, np.int16)
    bitu[inv] = np.concatenate([d[label][2] for d in ders])
    starts = np.cumsum([0] + [len(d[label][0]) for d in ders])
    return inv, starts, bitu, len(uniq)


def process(job):
    target, blobs, capacity_k = job
    KSN = ksn(capacity_k)
    ders = [load(b) for b in blobs]
    n = len(ders)
    res = {p: {} for p in ('one', 'union', 'dinf')}
    for label, how in STATIC.values():
        inv, starts, bitu, U = identities(ders, label)
        perK = [[None] * n for _ in KSN]
        for j, d in enumerate(ders):
            uj = inv[starts[j]:starts[j + 1]]
            scores = d[label][1]
            for ki, K in enumerate(KSN):
                lst = top(scores, K)
                perK[ki][j] = (uj[lst], scores[lst])
        for ki, K in enumerate(KSN):
            kk = 'inf' if K is None else str(K)
            res['one'].setdefault(label, {})[kk] = cover(target, [bits_mask(bitu[p[0]]) for p in perK[ki]])
            res['union'].setdefault(label, {})[kk] = cover(target, [bits_mask(bitu[np.unique(np.concatenate([p[0] for p in perK[ki]]))])])
            res['dinf'].setdefault(label, {})[kk] = cover(target, [group_archive(perK[-1], K, how, bitu, U)])
    return res


def prefix(ders, K, ns, archives, order=None):
    if order is not None:
        ders = [ders[i] for i in order]
    out = {}
    for a in archives:
        label, how = STATIC[a]
        inv, starts, bitu, U = identities(ders, label)
        plist = [(inv[starts[j]:starts[j + 1]], d[label][1]) for j, d in enumerate(ders)]
        out[a] = [group_archive(plist[:n], K, how, bitu, U) for n in ns]
    return out


def _job(args):
    path, target, cid, pool, capacity_k = args
    return (cid, pool), process((target, V.entries_blobs(path, cid, pool), capacity_k))


def _prefix_job(args):
    path, cid, pool, K, ns, archives, orders = args
    ders = [load(b) for b in V.entries_blobs(path, cid, pool)]
    if orders is None:
        return (cid, pool), prefix(ders, K, ns, archives)
    return (cid, pool), [prefix(ders, K, ns, archives, order) for order in orders]


def complete_groups(path, target, pools=None, keep=None):
    size = int(V.meta(path)['group_size'])
    return [(cid, pool) for cid, pool, n in V.entries_groups(path, target, pools) if n == size and (keep is None or cid in keep)]


def run_jobs(path, label, fn, jobs, workers=None):
    out = {}
    step = max(1, len(jobs) // 20)
    with ProcessPoolExecutor(max_workers=workers or config.WORKERS) as ex:
        for i, (k, res) in enumerate(ex.map(fn, jobs), 1):
            out[k] = res
            if i % step == 0 or i == len(jobs):
                V.log(Path(path).stem, label, done=f'{i}/{len(jobs)}')
    return out


def prefix_masks(path, target, K, ns, archives, keep=None, orders=None, workers=None):
    k = f'prefix_{target}_{K}_' + hashlib.sha256(repr((tuple(ns), tuple(archives), keep and sorted(keep), orders)).encode()).hexdigest()[:10]

    def build():
        jobs = [(str(path), cid, pool, K, tuple(ns), tuple(archives), orders) for cid, pool in complete_groups(path, target, None, keep)]
        if not jobs:
            raise ValueError(f'no complete {target} groups with archive entries')
        return run_jobs(path, f'final K={K}', _prefix_job, jobs, workers)
    return V.cached(k, path, build)


def aggregate(res, strategy_of, capacity_k):
    vals = {}
    KSN = ksn(capacity_k)
    for s in present(STRATS, [strategy_of[k[0]] for k in res]):
        keys = [k for k in res if strategy_of[k[0]] == s]
        for part in ('one', 'union', 'dinf'):
            for an in res[keys[0]][part]:
                for g in GOALS:
                    series = []
                    for K in KSN:
                        kk = 'inf' if K is None else str(K)
                        series.append(float(np.mean([res[k][part][an][kk][g] for k in keys])))
                    vals[f'{s}|{an}|{g}|{part}'] = series
        vals[f'{s}|groups'] = len(keys)
    vals['strategies'] = present(STRATS, [strategy_of[k[0]] for k in res])
    vals['ks'] = list(ks(capacity_k))
    return vals


def complete_pools(path, target):
    size = int(V.meta(path)['group_size'])
    return tuple(sorted({pool for _, pool, n in V.entries_groups(path, target) if n == size}))


def keep_cases(path, target, filters):
    if not filters:
        return None
    cases = V.cases(path)
    return set(V.where(cases[cases.target == target], filters).case_id)


def values(path, target, pools=None, filters=None, capacity_k=config.CAPACITY_K, workers=None):
    pools = complete_pools(path, target) if pools is None else tuple(pools)

    def build():
        cases = V.cases(path)
        keep = keep_cases(path, target, filters)
        jobs = [(str(path), target, cid, pool, tuple(capacity_k)) for cid, pool in complete_groups(path, target, pools, keep)]
        res = run_jobs(path, 'capacity', _job, jobs, workers)
        return aggregate(res, dict(zip(cases.case_id, cases.strategy)), capacity_k)
    k = (f'capacity_{target}_' + '-'.join(map(str, pools)) + '_' + hashlib.sha256(repr((tuple(capacity_k), sorted((filters or {}).items()))).encode())
         .hexdigest()[:6])
    return V.cached(k, path, build)


LABELS = {'union': "capacity $K$ of each derivation's archives (group archive unbounded)",
          'dinf': 'capacity $K$ of the group archive (derivation archives unbounded)'}


def panels(vals, part, base, columns):
    from mgp.analysis import style
    from mgp.analysis.stats import SN
    from mgp.analysis.style import GOALS as LINES, INK2, LW, MEW, MS, MS_OPEN, W, plt
    style.use('grid')
    k = vals['ks']
    strategies = vals['strategies']
    pos = [float(np.log2(x)) for x in k] + [np.log2(k[-1]) + 1.8]
    fig, axes = plt.subplots(len(strategies), len(columns), figsize=(W, 3.0), sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(strategies):
        for j, an in enumerate(columns):
            ax = axes[i, j]
            for g, _, c, ls, mk in LINES:
                v = np.asarray(vals[f'{s}|{an}|{g}|{part}'], dtype=float)
                ax.plot(pos[:-1], v[:-1], color=c, ls=ls, marker=mk, ms=MS, lw=LW)
                ax.plot(pos[-1], v[-1], color=c, marker=mk, ms=MS_OPEN, ls='none', mfc='white', mew=MEW)
            ax.axvline(np.log2(k[-1]) + 0.9, color=INK2, lw=0.5, ls=':')
            ticks = [x for x in (4, 64, 1024) if k[0] <= x <= k[-1]]
            ax.set_xticks([float(np.log2(x)) for x in ticks] + [pos[-1]], [str(x) if x < 1000 else f'{x // 1024}k' for x in ticks] + ['∞'])
            ax.minorticks_off()
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 50, 100])
            if i == 0:
                ax.set_title(TITLES.get(an, an), fontsize=8.5, fontweight='bold')
        axes[i, 0].set_ylabel(f'{SN[s]}\ncoverage (%)')
    fig.tight_layout(h_pad=0.4, w_pad=0.3, rect=(0, 0.03, 1, 1))
    fig.supxlabel(LABELS[part], y=0.0, va='bottom', fontsize=plt.rcParams['axes.labelsize'])
    style.goal_legend(fig, 0.995)
    style.save(fig, base)
