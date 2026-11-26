import hashlib
import json
import pickle
import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import config

FACTORS = ('strategy', 'im', 'size', 'ratio', 'esel', 'esur')
ARCHIVES = ('BA', 'BBA', 'FBBA')
MASKS = {a: f'{a}_mask' for a in ARCHIVES}
LEVEL_ORDER = {'strategy': ['standard', 'revisit_ic', 'constructive'], 'ratio': ['1:4', '1:2', '1:1', '2:1', '4:1'],
               'target': ['g1', 'nguyen_1', 'nguyen_2', 'nguyen_3', 'nguyen_4', 'g2', 'nguyen_12']}
FIELDS = ('built', 'numerical', 'symbolic', 'train_error', 'test_error', 'clean_error', 'merges', 'stop', 'n_im', 'n_em', 'em_fallback', 'im_fallback',
          'evaluations', 'cpu_total', 'time_total', 'time_search', 'time_archives', 'time_observation') + tuple(f'{a}_{x}' for a in ARCHIVES for x in ('entries', 'mask'))


def log(*parts, **values):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *parts, *(f'{k}={v}' for k, v in values.items()), flush=True)


def connect(path):
    return sqlite3.connect(f'file:{Path(path).as_posix()}?mode=ro', uri=True, timeout=120)


def meta(path):
    con = connect(path)
    out = {k: json.loads(v) for k, v in con.execute('SELECT key, value FROM meta')}
    con.close()
    return out


def resolve(study, name=None):
    if name is None:
        path = config.RUNS / f'{study}.sqlite'
        if not path.exists():
            raise FileNotFoundError(f'no {study} database in {config.RUNS}')
        return path
    p = Path(name)
    for candidate in (p, config.RUNS / name, config.RUNS / f'{name}.sqlite'):
        if candidate.suffix == '.sqlite' and candidate.exists():
            return candidate
    raise FileNotFoundError(f'no database {name}')


def stamp(path):
    path = Path(path)
    return max(p.stat().st_mtime for p in (path, Path(str(path) + '-wal')) if p.exists())


def cached(key, path, build):
    folder = config.WORK / 'cache'
    folder.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(f'{Path(path).resolve()}|{key}'.encode()).hexdigest()[:12]
    target = folder / f'{Path(path).stem}__{tag}.pkl'
    if target.exists() and target.stat().st_mtime >= stamp(path):
        with open(target, 'rb') as fh:
            return pickle.load(fh)
    value = build()
    with open(target, 'wb') as fh:
        pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return value


def where(frame, filters):
    if not filters:
        return frame
    m = np.ones(len(frame), dtype=bool)
    for k, values in filters.items():
        if k not in frame.columns:
            raise KeyError(f'cannot filter on {k}: columns are {list(frame.columns)}')
        m &= frame[k].isin(list(values)).to_numpy()
    return frame[m].reset_index(drop=True)


def levels(frame, k):
    present = list(pd.unique(frame[k]))
    order = LEVEL_ORDER.get(k)
    if order:
        return [v for v in order if v in present] + sorted(v for v in present if v not in order)
    return sorted(present)


def cases(path):
    con = connect(path)
    frame = pd.read_sql('SELECT case_id, target, strategy, p_im AS im, n0 AS size, ratio, esel, esur, d, condition FROM cases', con)
    con.close()
    frame['config_id'] = [f'{s}|{i:g}|{n}|{r}|{e:g}|{u:g}' for s, i, n, r, e, u in frame[list(FACTORS)].itertuples(index=False)]
    return frame


def derivations(path, target=None, fields=FIELDS, extra=()):
    def build():
        con = connect(path)
        query = "SELECT d.case_id, d.pool, d.r, d.results FROM derivations d JOIN cases c USING(case_id) WHERE d.status='ok'"
        query += ' AND c.target=?' if target else ''
        names = tuple(fields) + tuple(extra)
        columns = {f: [] for f in names}
        ids, pools, reps = [], [], []
        total = con.execute(f'SELECT COUNT(*) FROM ({query})', (target,) if target else ()).fetchone()[0]
        for k, (cid, pool, r, text) in enumerate(con.execute(query, (target,) if target else ()), 1):
            res = json.loads(text)
            ids.append(cid)
            pools.append(pool)
            reps.append(r)
            for f in names:
                columns[f].append(res.get(f))
            if k % 200000 == 0:
                log(Path(path).stem, 'load', done=f'{k}/{total}')
        con.close()
        frame = pd.DataFrame({'case_id': ids, 'pool': pools, 'rep': reps})
        for f in names:
            if f.endswith('_mask'):
                frame[f] = np.array([0 if v is None else v for v in columns[f]], dtype=np.uint64)
            else:
                frame[f] = columns[f]
        return frame.merge(cases(path), on='case_id', how='left')
    tag = hashlib.sha256(repr((target, tuple(fields), tuple(extra))).encode()).hexdigest()[:10]
    return cached(f'derivations_{tag}', path, build)


def entries_blobs(path, case_id, pool):
    con = connect(path)
    out = [b for (b,) in con.execute("SELECT entries FROM derivations WHERE case_id=? AND pool=? AND status='ok' AND entries IS NOT NULL ORDER BY r",
                                     (case_id, pool))]
    con.close()
    return out


def entries_groups(path, target, pools=None):
    con = connect(path)
    extra = '' if pools is None else f" AND d.pool IN ({','.join('?' * len(pools))})"
    out = con.execute("SELECT d.case_id, d.pool, COUNT(*) FROM derivations d JOIN cases c USING(case_id) "
                      f"WHERE d.status='ok' AND d.entries IS NOT NULL AND c.target=?{extra} GROUP BY d.case_id, d.pool",
                      (target, *(pools or ()))).fetchall()
    con.close()
    return out


def evaluated(path, target, pools=None):
    con = connect(path)
    extra = '' if pools is None else f" AND d.pool IN ({','.join('?' * len(pools))})"
    rows = con.execute("SELECT d.case_id, d.pool, d.r, d.evaluated FROM derivations d JOIN cases c USING(case_id) "
                       f"WHERE d.status='ok' AND d.evaluated IS NOT NULL AND c.target=?{extra} ORDER BY d.case_id, d.pool, d.r",
                       (target, *(pools or ()))).fetchall()
    con.close()
    return [(cid, pool, r, np.frombuffer(zlib.decompress(blob), dtype=np.int64)) for cid, pool, r, blob in rows]


def conditions(path):
    frame = derivations(path, extra=('comparison',))
    out = {}
    group = ['target', 'd', *FACTORS, 'rep']
    for row in frame.itertuples(index=False):
        k = tuple(getattr(row, g) for g in group)
        item = out.get(k)
        if item is None:
            item = out[k] = {**dict(zip(group, k)), 'case_id': row.case_id, 'res': {}}
        res = {f: getattr(row, f) for f in FIELDS}
        res.update(row.comparison or {'identical': 1, 'jaccard': 1.0, 'first_divergence': None})
        item['res'][row.condition] = res
    return list(out.values())


def workspace(path):
    def build():
        con = connect(path)
        rows = con.execute("SELECT c.n0, c.ratio, d.trace FROM derivations d JOIN cases c USING(case_id) "
                           "WHERE d.status='ok' AND d.trace IS NOT NULL").fetchall()
        con.close()
        total, count = {}, {}
        for n0, ratio, blob in rows:
            steps = np.frombuffer(zlib.decompress(blob), dtype=np.int16).reshape(-1, 3).astype(float)
            if len(steps) < n0:
                steps = np.vstack([steps, np.repeat(steps[-1:], n0 - len(steps), axis=0)])
            k = f'{n0}|{ratio}'
            total[k] = total.get(k, 0) + steps[:n0]
            count[k] = count.get(k, 0) + 1
        return {k: total[k] / count[k] for k in total}, count
    return cached('workspace', path, build)
