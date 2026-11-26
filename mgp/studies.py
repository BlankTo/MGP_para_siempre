import hashlib
import json
import multiprocessing as mp
import platform
import sqlite3
import sys
import time
import traceback
import zlib
from itertools import product
from pathlib import Path

import numpy as np
import sympy

import config
from mgp.comparison import Recorder, compare
from mgp.objects import INCOMPLETE, OPERATOR, SEMANTIC
from mgp.results import results
from mgp.run import new_derivation
from mgp.settings import Settings

SCHEMA = '''
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS cases (case_id INTEGER PRIMARY KEY, target TEXT, strategy TEXT, p_im REAL, n0 INTEGER, ratio TEXT, esel REAL, esur REAL,
                                  d INTEGER, condition TEXT, settings TEXT);
CREATE TABLE IF NOT EXISTS derivations (case_id INTEGER, pool INTEGER, r INTEGER, status TEXT, results TEXT, entries BLOB, evaluated BLOB,
                                        trace BLOB, error TEXT, PRIMARY KEY (case_id, pool, r));
CREATE TABLE IF NOT EXISTS case_settings (case_id INTEGER PRIMARY KEY, settings TEXT);
'''
ROOT = Path(__file__).resolve().parents[1]
LIMITS = ('memory_mb', 'time_limit_seconds')


def configurations(strategies, im, sizes_ratios, esel, esur):
    out = []
    for s, p, (n0, ratio), e, u in product(strategies, im, sizes_ratios, esel, esur):
        out.append(dict(strategy=s, p_im=p, n0=n0, ratio=ratio, esel=e, esur=u))
    return out


def value(mod, name, default=None):
    return getattr(mod, name, getattr(config, name, default))


def cases(mod):
    out = []
    conditions = value(mod, 'CONDITIONS') or {'base': {}}
    for target in mod.TARGETS:
        for d in range(value(mod, 'DATASETS')):
            for conf in mod.CONFIGURATIONS:
                for name, extra in conditions.items():
                    settings = dict(seed_stream=mod.SEED_STREAM, **value(mod, 'SETTINGS', {}), **conf, **extra)
                    out.append(dict(target=target, d=d, condition=name, settings=settings, group=(target, d, tuple(sorted(conf.items())))))
    return out


def repetitions(mod):
    pools = getattr(mod, 'POOLS', None)
    if pools:
        return [(pool, pool * mod.GROUP_SIZE + i) for pool in range(1, pools + 1) for i in range(mod.GROUP_SIZE)]
    return [(0, r) for r in range(1, mod.REPETITIONS + 1)]


def composition(ws):
    counts = {OPERATOR: 0, SEMANTIC: 0, INCOMPLETE: 0}
    for x in ws:
        counts[x.kind] += 1
    return counts[OPERATOR], counts[SEMANTIC], counts[INCOMPLETE]


def task(arguments):
    items, pool, r, compare_conditions, evaluated_pools, trace = arguments
    rows, reference = [], None
    for case_id, target, d, settings in items:
        try:
            s = Settings(**settings)
            save = s.save_evaluated and pool in evaluated_pools
            der, obs = new_derivation(s, target, d, r, save_evaluated=save or compare_conditions)
            recorder = Recorder(der, compare=compare_conditions and reference is not None)
            steps = [composition(der.ws)] if trace else None
            for _ in der.steps():
                if compare_conditions:
                    recorder.step()
                if trace:
                    steps.append(composition(der.ws))
            res, entries, evaluated = results(der, target, obs)
            if compare_conditions:
                if reference is None:
                    reference = (recorder, obs.evaluated)
                else:
                    res['comparison'] = compare(reference[0], recorder, reference[1], obs.evaluated)
            blob = zlib.compress(np.array(steps, dtype=np.int16).tobytes()) if trace else None
            rows.append((case_id, pool, r, 'ok', json.dumps(res), entries, evaluated if save else None, blob, None))
        except Exception as e:
            rows.append((case_id, pool, r, 'error', None, None, None, None, f'{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}'))
    return rows


def open_db(path):
    con = sqlite3.connect(path, timeout=60)
    con.executescript(SCHEMA)
    return con


def register_cases(con, items):
    if con.execute('SELECT COUNT(*) FROM cases').fetchone()[0]:
        present = con.execute('SELECT case_id, target, d, condition, settings FROM cases ORDER BY case_id').fetchall()
        expected = [(i, c['target'], c['d'], c['condition'], json.dumps(c['settings'], sort_keys=True)) for i, c in enumerate(items)]
        if present != expected:
            raise RuntimeError('the database holds cases different from those of the study: use another file')
        return
    for i, c in enumerate(items):
        s = c['settings']
        con.execute('INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)', (i, c['target'], s['strategy'], s['p_im'], s['n0'], s['ratio'], s['esel'],
                                                                         s['esur'], c['d'], c['condition'], json.dumps(s, sort_keys=True)))
    con.commit()


def full_settings(settings):
    return json.dumps(Settings(**settings).as_dict(), sort_keys=True)


def without_limits(text):
    s = json.loads(text)
    for k in LIMITS:
        s.pop(k, None)
    return s


def register_settings(con, items):
    expected = [(i, full_settings(c['settings'])) for i, c in enumerate(items)]
    present = con.execute('SELECT case_id, settings FROM case_settings ORDER BY case_id').fetchall()
    if not present:
        con.executemany('INSERT INTO case_settings VALUES (?, ?)', expected)
        con.commit()
        return
    if [(i, without_limits(s)) for i, s in present] != [(i, without_limits(s)) for i, s in expected]:
        raise RuntimeError('the database was run with different settings (config.py changed?): use another file')


def code_hashes(mod):
    files = [ROOT / 'config.py'] + sorted((ROOT / 'mgp').glob('*.py'))
    if getattr(mod, '__file__', None):
        files.append(Path(mod.__file__).resolve())
    return {f.name if f.parent == ROOT else f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files}


def launch_record(mod):
    return {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'argv': sys.argv, 'python': sys.version.split()[0], 'numpy': np.__version__,
            'sympy': sympy.__version__, 'platform': platform.platform(), 'code': code_hashes(mod),
            'config': {k: getattr(config, k) for k in dir(config) if k.isupper()},
            'study': {k: getattr(mod, k) for k in dir(mod) if k.isupper()}}


def save_launches(con, launches):
    con.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', ('launches', json.dumps(launches, default=str)))
    con.commit()


def run(mod, max_repetitions=None, name=None, max_groups=None, folder=None):
    name = name or mod.STUDY
    folder = folder or config.RUNS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{name}.sqlite'
    con = open_db(path)
    items = cases(mod)
    register_cases(con, items)
    register_settings(con, items)
    meta = {'study': mod.STUDY, 'seed_stream': mod.SEED_STREAM, 'pools': getattr(mod, 'POOLS', None), 'group_size': getattr(mod, 'GROUP_SIZE', None),
            'repetitions': getattr(mod, 'REPETITIONS', None)}
    con.executemany('INSERT OR REPLACE INTO meta VALUES (?, ?)', [(k, json.dumps(v)) for k, v in meta.items()])
    row = con.execute("SELECT value FROM meta WHERE key='launches'").fetchone()
    launches = json.loads(row[0]) if row else []
    record = launch_record(mod)
    retried = [list(k) for k in con.execute("SELECT case_id, pool, r FROM derivations WHERE status='error' ORDER BY case_id, pool, r")]
    if retried:
        record['retried_errors'] = retried
    launches.append(record)
    save_launches(con, launches)
    done = set(con.execute("SELECT case_id, pool, r FROM derivations WHERE status='ok'"))
    groups = {}
    for i, c in enumerate(items):
        groups.setdefault(c['group'], []).append((i, c['target'], c['d'], c['settings']))
    if max_groups is not None:
        keys = list(groups)
        step = max(1, len(keys) // max_groups)
        groups = {k: groups[k] for k in keys[::step][:max_groups]}
    reps = repetitions(mod)
    if max_repetitions is not None:
        reps = reps[:max_repetitions]
    compare_conditions = bool(getattr(mod, 'COMPARE', False))
    evaluated_pools = tuple(getattr(mod, 'EVALUATED_POOLS', (0, 1)))
    trace = bool(getattr(mod, 'TRACE', False))
    tasks = [(group, pool, r, compare_conditions, evaluated_pools, trace) for group in groups.values() for pool, r in reps
             if not all((g[0], pool, r) in done for g in group)]
    total = sum(len(t[0]) for t in tasks)
    workers = value(mod, 'WORKERS')
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {name} start cases={len(items)} derivations={total} workers={workers} db={path}', flush=True)
    start, finished, last = time.time(), 0, 0.0
    context = mp.get_context('spawn')
    with context.Pool(workers) as pool:
        for rows in pool.imap_unordered(task, tasks, chunksize=1):
            con.executemany('INSERT OR REPLACE INTO derivations VALUES (?,?,?,?,?,?,?,?,?)', rows)
            finished += len(rows)
            now = time.time()
            if now - last > 30 or finished == total:
                con.commit()
                last = now
                elapsed = now - start
                eta = elapsed / finished * (total - finished) if finished else 0
                errors = con.execute("SELECT COUNT(*) FROM derivations WHERE status='error'").fetchone()[0]
                print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {name} progress done={finished}/{total} ({100 * finished / max(total, 1):.1f}%) '
                      f'elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m errors={errors}', flush=True)
    con.commit()
    launches[-1].update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), derivations=finished)
    save_launches(con, launches)
    con.close()
    return path


def main(mod):
    args = sys.argv[1:]
    if args and args[0] == 'trial':
        n = int(args[1]) if len(args) > 1 else 2
        g = int(args[2]) if len(args) > 2 else 8
        run(mod, max_repetitions=n, name=mod.STUDY + '_trial', max_groups=g)
    else:
        run(mod)
