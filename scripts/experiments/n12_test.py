import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.results import target_key
from mgp.studies import run
from mgp.symbolic import label

STUDY = 'n12_test'
SEED_STREAM = 'n12_test'
TARGETS = ('nguyen_12',)
CONFIGURATIONS = [dict(strategy='revisit_ic', p_im=0.5, n0=128, ratio='1:1', esel=0.5, esur=0.5)]
REPETITIONS = 50000
FOLDER = config.RUNS / STUDY


def report(folder=FOLDER):
    for path in sorted(folder.glob('*.sqlite')):
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        target = con.execute('SELECT target FROM cases LIMIT 1').fetchone()[0]
        exact = label(target_key(target))
        n = errors = num = sym = up_to_guards = 0
        seconds, merges, bests = 0.0, 0, {}
        for status, res in con.execute('SELECT status, results FROM derivations'):
            n += 1
            if status != 'ok':
                errors += 1
                continue
            r = json.loads(res)
            seconds += r['time_total']
            merges += r['merges']
            num += r['numerical']
            sym += r['symbolic']
            if r['best'].split('  [')[0] == exact:
                up_to_guards += 1
                bests[r['best']] = bests.get(r['best'], 0) + 1
        ok = max(1, n - errors)
        print(f'{path.name}: target {target} = {exact}')
        print(f'  derivations {n:,} (errors {errors}), mean MERGEs {merges / ok:.0f}, mean time {1000 * seconds / ok:.0f} ms')
        print(f'  symbolic, conditions "!= 0" excluded: {up_to_guards}' + (f' (1 every {n / up_to_guards:,.0f})' if up_to_guards else ''))
        print(f'  symbolic, exact key (conditions included): {sym}; numerical: {num}')
        for best, count in sorted(bests.items(), key=lambda kv: -kv[1])[:8]:
            print(f'    {count:5d}  {best}')


def main():
    if sys.argv[1] == 'report':
        report()
        return
    mod = sys.modules[__name__]
    target = sys.argv[1]
    mod.TARGETS = (target,)
    if len(sys.argv) > 2 and sys.argv[2] == 'trial':
        mod.WORKERS = 1
        run(mod, max_repetitions=20, name=target + '_trial', folder=FOLDER)
    else:
        run(mod, name=target, folder=FOLDER)


if __name__ == '__main__':
    main()
