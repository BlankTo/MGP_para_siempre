import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import config
from mgp.analysis.data import log

SCRIPTS = (('res_ba', ('study1',)), ('res_group_recovery', ('study1',)), ('res_ratio_coverage', ('study1',)), ('res_datasets', ('study3',)),
           ('res_training', ('study8',)), ('res_labels', ('study5',)), ('res_noise_search', ('study4',)), ('res_timing', ('study6',)),
           ('res_group_n', ('study2',)), ('res_group_novelty', ('study2',)), ('res_group_time', ('study2', 'study6')),
           ('res_group_capacity_single', ('study2',)), ('res_group_capacity_final', ('study2',)), ('res_group_recovery_5000', ('study7',)),
           ('res_group_n5000', ('study7',)), ('res_workspace_grid', ('workspace',)))


def main():
    p = argparse.ArgumentParser(description='all visuals')
    p.add_argument('--runs', default=str(config.RUNS))
    p.add_argument('--suffix', default='', help='database names are <study><suffix>.sqlite')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    runs = Path(args.runs)
    failed, skipped = [], []
    started = time.perf_counter()
    for i, (script, inputs) in enumerate(SCRIPTS, 1):
        paths = {s: runs / f'{s}{args.suffix}.sqlite' for s in inputs}
        if not all(p.exists() for p in paths.values()):
            skipped.append(script)
            continue
        cmd = [sys.executable, str(HERE / f'{script}.py')]
        for s, path in paths.items():
            cmd += ['--input' if len(inputs) == 1 else f'--{s}', str(path)]
        if args.out:
            cmd += ['--out', args.out]
        log('visuals', 'run', script=script, step=f'{i}/{len(SCRIPTS)}')
        if subprocess.call(cmd) != 0:
            failed.append(script)
    log('visuals', 'end', failed=','.join(failed) or 'none', skipped=','.join(skipped) or 'none', seconds=f'{time.perf_counter() - started:.0f}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
