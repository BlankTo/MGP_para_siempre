import argparse
import warnings
from pathlib import Path

import config
from mgp.analysis.data import log, resolve


def arguments(visual, scope, inputs, options=()):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    p = argparse.ArgumentParser(description=f'{visual}: reads {", ".join(inputs)}')
    single = len(inputs) == 1
    for study in inputs:
        default = scope.get('INPUT') if single else scope.get('INPUTS', {}).get(study)
        p.add_argument('--input' if single else f'--{study}', dest=study, default=default)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    args.visual = visual
    args.paths = {study: resolve(study, getattr(args, study)) for study in inputs}
    args.filters = {k: list(v) for k, v in (scope.get('WHERE') or {}).items()}
    args.ref = dict(scope.get('REFERENCE') or config.REFERENCE)
    args.out = Path(args.out or scope.get('OUTPUT') or config.OUTPUT)
    args.option = {name: scope[name] for name in options}
    return args


def output(args, name, *paths):
    stems = [Path(p).stem for p in paths if p is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    return args.out / (name + '__' + '+'.join(stems))


def write_text(base, extension, content):
    path = Path(str(base) + extension)
    path.write_text(content, encoding='utf-8')
    log('write', path)
    return path


def thousands(n):
    return f'{int(n):,}'.replace(',', '{,}')
