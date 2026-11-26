import hashlib
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import run

VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
STUDIES = ('study1', 'study2', 'study4', 'study5', 'study6')


def main():
    study = sys.argv[1]
    trial = len(sys.argv) > 2 and sys.argv[2] == 'trial'
    if study not in STUDIES:
        raise SystemExit(f'{study}: elitism is not a factor of its grid (studies: {", ".join(STUDIES)})')
    mod = importlib.import_module(study)
    old = {(e, u) for e in config.ESEL for u in config.ESUR}
    rest = list(dict.fromkeys(tuple((k, v) for k, v in c.items() if k not in ('esel', 'esur')) for c in mod.CONFIGURATIONS))
    for r in rest:
        if {(c['esel'], c['esur']) for c in mod.CONFIGURATIONS if all(c[k] == v for k, v in r)} != old:
            raise SystemExit(f'{study}: configuration {dict(r)} does not have every e_sel x e_sur of config.py')
    mod.CONFIGURATIONS = [dict(r, esel=e, esur=u) for r in rest for e in VALUES for u in VALUES if (e, u) not in old]
    mod.ELITISM_VALUES = VALUES
    mod.ELITISM_SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    folder = config.RUNS / 'elitism'
    if trial:
        mod.WORKERS = 1
        run(mod, max_repetitions=2, name=mod.STUDY + '_trial', max_groups=4, folder=folder)
    else:
        run(mod, folder=folder)


if __name__ == '__main__':
    main()
