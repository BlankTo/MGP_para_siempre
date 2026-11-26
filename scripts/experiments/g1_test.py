import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
import n12_test
from mgp.studies import run

STUDY = 'g1_test'
SEED_STREAM = 'g1_test'
TARGETS = ('g1',)
CONFIGURATIONS = n12_test.CONFIGURATIONS
REPETITIONS = 50000
FOLDER = config.RUNS / STUDY


def main():
    if sys.argv[1] == 'report':
        n12_test.report(FOLDER)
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
