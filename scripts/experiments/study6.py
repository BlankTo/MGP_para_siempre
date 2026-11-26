import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study6'
SEED_STREAM = 'study6'
TARGETS = ('nguyen_12', 'nguyen_2')
SIZES_RATIOS = [(n, r) for n in (64, 256) for r in config.RATIOS] + [(128, r) for r in ('1:2', '1:1', '2:1')]
CONFIGURATIONS = configurations(config.STRATEGIES, config.INTERNAL_MERGE, SIZES_RATIOS, config.ESEL, config.ESUR)
REPETITIONS = 300
WORKERS = 1

if __name__ == '__main__':
    main(__import__(__name__))
