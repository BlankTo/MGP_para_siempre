import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study2'
SEED_STREAM = 'study2'
TARGETS = ('nguyen_12', 'nguyen_2')
CONFIGURATIONS = configurations(config.STRATEGIES, config.INTERNAL_MERGE, [(n, r) for n in (64, 128, 256) for r in ('1:2', '1:1', '2:1')],
                                config.ESEL, config.ESUR)
POOLS = config.POOLS
GROUP_SIZE = config.GROUP_SIZE
SETTINGS = dict(save_entries=True, save_evaluated=True)
EVALUATED_POOLS = (1,)

if __name__ == '__main__':
    main(__import__(__name__))
