import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study7'
SEED_STREAM = 'study7'
TARGETS = ('g1', 'nguyen_12')
CONFIGURATIONS = configurations(config.STRATEGIES, (0.5,), [(256, '1:1'), (256, '2:1')], (0.5,), (0.5,))
POOLS = 10
GROUP_SIZE = 5000
SETTINGS = dict(save_entries=True)

if __name__ == '__main__':
    main(__import__(__name__))
