import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study3'
SEED_STREAM = 'study3'
TARGETS = config.TARGETS
CONFIGURATIONS = configurations(config.STRATEGIES, config.INTERNAL_MERGE, [(128, '1:1'), (256, '1:1')], (0.5,), (0.5,))
DATASETS = 50
REPETITIONS = 60

if __name__ == '__main__':
    main(__import__(__name__))
