import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'workspace'
SEED_STREAM = 'workspace'
TARGETS = ('g1',)
CONFIGURATIONS = configurations(('standard',), (0.0,), [(n, r) for n in (64, 128, 256) for r in config.RATIOS], (0.0,), (0.0,))
REPETITIONS = 1000
TRACE = True

if __name__ == '__main__':
    main(__import__(__name__))
