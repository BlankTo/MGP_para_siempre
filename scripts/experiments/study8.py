import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import main

STUDY = 'study8'
SEED_STREAM = 'study8'
TARGETS = config.TARGETS
DESIGNS = ((128, 0.0, 0.0, 0.0), (128, 0.5, 0.0, 0.5), (256, 0.0, 0.5, 0.0), (256, 0.5, 0.5, 0.5))
CONFIGURATIONS = [dict(strategy=s, p_im=im, n0=n0, ratio='1:1', esel=e, esur=u) for s, (n0, im, e, u) in product(config.STRATEGIES, DESIGNS)]
CONDITIONS = {'20': dict(train_points=20), '50': dict(train_points=50), '100': dict(train_points=100)}
REPETITIONS = 100

if __name__ == '__main__':
    main(__import__(__name__))
