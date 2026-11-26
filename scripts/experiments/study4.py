import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study4'
SEED_STREAM = 'study4'
TARGETS = config.TARGETS
CONFIGURATIONS = configurations(config.STRATEGIES, config.INTERNAL_MERGE, [(128, '1:1'), (256, '1:1')], config.ESEL, config.ESUR)
CONDITIONS = {'0': dict(noise_level=0.0), '0.01': dict(noise_level=0.01), '0.1': dict(noise_level=0.1), '1': dict(noise_level=1.0),
              '10': dict(noise_level=10.0), 'pure_noise': dict(labels='pure_noise')}
COMPARE = True
REPETITIONS = 100

if __name__ == '__main__':
    main(__import__(__name__))
