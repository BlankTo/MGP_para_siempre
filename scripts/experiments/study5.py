import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import configurations, main

STUDY = 'study5'
SEED_STREAM = 'study1'
TARGETS = config.TARGETS
CONFIGURATIONS = configurations(config.STRATEGIES, config.INTERNAL_MERGE, [(n, r) for n in config.SIZES for r in config.RATIOS],
                                config.ESEL, config.ESUR)
CONDITIONS = {'normal': {}, 'random_ic': dict(fitness_probability=0.0), 'pure_noise': dict(labels='pure_noise'),
              'inverted': dict(feedback='inverted'), 'inverted_all': dict(feedback='inverted_all')}
COMPARE = True
REPETITIONS = 10

if __name__ == '__main__':
    main(__import__(__name__))
