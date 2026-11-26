from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
OUTPUT = ROOT / 'output'
WORK = ROOT / 'work'

WORKERS = 8
MEMORY_MB = 2000
TIME_LIMIT_SECONDS = 1800
MERGE_LIMIT = 500

MASTER_SEED = 4201
SEED_STREAM = 'study1'
TEST_STREAM = 'confirmation'

TARGETS = ('g1', 'g2', 'nguyen_1', 'nguyen_2', 'nguyen_3', 'nguyen_4', 'nguyen_12')
SAMPLE_COUNT = 100
TRAIN_POINTS = None
TEST_SAMPLE_COUNT = 1000
DATASETS = 1
LABELS = 'target'
NOISE_LEVEL = 0.0
FEEDBACK = 'normal'
PERFECT_FIT_TOLERANCE = 1e-8

POOLS = 5
GROUP_SIZE = 1000

SIZES = (64, 256)
RATIOS = ('1:4', '1:2', '1:1', '2:1', '4:1')
OPERATORS = ('+', '-', '*', '/')

INTERNAL_MERGE = (0.0, 0.5)
ESEL = (0.0, 0.5)
ESUR = (0.0, 0.5)
SURE_IM = True
ELITE_INCOMPLETE = False
ESEL_OVER_EM = False
ESEL_OVER_IM = False
EM_RAND_ORDER = False
IM_RAND_ORDER = False
ESUR_IN_IM = False
IM_DEAD_BRANCHES = True
IM_TERMINATE_ON_ONE = True

STRATEGIES = ('standard', 'revisit_ic', 'constructive')
COMPLETE_INTO_HOLE = False
CONSTRUCTIVE_MERGES = ('incomplete+semantic', 'operator+semantic', 'operator+operator')
REVISIT_IC_VARIANTS = 4
REVISIT_IC_PAIRS = 16
FITNESS_PROBABILITY = 1.0

SINGLE_ARCHIVE_MAX_SIZE = None
ARCHIVE_ATOMS = False
ARCHIVE_CONSTANTS = False
BB_ALPHA = 0.25
BB_DECAY = 0.9
FBB_ALPHA = 0.25
FBB_DECAY = 0.9

SYMPY_RATIONAL_MAX_NODES = 600
SYMPY_RATIONAL_MAX_COST = 4096
SYMPY_MAX_POWER = 512
SYMPY_GUARD_MAX_DEGREE = 12
SYMPY_GUARD_MAX_TERMS = 30

SAVE_ENTRIES = False
SAVE_EVALUATED = False

REFERENCE = dict(strategy='standard', im=0.0, size=64, ratio='1:1', esel=0.0, esur=0.0)
GROUP_TARGET = 'nguyen_12'
TIME = 'search_and_archives'
CAPACITY_K = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
CAPACITY_POOLS = None
CAPACITY_COLUMNS = ('BA', 'BBA', 'FBBA')
FINAL_ARCHIVE_MAX_SIZE = None
NOVELTY_POOLS = (1,)
