from dataclasses import dataclass, fields, replace

import config

STRATEGIES = ('standard', 'revisit_ic', 'constructive')
KINDS = ('incomplete', 'operator', 'semantic')


@dataclass(frozen=True)
class Settings:
    strategy: str = 'standard'
    p_im: float = 0.0
    esel: float = 0.0
    esur: float = 0.0
    n0: int = 64
    ratio: str = '1:1'
    merge_limit: int = config.MERGE_LIMIT
    time_limit_seconds: float = config.TIME_LIMIT_SECONDS
    memory_mb: int = config.MEMORY_MB
    master_seed: int = config.MASTER_SEED
    seed_stream: str = config.SEED_STREAM
    test_stream: str = config.TEST_STREAM
    sample_count: int = config.SAMPLE_COUNT
    train_points: int = config.TRAIN_POINTS
    test_sample_count: int = config.TEST_SAMPLE_COUNT
    labels: str = config.LABELS
    noise_level: float = config.NOISE_LEVEL
    feedback: str = config.FEEDBACK
    perfect_fit_tolerance: float = config.PERFECT_FIT_TOLERANCE
    operators: tuple = config.OPERATORS
    sure_im: bool = config.SURE_IM
    elite_incomplete: bool = config.ELITE_INCOMPLETE
    esel_over_em: bool = config.ESEL_OVER_EM
    esel_over_im: bool = config.ESEL_OVER_IM
    em_rand_order: bool = config.EM_RAND_ORDER
    im_rand_order: bool = config.IM_RAND_ORDER
    esur_in_im: bool = config.ESUR_IN_IM
    im_dead_branches: bool = config.IM_DEAD_BRANCHES
    im_terminate_on_one: bool = config.IM_TERMINATE_ON_ONE
    complete_into_hole: bool = config.COMPLETE_INTO_HOLE
    constructive_merges: tuple = config.CONSTRUCTIVE_MERGES
    revisit_ic_variants: int = config.REVISIT_IC_VARIANTS
    revisit_ic_pairs: int = config.REVISIT_IC_PAIRS
    fitness_probability: float = config.FITNESS_PROBABILITY
    single_archive_max_size: int = config.SINGLE_ARCHIVE_MAX_SIZE
    archive_atoms: bool = config.ARCHIVE_ATOMS
    archive_constants: bool = config.ARCHIVE_CONSTANTS
    bb_alpha: float = config.BB_ALPHA
    bb_decay: float = config.BB_DECAY
    fbb_alpha: float = config.FBB_ALPHA
    fbb_decay: float = config.FBB_DECAY
    sympy_rational_max_nodes: int = config.SYMPY_RATIONAL_MAX_NODES
    sympy_rational_max_cost: int = config.SYMPY_RATIONAL_MAX_COST
    sympy_max_power: int = config.SYMPY_MAX_POWER
    sympy_guard_max_degree: int = config.SYMPY_GUARD_MAX_DEGREE
    sympy_guard_max_terms: int = config.SYMPY_GUARD_MAX_TERMS
    save_entries: bool = config.SAVE_ENTRIES
    save_evaluated: bool = config.SAVE_EVALUATED

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f'unknown strategy {self.strategy}')
        if self.labels not in ('target', 'pure_noise'):
            raise ValueError(f'unknown LABELS {self.labels}')
        if self.feedback not in ('normal', 'inverted', 'inverted_all'):
            raise ValueError(f'unknown FEEDBACK {self.feedback}')
        for name in ('p_im', 'esel', 'esur', 'fitness_probability'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be between 0 and 1')
        pairs = set()
        for item in self.constructive_merges:
            a, b = item.split('+')
            if a not in KINDS or b not in KINDS:
                raise ValueError(f'unknown Constructive pair {item}')
            pairs.add(frozenset((a, b)))
        object.__setattr__(self, 'allowed_pairs', frozenset(pairs))

    def updated(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}
