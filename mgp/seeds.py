import hashlib


def seed(master, target, purpose, index=0):
    text = f'mgp2|{master}|{target}|{purpose}|{index}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') % 2 ** 63


def derivation_seeds(s, target, d, r):
    m = s.master_seed
    return {'dataset': seed(m, target, 'inputs', d),
            'noise': seed(m, target, f'noise|{d}', r),
            'test': seed(m, target, 'test_' + s.test_stream, 0),
            'workspace': seed(m, target, f'{s.seed_stream}_{d}_workspace', r),
            'derivation': seed(m, target, f'{s.seed_stream}_{d}_derivation', r)}
