import hashlib
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.studies import run

VARIANTS = {
    'pim025': dict(select=lambda c: c['p_im'] > 0, p_im=(0.25,), settings={}),
    'sureim_off': dict(select=lambda c: c['p_im'] > 0, p_im=(0.25, 0.5), settings=dict(sure_im=False)),
    'constructive_no_opop': dict(select=lambda c: c['strategy'] == 'constructive', p_im=None,
                                 settings=dict(constructive_merges=('incomplete+semantic', 'operator+semantic'))),
    'constructive_no_opop_pim025': dict(select=lambda c: c['strategy'] == 'constructive' and c['p_im'] > 0, p_im=(0.25,),
                                        settings=dict(constructive_merges=('incomplete+semantic', 'operator+semantic'))),
    'constructive_no_opop_sureim_off': dict(select=lambda c: c['strategy'] == 'constructive' and c['p_im'] > 0, p_im=(0.25, 0.5),
                                            settings=dict(constructive_merges=('incomplete+semantic', 'operator+semantic'), sure_im=False)),
}


def main():
    variant, study = sys.argv[1], sys.argv[2]
    trial = len(sys.argv) > 3 and sys.argv[3] == 'trial'
    v = VARIANTS[variant]
    mod = importlib.import_module(study)
    templates = [c for c in mod.CONFIGURATIONS if v['select'](c)]
    if not templates:
        raise SystemExit(f'{study} has no configuration for {variant}')
    if v['p_im'] is None:
        mod.CONFIGURATIONS = templates
    else:
        mod.CONFIGURATIONS = [dict(c, p_im=p) for p in v['p_im'] for c in templates]
    mod.SETTINGS = dict(getattr(mod, 'SETTINGS', {}), **v['settings'])
    mod.VARIANT = variant
    mod.VARIANT_SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    folder = config.RUNS / variant
    if trial:
        mod.WORKERS = 1
        run(mod, max_repetitions=2, name=mod.STUDY + '_trial', max_groups=4, folder=folder)
    else:
        run(mod, folder=folder)


if __name__ == '__main__':
    main()
