import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.analysis import cli, groups, style

INPUT = None
OUTPUT = None
WHERE = {}
GROUP_TARGET = config.GROUP_TARGET
FINAL_ARCHIVE_MAX_SIZE = config.FINAL_ARCHIVE_MAX_SIZE


def main():
    args = cli.arguments('res_group_n_cols', globals(), ('study2',), ('GROUP_TARGET', 'FINAL_ARCHIVE_MAX_SIZE'))
    path = args.paths['study2']
    o = args.option
    final = o['FINAL_ARCHIVE_MAX_SIZE']
    growth = groups.group_growth(path, o['GROUP_TARGET'], args.filters, final=final)
    name = f"res_group_n_cols_{o['GROUP_TARGET']}" + ('' if final is None else f'_final{final}')
    style.growth_figure(growth, cli.output(args, name, path), final is not None)


if __name__ == '__main__':
    main()
