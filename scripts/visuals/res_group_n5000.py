import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.analysis import cli, data, groups, style

INPUT = None
OUTPUT = None
WHERE = {}
GROUP_TARGET = config.GROUP_TARGET
FINAL_ARCHIVE_MAX_SIZE = config.FINAL_ARCHIVE_MAX_SIZE
PERMUTATIONS = 50


def main():
    args = cli.arguments('res_group_n5000_cols', globals(), ('study7',), ('GROUP_TARGET', 'FINAL_ARCHIVE_MAX_SIZE', 'PERMUTATIONS'))
    path = args.paths['study7']
    o = args.option
    final = o['FINAL_ARCHIVE_MAX_SIZE']
    growth = groups.coverage_growth7(data.where(groups.frame7(path), args.filters), o['GROUP_TARGET'], o['PERMUTATIONS'], final=final, path7=path)
    name = f"res_group_n5000_cols_{o['GROUP_TARGET']}" + ('' if final is None else f'_final{final}')
    style.growth_figure(growth, cli.output(args, name, path), final is not None)


if __name__ == '__main__':
    main()
