import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from mgp.analysis import capacity, cli

INPUT = None
OUTPUT = None
WHERE = {}
GROUP_TARGET = config.GROUP_TARGET
CAPACITY_K = config.CAPACITY_K
CAPACITY_POOLS = config.CAPACITY_POOLS
CAPACITY_COLUMNS = config.CAPACITY_COLUMNS
PART = 'union'
VISUAL = 'res_group_single_limited'


def main():
    args = cli.arguments(VISUAL, globals(), ('study2',), ('GROUP_TARGET', 'CAPACITY_K', 'CAPACITY_POOLS', 'CAPACITY_COLUMNS'))
    path = args.paths['study2']
    o = args.option
    pools = tuple(o['CAPACITY_POOLS']) if o['CAPACITY_POOLS'] is not None else capacity.complete_pools(path, o['GROUP_TARGET'])
    vals = capacity.values(path, o['GROUP_TARGET'], pools, args.filters, o['CAPACITY_K'])
    name = f"{VISUAL}_{o['GROUP_TARGET']}_pools{'-'.join(map(str, pools))}"
    capacity.panels(vals, PART, cli.output(args, name, path), o['CAPACITY_COLUMNS'])


if __name__ == '__main__':
    main()
