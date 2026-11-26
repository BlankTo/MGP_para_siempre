import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from matplotlib.lines import Line2D

from mgp.analysis import cli, data, style
from mgp.analysis.style import INK2, plt
from mgp.workspace import counts

INPUT = None
OUTPUT = None
OP, SEM, INC = '#6250d6', '#e34948', '#eda100'
SERIES = [('operators', OP, '-', 0), ('semantic objects', SEM, '-', 1), ('incomplete objects', INC, '-', 2)]


def figure(Z, base):
    style.use('workspace')
    keys = [k.split('|') for k in Z]
    sizes = sorted({int(s) for s, _ in keys})
    ratios = [r for r in data.LEVEL_ORDER['ratio'] if r in {r for _, r in keys}]
    fig, axes = plt.subplots(len(sizes), len(ratios), figsize=(4.8, 3.9), sharex='row', sharey='row', squeeze=False)
    for i, size in enumerate(sizes):
        for j, ratio in enumerate(ratios):
            ax = axes[i, j]
            M = Z[f'{size}|{ratio}']
            t = np.arange(len(M))
            for _, color, ls, col in SERIES:
                ax.plot(t, M[:, col], color=color, ls=ls)
            n_op, n_var = counts(size, ratio)
            ax.text(0.97, 0.97, f'{n_op} op.\n{n_var} var.', transform=ax.transAxes, ha='right', va='top', fontsize=5.6, color=INK2)
            ax.set_ylim(0, None)
            ax.set_xticks([0, size // 2, size])
            if i == 0:
                ax.set_title(f'ratio {ratio}')
            if j == 0:
                ax.set_ylabel(f'$N_0={size}$\nobjects')
            if i == len(sizes) - 1:
                ax.set_xlabel('MERGE step')
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    fig.legend([Line2D([], [], color=c, ls=ls) for _, c, ls, _ in SERIES], [s[0] for s in SERIES], loc='lower center', bbox_to_anchor=(0.5, 0.99), ncol=3,
               handlelength=2.6, columnspacing=1.2)
    style.save(fig, base)


def main():
    args = cli.arguments('res_workspace_grid', globals(), ('workspace',))
    path = args.paths['workspace']
    Z, n = data.workspace(path)
    data.log('res_workspace_grid', 'cells', derivations=','.join(map(str, sorted(set(n.values())))))
    figure(Z, cli.output(args, 'res_workspace_grid', path))


if __name__ == '__main__':
    main()
