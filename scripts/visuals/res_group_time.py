import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from matplotlib.lines import Line2D

import config
from mgp.analysis import cli, groups, style
from mgp.analysis.stats import SN
from mgp.analysis.style import COL, LW, W, plt

INPUTS = {'study2': None, 'study6': None}
OUTPUT = None
WHERE = {}
GROUP_TARGET = config.GROUP_TARGET
TIME = config.TIME
FINAL_ARCHIVE_MAX_SIZE = config.FINAL_ARCHIVE_MAX_SIZE
PANELS = [('component', 'components'), ('cooccurrence', 'component sets'), ('composite', 'composites')]


def figure(res, base):
    style.use('paper')
    B = res['budgets_s']
    strategies = res['strategies']
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.3), sharey=True)
    for ax, (g, title) in zip(axes, PANELS):
        for s in strategies:
            v = np.array([np.nan if x is None else x for x in res[f'{s}|{g}']])
            ax.plot(B, v, color=COL[s], lw=LW, label=SN[s])
        ax.set_xscale('log')
        ax.set_xticks([1e-2, 1, 1e2, 1e4], ['0.01', '1', '100', '10⁴'])
        ax.minorticks_off()
        ax.set_title(title, fontsize=8)
        ax.set_xlabel('CPU time (s)')
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
    axes[0].set_ylabel('BBA coverage (%)')
    fig.tight_layout(w_pad=0.6)
    fig.legend([Line2D([], [], color=COL[s], lw=LW) for s in strategies], [SN[s] for s in strategies], loc='lower center', bbox_to_anchor=(0.5, 0.99),
               ncol=len(strategies))
    style.save(fig, base)


def main():
    args = cli.arguments('res_group_time_short', globals(), ('study2', 'study6'), ('GROUP_TARGET', 'TIME', 'FINAL_ARCHIVE_MAX_SIZE'))
    p2, p6 = args.paths['study2'], args.paths['study6']
    o = args.option
    res = groups.group_time(p2, p6, o['GROUP_TARGET'], args.filters, o['TIME'], final=o['FINAL_ARCHIVE_MAX_SIZE'])
    name = f"res_group_time_short_{o['GROUP_TARGET']}_{o['TIME']}" + ('' if o['FINAL_ARCHIVE_MAX_SIZE'] is None else f"_final{o['FINAL_ARCHIVE_MAX_SIZE']}")
    figure(res, cli.output(args, name, p2, p6))


if __name__ == '__main__':
    main()
