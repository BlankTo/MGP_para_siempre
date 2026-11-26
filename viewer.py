import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from mgp.archives import fbba_candidates
from mgp.objects import INCOMPLETE, OPERATOR
from mgp.problems import PROBLEMS
from mgp.run import new_derivation
from mgp.settings import Settings
from mgp.symbolic import key, label
from mgp.workspace import counts

TARGET = 'nguyen_1'
STRATEGY = 'standard'
P_IM = 0.0
N0 = 32
RATIO = '1:1'
ESEL = 0.0
ESUR = 0.0
REPETITION = 1
SEED_STREAM = 'study1'
SETTINGS = {}
ROWS = 15

NAMES = {'standard': 'Standard', 'revisit_ic': 'Revisit IC', 'constructive': 'Constructive'}
COLORS = {'semantic': '#a5d8ff', 'operator': '#dee2e6', 'incomplete': '#fcc2d7', 'best': '#16a34a', 'last': '#eab308', 'other': '#000000',
          'line': '#94a3b8', 'rule': '#cbd5e1', 'text': '#1e293b', 'muted': '#64748b'}
END = {'single_object': 'one object left', 'merge_limit': 'MERGE limit reached', 'no_move': 'no allowed move'}


def settings():
    return Settings(strategy=STRATEGY, p_im=P_IM, n0=N0, ratio=RATIO, esel=ESEL, esur=ESUR, seed_stream=SEED_STREAM, **SETTINGS)


def shorten(text, width):
    return text if len(text) <= width else text[:max(1, width - 1)] + '…'


class Execution:
    def __init__(self, repetition):
        self.s = settings()
        self.der, _ = new_derivation(self.s, TARGET, 0, repetition)
        self.steps = self.der.steps()
        self.finished = False
        self.labels = {}
        print(f'viewer: {TARGET}, {NAMES[STRATEGY]}, p_IM = {P_IM:g}, e_sel = {ESEL:g}, e_sur = {ESUR:g}, repetition {repetition}', flush=True)

    def advance(self):
        if self.finished:
            return
        try:
            next(self.steps)
        except StopIteration:
            self.finished = True
            return
        if self.der.stop() is not None:
            try:
                next(self.steps)
            except StopIteration:
                self.finished = True

    def label(self, x):
        item = self.labels.get(id(x))
        if item is not None and item[0] is x:
            return item[1]
        if x.kind == OPERATOR:
            text = x.ops.text()
        elif x.kind == INCOMPLETE:
            text = f'{self.label(x.semantic)} [{x.head.ops.text()}] ?'
        else:
            text = label(key(x, self.s))
        self.labels[id(x)] = (x, text)
        return text

    def rows(self, candidates, error):
        entries = sorted(candidates, key=lambda e: (-e.score, e.arrival))
        if error:
            return [(label(e.key), self.der.v.error(e.representative)) for e in entries]
        return [(label(e.key), e.score) for e in entries]


def layout(workspace):
    nodes, stack, leaves = [], [], 0
    for x in reversed(workspace):
        stack.append((x, None))
    while stack:
        x, parent = stack.pop()
        k = len(nodes)
        nodes.append({'node': x, 'parent': parent, 'children': [], 'x': 0.0, 'y': 0, 'leaves': 0})
        if parent is not None:
            nodes[parent]['children'].append(k)
        if not x.leaf:
            stack.extend((c, k) for c in reversed(x.operands()))
        else:
            nodes[k].update(x=float(leaves), leaves=1)
            leaves += 1
    for n in reversed(nodes):
        if n['children']:
            children = [nodes[c] for c in n['children']]
            n.update(x=sum(c['x'] for c in children) / len(children), y=max(c['y'] for c in children) + 1, leaves=sum(c['leaves'] for c in children))
    return nodes, leaves


def cell(ax, x, y, text, fill, borders, size, accessible):
    for i, color in enumerate(borders):
        ax.text(x, y, text, ha='center', va='center', fontsize=size, family='monospace', zorder=5 - i,
                color=COLORS['text'] if i == 0 else 'none',
                bbox={'boxstyle': f'round,pad={0.3 + 0.35 * i:.2f}', 'facecolor': fill if i == 0 else 'none', 'edgecolor': color,
                      'linewidth': 0.7 if color == COLORS['other'] else 1.8, 'linestyle': '-' if accessible or i else ':'})


class Viewer:
    def __init__(self, repetition):
        self.repetition, self.pressed = repetition, False
        self.ex = Execution(repetition)
        self.figure = plt.figure(figsize=(16, 9.5))
        if self.figure.canvas.manager is not None:
            self.figure.canvas.manager.set_window_title('MGP: derivation')
        self.trees = self.figure.add_axes((0.015, 0.47, 0.97, 0.51))
        self.panels = [self.figure.add_axes((0.015 + i * 0.33, 0.165, 0.31, 0.245)) for i in range(3)]
        for y in (0.455, 0.145):
            self.figure.add_artist(Line2D((0.015, 0.985), (y, y), transform=self.figure.transFigure, color=COLORS['rule'], linewidth=1.0))
        self.header = self.figure.text(0.015, 0.128, '', fontsize=10, va='top', color=COLORS['text'])
        self.status = self.figure.text(0.015, 0.093, '', fontsize=10, va='top', color=COLORS['text'])
        self.best = self.figure.text(0.015, 0.058, '', fontsize=10, va='top', color=COLORS['text'])
        self.figure.text(0.015, 0.012, 'SPACE: next MERGE (at the end: new derivation)    R: new derivation', fontsize=9, va='bottom', color=COLORS['muted'])
        fills = [Patch(facecolor=COLORS[k], edgecolor=COLORS['other'], linewidth=0.7, label=k) for k in ('semantic', 'operator', 'incomplete')]
        borders = [Patch(facecolor='white', edgecolor=COLORS[k], linewidth=0.7 if k == 'other' else 1.8, label=t)
                   for k, t in (('best', 'best so far'), ('last', 'last created'), ('other', 'other'))]
        borders.append(Patch(facecolor='white', edgecolor=COLORS['other'], linewidth=0.7, linestyle=':', label='used by an IM'))
        self.figure.legend(handles=fills + borders, loc='upper right', bbox_to_anchor=(0.985, 0.135), ncol=4, frameon=False, fontsize=9,
                           handlelength=1.6, columnspacing=1.4)
        self.figure.canvas.mpl_connect('key_press_event', self.press)
        self.figure.canvas.mpl_connect('key_release_event', self.release)
        self.draw()

    def press(self, event):
        if event.key == 'r':
            self.restart()
            return
        if event.key not in (' ', 'space') or self.pressed:
            return
        self.pressed = True
        if self.ex.finished:
            self.restart()
            return
        self.ex.advance()
        self.draw()

    def release(self, event):
        if event.key in (' ', 'space'):
            self.pressed = False

    def restart(self):
        self.repetition += 1
        self.ex = Execution(self.repetition)
        self.draw()

    def draw(self):
        ex, der = self.ex, self.ex.der
        n_op, n_var = counts(N0, RATIO)
        self.header.set_text(f'{TARGET} = {PROBLEMS[TARGET].formula}   |   {NAMES[STRATEGY]}, {n_op} operators + {n_var} variables, '
                             f'p_IM = {P_IM:g}, e_sel = {ESEL:g}, e_sur = {ESUR:g}   |   repetition {self.repetition}')
        state = 'finished: ' + END.get(der.stop_reason, str(der.stop_reason)) if ex.finished else 'running'
        last = der.last['move'] if der.last else 'none'
        self.status.set_text(f'MERGE {der.n_merges} (IM {der.n_im}, EM {der.n_em})   |   objects {len(der.ws)}   |   last MERGE {last}   |   {state}')
        if der.best is None:
            self.best.set_text('best so far: none')
        else:
            self.best.set_text(f'best so far: {shorten(ex.label(der.best), 90)}   (training RMSE {der.v.error(der.best):.4g})')
        self.draw_trees()
        self.draw_panel(self.panels[0], 'BA', ex.rows(der.ba.candidates(), True), 'RMSE', 'lowest training error')
        self.draw_panel(self.panels[1], 'BBA', ex.rows(der.bba.candidates(), False), 'credit', 'final credit' if ex.finished else 'credit if it ended now')
        self.draw_panel(self.panels[2], 'FBBA', ex.rows(fbba_candidates(der, der.best), False), 'credit',
                        'from the final best' if ex.finished else 'from the current best')
        self.figure.canvas.draw_idle()

    def draw_trees(self):
        ax, ex, der = self.trees, self.ex, self.ex.der
        ax.clear()
        ax.set_axis_off()
        nodes, width = layout(der.ws)
        last = der.last['new'] if der.last else None
        height = max((n['y'] for n in nodes), default=0)
        extent = ax.get_window_extent()
        size = max(3.5, min(8.0, extent.height / self.figure.dpi * 72 / (height + 1.4) / 2.0))
        chars = extent.width / self.figure.dpi * 72 / (max(width, 1) + 0.6) / (0.62 * size)
        for n in nodes:
            if n['parent'] is not None:
                p = nodes[n['parent']]
                ax.plot([n['x'], p['x']], [n['y'], p['y']], color=COLORS['line'], linewidth=0.9, zorder=1)
        best = der.best.identity if der.best is not None else None
        for n in nodes:
            x = n['node']
            is_best = x.kind == 'semantic' and x.identity is best
            borders = ([COLORS['last']] if x is last else []) + ([COLORS['best']] if is_best else [])
            room = min(n['leaves'], 2 * min(n['x'] + 0.8, max(width, 1) - 0.2 - n['x']))
            cell(ax, n['x'], n['y'], shorten(ex.label(x), max(2, int(chars * room))), COLORS[x.kind], borders or [COLORS['other']], size, x.accessible)
        ax.set_xlim(-0.8, max(width, 1) - 0.2)
        ax.set_ylim(-0.7, height + 0.7)

    def draw_panel(self, ax, name, rows, column, rule):
        ax.clear()
        ax.set_axis_off()
        ax.set_title(f'{name}: {len(rows)} entr{"y" if len(rows) == 1 else "ies"} ({rule})', loc='left', fontsize=10, color=COLORS['text'])
        if not rows:
            ax.text(0, 1, 'empty', transform=ax.transAxes, va='top', fontsize=9, color=COLORS['muted'])
            return
        width = 44
        lines = [f'{"":>3} {"expression":<{width}} {column:>11}']
        lines += [f'{i:>3} {shorten(t, width):<{width}} {v:>11.5g}' for i, (t, v) in enumerate(rows[:ROWS], 1)]
        if len(rows) > ROWS:
            lines.append(f'    … {len(rows) - ROWS} more')
        ax.text(0, 1, '\n'.join(lines), transform=ax.transAxes, va='top', ha='left', fontsize=8, family='monospace', color=COLORS['text'])


def main():
    plt.rcParams['keymap.home'] = [k for k in plt.rcParams['keymap.home'] if k != 'r']
    viewer = Viewer(REPETITION)
    plt.show()
    return viewer


if __name__ == '__main__':
    main()
